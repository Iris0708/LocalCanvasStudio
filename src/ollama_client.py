import base64
import io
import json
import re
import socket
import threading
import requests
from PIL import Image

THINK_PROFILES = {
    "low": {"think": False, "num_predict": 768, "num_ctx": 8192, "label": "低（高速）"},
    "medium": {"think": True, "num_predict": 2048, "num_ctx": 8192, "label": "標準"},
    "high": {"think": True, "num_predict": 6144, "num_ctx": 12288, "label": "高（じっくり）"},
    "unlimited": {"think": True, "num_predict": -1, "num_ctx": 12288, "label": "無制限"},
}


class RequestCancelled(Exception):
    """ユーザー操作により処理が停止されたときに送出する例外"""


_active_lock = threading.Lock()
_active_responses: list[requests.Response] = []


def _force_close_response(res: requests.Response) -> None:
    try:
        raw = getattr(res, "raw", None)
        conn = getattr(raw, "_connection", None)
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
    except Exception:
        pass
    try:
        res.close()
    except Exception:
        pass


def abort_active_requests() -> None:
    """通信中の Ollama ストリームを即座に切断する"""
    with _active_lock:
        targets = list(_active_responses)
        _active_responses.clear()
    for r in targets:
        _force_close_response(r)


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RequestCancelled("ユーザーにより処理が停止されました。")


def check_ollama(base_url: str) -> dict:
    try:
        res = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=3)
        res.raise_for_status()
        raw_models = res.json().get("models", [])
        models = [m["name"] for m in raw_models]
        model_details = [
            {
                "name": m["name"],
                "size_gb": round(float(m.get("size", 0)) / (1024 ** 3), 2),
            }
            for m in raw_models
        ]
        return {"ok": True, "models": models, "model_details": model_details}
    except Exception as e:
        return {"ok": False, "models": [], "model_details": [], "error": str(e)}


def delete_model(base_url: str, model_name: str) -> dict:
    target = (model_name or "").strip()
    if not target:
        return {"ok": False, "error": "削除するモデル名が指定されていません。"}
    try:
        res = requests.delete(
            f"{base_url.rstrip('/')}/api/delete",
            json={"model": target, "name": target},
            timeout=30,
        )
        if res.status_code >= 400:
            return {"ok": False, "error": f"削除に失敗しました ({res.status_code}): {res.text}"}
        return {"ok": True, "deleted": target}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def pick_default_model(models: list[str], preferred: str = "") -> str:
    if preferred and preferred in models:
        return preferred
    for m in models:
        low = m.lower()
        if "abliterated" in low or "uncensored" in low:
            return m
    for m in models:
        if "gemma4:e4b" in m.lower():
            return m
    for m in models:
        if "gemma4" in m.lower() or "gemma-4" in m.lower():
            return m
    for m in models:
        if "gemma" in m.lower():
            return m
    return models[0] if models else ""


def parse_size_from_text(text: str, default_w: int, default_h: int) -> tuple[int, int]:
    """
    プロンプト内のサイズ指定を解釈する。
    ・明示的な数値（例: 1920x1080）があればそれを優先（256〜4096）
    ・比率ワード（16:9 / 縦長 等）のみの場合は、UI側で設定した長辺解像度を維持して比率だけ適用する
    """
    m = re.search(r"(\d{3,4})\s*[x×X]\s*(\d{3,4})", text)
    if m:
        w = max(256, min(4096, int(m.group(1))))
        h = max(256, min(4096, int(m.group(2))))
        return w, h

    long_side = max(int(default_w), int(default_h))

    if "21:9" in text or "ウルトラワイド" in text:
        base = max(long_side, 1680)
        return base, max(256, int(round(base * 9 / 21)))
    if "16:9" in text or "横長" in text or "PC壁紙" in text:
        base = max(long_side, 1344)
        return base, max(256, int(round(base * 9 / 16)))
    if "9:16" in text or "縦長" in text or "スマホ壁紙" in text:
        base = max(long_side, 1344)
        return max(256, int(round(base * 9 / 16))), base
    if "4:3" in text:
        base = max(long_side, 1152)
        return base, max(256, int(round(base * 3 / 4)))
    if "3:4" in text:
        base = max(long_side, 1152)
        return max(256, int(round(base * 3 / 4))), base
    if "1:1" in text or "正方形" in text:
        base = max(long_side, 1024)
        return base, base

    return int(default_w), int(default_h)


def _prepare_vision_b64(data_url: str, max_side: int = 1024) -> str:
    if not data_url:
        return ""
    raw_b64 = data_url.split(",", 1)[-1] if "," in data_url else data_url
    try:
        img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            img = img.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return raw_b64


def _extract_embedded_think(text: str) -> tuple[str, str]:
    found = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    unclosed = re.search(r"<think>(.*)$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if unclosed:
        found.append(unclosed.group(1))
        cleaned = cleaned[: unclosed.start()]
    return cleaned.strip(), "\n".join(x.strip() for x in found if x.strip())


def _parse_json_loose(text: str) -> dict | None:
    if not text:
        return None
    cleaned, _ = _extract_embedded_think(text)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            pass
    return None


def _stream_ollama_chat(
    base_url: str,
    payload: dict,
    on_progress=None,
    phase_label: str = "応答作成中",
    cancel_event: threading.Event | None = None,
) -> tuple[str, str, int, str]:
    _check_cancel(cancel_event)
    content_chunks = []
    think_chunks = []
    done_reason = ""
    res = None

    try:
        res = requests.post(
            f"{base_url.rstrip('/')}/api/chat",
            json=payload,
            stream=True,
            timeout=(10, None),
        )
        with _active_lock:
            _active_responses.append(res)

        if cancel_event is not None and cancel_event.is_set():
            _force_close_response(res)
            raise RequestCancelled("ユーザーにより処理が停止されました。")

        if res.status_code in (400, 422, 500):
            return "", "", res.status_code, ""
        res.raise_for_status()

        for line in res.iter_lines():
            _check_cancel(cancel_event)
            if not line:
                continue
            data = json.loads(line.decode("utf-8", errors="ignore"))
            msg = data.get("message") or {}

            t_piece = msg.get("thinking", "") or data.get("thinking", "")
            if t_piece:
                think_chunks.append(t_piece)
                if on_progress and not content_chunks:
                    t_len = sum(len(x) for x in think_chunks)
                    pct = min(45, 10 + int(t_len * 0.03))
                    on_progress(pct, f"思考中… ({t_len}文字)")

            c_piece = msg.get("content", "")
            if c_piece:
                content_chunks.append(c_piece)
                if on_progress:
                    c_len = sum(len(x) for x in content_chunks)
                    pct = min(95, 45 + int(c_len * 0.25))
                    on_progress(pct, f"{phase_label}… ({c_len}文字)")

            if data.get("done"):
                done_reason = str(data.get("done_reason") or "")
                break
    except RequestCancelled:
        raise
    except Exception:
        if cancel_event is not None and cancel_event.is_set():
            raise RequestCancelled("ユーザーにより処理が停止されました。")
        raise
    finally:
        if res is not None:
            with _active_lock:
                if res in _active_responses:
                    _active_responses.remove(res)
            _force_close_response(res)

    _check_cancel(cancel_event)
    raw_content = "".join(content_chunks)
    cleaned, embedded_think = _extract_embedded_think(raw_content)
    full_think = "".join(think_chunks).strip()
    if embedded_think:
        full_think = (full_think + "\n" + embedded_think).strip()
    return cleaned, full_think, 200, done_reason


def detect_edit_regions_via_vision(
    base_url: str,
    model: str,
    user_text: str,
    image_data_url: str,
    target_part: str = "auto",
    cancel_event: threading.Event | None = None,
    on_progress=None,
) -> dict:
    """画像のVision認識で変更範囲の正規化座標[x1,y1,x2,y2](0~1000)と推奨Denoiseを検出する（停止ボタン対応）"""
    _check_cancel(cancel_event)
    vision_b64 = _prepare_vision_b64(image_data_url)
    if not vision_b64:
        return {"detected": False, "boxes": [], "denoise": 0.65, "reason": "画像がありません"}

    prompt = (
        f"Analyze this image and the request: '{user_text}'.\n"
        f"Target parts requested: '{target_part}'.\n"
        "Return a JSON object with keys:\n"
        "- 'detected': true/false (whether specific editable parts are identified)\n"
        "- 'boxes': list of bounding boxes [[x1, y1, x2, y2], ...] normalized from 0 to 1000 representing the region to edit\n"
        "- 'denoise': recommended change strength between 0.35 and 0.95 (e.g. 0.80 for major hairstyle/outfit change, 0.45 for small color tweak)\n"
        "- 'reason': short reason in Japanese\n"
        "Output strictly valid JSON only."
    )

    messages = [
        {
            "role": "system",
            "content": "You are a visual bounding-box detector. Return ONLY raw JSON, no markdown, no explanation.",
        },
        {"role": "user", "content": prompt, "images": [vision_b64]},
    ]

    for use_think in (False, None):
        _check_cancel(cancel_event)
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "format": "json",
            "keep_alive": "5m",
            "options": {"num_predict": 384, "num_ctx": 8192, "temperature": 0.1},
        }
        if use_think is not None:
            payload["think"] = use_think
        try:
            raw_content, _, status, _ = _stream_ollama_chat(
                base_url,
                payload,
                on_progress=on_progress,
                phase_label="変更範囲を検出中",
                cancel_event=cancel_event,
            )
            if status in (400, 422, 500) and use_think is not None:
                continue
            data = _parse_json_loose(raw_content)
            if data is not None:
                return {
                    "detected": bool(data.get("detected", False)),
                    "boxes": data.get("boxes", []),
                    "denoise": float(data.get("denoise", 0.65)),
                    "reason": str(data.get("reason", "")),
                }
        except RequestCancelled:
            raise
        except Exception:
            if use_think is None:
                break

    if "髪" in user_text or target_part == "hair":
        return {"detected": True, "boxes": [[150, 50, 850, 650]], "denoise": 0.80, "reason": "髪の毛付近を自動検出"}
    if "服" in user_text or "衣装" in user_text or target_part == "clothes":
        return {"detected": True, "boxes": [[100, 450, 900, 980]], "denoise": 0.78, "reason": "衣服部分を自動検出"}
    if "顔" in user_text or "表情" in user_text or target_part == "face":
        return {"detected": True, "boxes": [[280, 120, 720, 520]], "denoise": 0.65, "reason": "顔・表情付近を自動検出"}
    return {"detected": True, "boxes": [[0, 0, 1000, 1000]], "denoise": 0.65, "reason": "全体を自動検出"}


def extract_character_profile(
    base_url: str,
    model: str,
    image_data_url: str,
    hint_name: str = "",
    cancel_event: threading.Event | None = None,
    on_progress=None,
) -> dict:
    """
    キャラ画像から外見特徴（髪型・髪色・瞳・服装・装飾品など）を抽出し、
    保存用の英語タグ・日本語説明・人物枠座標を返す（停止ボタン対応）。
    """
    _check_cancel(cancel_event)
    vision_b64 = _prepare_vision_b64(image_data_url)
    if not vision_b64:
        return {
            "name": (hint_name or "マイキャラ").strip(),
            "prompt_tags": "",
            "summary_ja": "画像が見つかりませんでした",
            "subject_box": None,
        }

    prompt = (
        "Inspect the main character in this image so we can reproduce the EXACT same character "
        "in future illustrations and different poses.\n"
        "Return a JSON object with keys:\n"
        "- 'name': short fitting Japanese nickname (2-8 chars) if no hint is given\n"
        "- 'prompt_tags': comma-separated English Danbooru-style appearance tags for the character ONLY "
        "(gender, hair color, hair length, hairstyle, bangs, eye color, eye shape, facial marks, ears/horns/wings, "
        "accessories, default outfit type and colors). Do NOT include background, scenery, camera angle, or temporary pose.\n"
        "- 'summary_ja': concise Japanese summary of the character's appearance (1 sentence, 30-80 chars).\n"
        "- 'subject_box': single bounding box [x1, y1, x2, y2] normalized 0 to 1000 covering the full character.\n"
        "Output strictly valid JSON only."
    )
    if hint_name:
        prompt += f"\nPreferred character name: '{hint_name}'."

    messages = [
        {
            "role": "system",
            "content": "You are an anime character sheet analyzer. Return ONLY raw JSON, no markdown, no commentary.",
        },
        {"role": "user", "content": prompt, "images": [vision_b64]},
    ]

    for use_think in (False, None):
        _check_cancel(cancel_event)
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "format": "json",
            "keep_alive": "5m",
            "options": {"num_predict": 512, "num_ctx": 8192, "temperature": 0.2},
        }
        if use_think is not None:
            payload["think"] = use_think
        try:
            raw_content, _, status, _ = _stream_ollama_chat(
                base_url,
                payload,
                on_progress=on_progress,
                phase_label="キャラ特徴を解析中",
                cancel_event=cancel_event,
            )
            if status in (400, 422, 500) and use_think is not None:
                continue
            data = _parse_json_loose(raw_content)
            if data is not None:
                box = data.get("subject_box")
                if not (isinstance(box, list) and len(box) >= 4):
                    box = None
                tags = str(data.get("prompt_tags", "")).strip()
                name = (hint_name or str(data.get("name", "")) or "マイキャラ").strip()
                summary = str(data.get("summary_ja", "")).strip()
                return {
                    "name": name,
                    "prompt_tags": tags,
                    "summary_ja": summary,
                    "subject_box": box,
                }
        except RequestCancelled:
            raise
        except Exception:
            if use_think is None:
                break

    _check_cancel(cancel_event)
    try:
        fb_payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "List comma-separated English Danbooru tags describing ONLY the character's hair, eyes, accessories, and outfit. No background, no pose, no explanation.",
                },
                {"role": "user", "content": "Extract the character appearance tags:", "images": [vision_b64]},
            ],
            "stream": True,
            "think": False,
            "keep_alive": "5m",
            "options": {"num_predict": 256, "num_ctx": 8192, "temperature": 0.2},
        }
        tags_text, _, _, _ = _stream_ollama_chat(
            base_url, fb_payload, on_progress=on_progress, phase_label="キャラ特徴を解析中", cancel_event=cancel_event
        )
        return {
            "name": (hint_name or "マイキャラ").strip(),
            "prompt_tags": tags_text.strip().strip('"'),
            "summary_ja": "画像から特徴タグを抽出しました（必要に応じて編集してください）。",
            "subject_box": None,
        }
    except RequestCancelled:
        raise
    except Exception:
        return {
            "name": (hint_name or "マイキャラ").strip(),
            "prompt_tags": "",
            "summary_ja": "特徴の自動抽出に失敗しました。手動でタグを入力できます。",
            "subject_box": None,
        }


def _think_budget_hint(think_level: str) -> str:
    if think_level == "medium":
        return "Keep your internal thinking very brief (under 150 words) and ALWAYS write the complete final answer outside your thinking. "
    if think_level == "high":
        return "Keep your internal thinking focused and concise (under 400 words) and ALWAYS write the complete final answer outside your thinking. "
    if think_level == "unlimited":
        return "After finishing your internal thinking, ALWAYS write the final answer explicitly in the main response (never leave the main response empty). "
    return ""


def _build_chat_character_context(character_info: dict | None) -> str:
    if not character_info:
        return ""
    name = (character_info.get("name") or "マイキャラ").strip()
    summary = (character_info.get("summary_ja") or "").strip()
    tags = (character_info.get("prompt_tags") or "").strip()
    parts = [f"【現在選択中のマイキャラクター】名前: {name}"]
    if summary:
        parts.append(f"外見メモ: {summary}")
    if tags:
        parts.append(f"英語特徴タグ: {tags}")
    parts.append(
        "ユーザーから「このキャラについて教えて」「選択中のキャラで〜」などと聞かれた場合は、この登録情報をもとに正確に回答し、衣装変更やシチュエーション・ポーズの相談にもこの特徴を活かして提案してください。"
    )
    return "\n".join(parts) + "\n"


def _build_prompt_system(
    style_mode: str,
    model_family: str,
    has_image: bool = False,
    has_mask: bool = False,
    think_level: str = "medium",
    composite_mode: str = "",
    character_info: dict | None = None,
    real_anime_fusion: bool = False,
    has_ref_character_image: bool = False,
) -> str:
    style_desc = {
        "auto": "Choose the most fitting visual style for the request.",
        "photo": "Use a photorealistic photography style with natural lighting and realistic textures.",
        "anime": "Use a detailed Japanese anime illustration style with expressive lighting and rich background.",
    }.get(style_mode, "")

    is_natural = model_family in ("KREA2", "FLUX", "QWEN", "ZIMAGE", "LUMINA2", "SD3", "KONTEXT", "QWEN_EDIT")

    char_guide = ""
    if character_info and (character_info.get("prompt_tags") or character_info.get("summary_ja")):
        c_name = (character_info.get("name") or "").strip()
        c_tags = (character_info.get("prompt_tags") or "").strip()
        c_sum = (character_info.get("summary_ja") or "").strip()
        char_guide = (
            f"SAVED CHARACTER TO REPRODUCE ({c_name}): {c_tags} ({c_sum}). "
            "Preserve this character's core identity (hair color, hairstyle, eye color, facial traits, accessories, and default outfit "
            "unless the user explicitly asks to change clothing or hairstyle). "
        )

    edit_guide = ""
    if composite_mode == "repose_cutout":
        edit_guide = (
            "CRITICAL: Generate ONLY the standalone 2D anime character isolated on a completely plain, uniform solid white background "
            "so it can be cleanly cut out and composited onto a separate photo later. "
            "Include 'simple background, white background, plain background, isolated character' and NO scenery, NO sky, NO deck, NO railings, NO grass. "
            "Focus 100% on crisp anime lineart, cel shading, accurate character appearance, requested pose, expression, and full/clear silhouette. "
        )
    elif composite_mode == "spatial" and model_family in ("KONTEXT", "QWEN_EDIT"):
        if has_ref_character_image and model_family == "QWEN_EDIT":
            edit_guide = (
                "SPATIAL FUSION (2-IMAGE REFERENCE FOR QWEN-IMAGE-EDIT): "
                "Picture 1 is the real-world background photograph. Picture 2 is the 2D anime character reference. "
                "Place the exact 2D anime character from Picture 2 into the real-world scene of Picture 1, "
                "keeping the character's 2D Japanese anime illustration art style, face, hair, and outfit faithful while adapting their pose naturally to the scene "
                "(e.g., leaning on railings, sitting on benches, standing naturally in perspective). "
                "Keep the photographic background of Picture 1 intact, and render physically accurate contact shadows under feet/hands, "
                "directional sunlight/rim lighting, ambient bounce light, and realistic reflections on glass, water, or glossy floors. "
                "Never turn the anime character into a real human or cosplayer. "
            )
        elif has_ref_character_image:
            edit_guide = (
                "SPATIAL FUSION (2-IMAGE REFERENCE FOR FLUX KONTEXT): "
                "Two reference images are provided: the real-world background photograph and the 2D anime character reference. "
                "Integrate the exact 2D anime character into the real-world photograph while keeping their 2D Japanese anime illustration art style, face, hair, and outfit faithful. "
                "Adapt their pose naturally to interact with the environment (leaning on railings, holding objects, standing in proper perspective), "
                "and add physically accurate contact shadows, directional sunlight, ambient bounce light, and subtle reflections on glass or water surfaces. "
                "Keep the background photo realistic and never turn the 2D character into a live-action human. "
            )
        else:
            edit_guide = (
                "SPATIAL FUSION (INSERT NEW 2D ANIME CHARACTER INTO REAL PHOTO): "
                "Preserve the real-world photograph's scenery, architecture, camera angle, and lighting completely. "
                "Seamlessly insert a 2D Japanese anime illustration style character (crisp anime lineart and cel shading, NOT a real human or cosplayer) "
                "physically interacting with the scene (e.g., leaning naturally against railings, resting hands, standing in accurate perspective). "
                "Explicitly specify realistic physical integration: grounded contact shadows on the deck/floor, matching sunlight direction, "
                "ambient color bounce on clothes and hair, and accurate reflections on any nearby water, glass, or wet surfaces. "
            )
    elif composite_mode == "spatial_placed" and model_family in ("KONTEXT", "QWEN_EDIT"):
        edit_guide = (
            "SPATIAL FUSION (REFINE PLACED CHARACTER IN REAL PHOTO): "
            "A 2D anime character has already been placed into the real-world photograph as a layout guide. "
            "Keep the character's position, scale, identity, face, outfit, and crisp 2D Japanese anime illustration art style faithful, "
            "and keep the real-world photographic background intact. "
            "Upgrade the physical integration so the character truly exists in that space: adjust posture/hands naturally if leaning or touching objects, "
            "add physically accurate grounded contact shadows and cast shadows matching the scene's sun/light direction, "
            "add matching directional rim light and environmental bounce light, and render realistic reflections on nearby glass, water, or surfaces. "
            "Do NOT turn the 2D character into a realistic human. "
        )
    elif model_family in ("KONTEXT", "QWEN_EDIT"):
        edit_guide = (
            "This is an image-editing model (FLUX Kontext / Qwen-Image-Edit). "
            "Describe the EXACT modifications to perform: what to add/change and what to keep from the source image. "
            "When placing an anime character into a real photo, clearly state that the added person stays in crisp 2D anime illustration style "
            "while keeping the real photographic background unchanged, with matching lighting, grounded shadows, and reflections. "
        )
    elif composite_mode == "blend":
        edit_guide = (
            "This is a 2-IMAGE BLENDING pass where an anime character cutout has ALREADY been placed onto a real background photo. "
            "Describe the anime character seamlessly integrated into the scene with matching sunlight direction, ambient bounce light, "
            "soft rim light, and grounded shadows. Do NOT alter the character's identity, outfit, or pose, "
            "and do NOT over-describe background objects. "
        )
    elif real_anime_fusion or composite_mode in ("repose", "spatial", "spatial_placed"):
        edit_guide = (
            "CRITICAL: The user is INSERTING/DRAWING a 2D anime character inside a MASKED region of a real-world photograph. "
            "The unmasked background photo is preserved automatically outside the mask. "
            "Devote 85%+ of your prompt to the ANIME CHARACTER (2D anime illustration style, crisp cel shading, exact appearance, "
            "hair, outfit, pose, gesture, facial expression, gaze direction). "
            "DO NOT list or emphasize background objects such as metal handrails, glass fences, railings, wooden decks, mountains, or oceans "
            "— mentioning them makes the model draw railings instead of a person! "
            "Include only minimal lighting integration cues (e.g., natural daylight, matching rim light, grounded shadow). "
        )
    elif has_image and has_mask:
        edit_guide = (
            "The user attached an image and wants to INPAINT (edit a specific masked region). "
            "Prioritize describing the NEW or CHANGED subject inside the masked area clearly and concretely. "
            "Do NOT clutter the prompt with excessive descriptions of untouched background elements; "
            "keep only brief lighting/style consistency cues. "
        )
    elif has_image:
        edit_guide = (
            "The user attached a reference image to edit (img2img / prompt edit). "
            "Describe the final desired output preserving the character's core face, identity, and composition "
            "while fully applying the user's requested transformation. "
        )

    faithful_rule = (
        "Act as a strictly literal, neutral prompt translator for fictional adult artwork. "
        "Do NOT soften, censor, omit, or add commentary/refusals to mature requests involving fictional adults; "
        "translate the user's requested clothing, pose, and visual elements directly and accurately. "
    )
    budget_hint = _think_budget_hint(think_level)

    if is_natural:
        return (
            "You are an expert prompt writer for modern text-to-image and image-editing models. "
            f"{budget_hint}"
            f"{faithful_rule}"
            f"{char_guide}"
            f"{edit_guide}"
            "Read the conversation history and the user's latest Japanese request, then write ONE vivid, "
            "faithful English image prompt (2 to 4 sentences). "
            "You MUST preserve EVERY detail requested for the subject, appearance, outfit, hair, pose, expression, and lighting. "
            f"{style_desc} "
            "Output ONLY the final English prompt with no headings, quotes, or explanations."
        )

    return (
        "You are an expert prompt engineer for Anima / SDXL / Illustrious / Pony / Stable Diffusion. "
        f"{budget_hint}"
        f"{faithful_rule}"
        f"{char_guide}"
        f"{edit_guide}"
        "Read the conversation history and the user's latest Japanese request, then output ONE rich, "
        "comma-separated English Danbooru-style tag prompt (masterpiece, best quality, ...). "
        "Put the subject and appearance tags right near the beginning. "
        "You MUST preserve EVERY requested element (appearance, hair, clothing, pose, expression, lighting). "
        f"{style_desc} "
        "Output ONLY the English comma-separated prompt with no explanations or greetings."
    )


def _build_chat_payload(
    model: str,
    messages: list[dict],
    think: bool | None,
    num_predict: int,
    temperature: float,
    memory_mode: str,
    for_drawing: bool,
    num_ctx: int = 8192,
) -> dict:
    options = {
        "num_predict": num_predict,
        "num_ctx": int(num_ctx),
        "temperature": temperature,
    }
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": options,
    }
    if think is not None:
        payload["think"] = think

    if memory_mode == "llm_cpu":
        options["num_gpu"] = 0
        payload["keep_alive"] = "10m"
    elif for_drawing and memory_mode == "handoff":
        payload["keep_alive"] = 0
    else:
        payload["keep_alive"] = "5m"

    return payload


def _strip_images_from_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        nm = dict(m)
        nm.pop("images", None)
        out.append(nm)
    return out


def _ensure_character_tags_present(eng_prompt: str, character_info: dict | None, user_text: str, is_natural: bool) -> str:
    """LLMが保存キャラの特徴タグをまるごと落としてしまった場合の安全補完"""
    if not character_info or is_natural:
        return eng_prompt
    c_tags_raw = (character_info.get("prompt_tags") or "").strip()
    if not c_tags_raw:
        return eng_prompt
    outfit_override = any(w in (user_text or "") for w in ("服", "衣装", "着", "水着", "制服", "ドレス", "メイド", "裸"))
    if outfit_override:
        return eng_prompt

    generic = {
        "masterpiece", "best quality", "high quality", "absurdres", "1girl", "1boy", "solo",
        "anime", "anime style", "illustration", "looking at viewer",
    }
    tokens = [t.strip() for t in c_tags_raw.split(",") if t.strip() and t.strip().lower() not in generic]
    if not tokens:
        return eng_prompt
    low_eng = eng_prompt.lower()
    hits = sum(1 for t in tokens[:6] if t.lower() in low_eng)
    if hits == 0:
        return f"{c_tags_raw}, {eng_prompt}"
    return eng_prompt


def _retry_reason_message(done_reason: str, has_thinking: bool, for_drawing: bool) -> str:
    action = "高速変換" if for_drawing else "高速モード"
    if done_reason == "length":
        return f"トークン上限に到達したため{action}へ切替中…"
    if has_thinking:
        return f"思考のみで本文が空だったため{action}で再出力中…"
    return f"本文が空だったため{action}で再試行中…"


def chat_with_llm(
    base_url: str,
    model: str,
    user_text: str,
    history: list[dict] | None = None,
    image_data_url: str = "",
    character_info: dict | None = None,
    memory_mode: str = "handoff",
    think_level: str = "medium",
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    _check_cancel(cancel_event)
    profile = THINK_PROFILES.get(think_level, THINK_PROFILES["medium"])
    ctx_size = int(profile.get("num_ctx", 8192))
    budget_hint = _think_budget_hint(think_level)
    char_ctx = _build_chat_character_context(character_info)

    system_msg = (
        "あなたはローカル画像生成アプリ「Local Canvas Studio (LCS)」の専属アシスタントです。"
        "ユーザーと日本語で自然に会話しながら、架空のイラストの構図・キャラクターの特徴・服装・配色・背景・ライティング・修正案などを一緒に考えたり提案したりします。"
        "画像が添付されている場合は、その画像の内容をよく観察してアドバイスや改変案を出してください。"
        "通常の雑談や質問にも親しみやすく丁寧に答えてください。\n"
        f"{char_ctx}"
        f"{budget_hint}"
    )

    messages = [{"role": "system", "content": system_msg}]
    for h in (history or [])[-12:]:
        role = h.get("role")
        content = h.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    user_msg = {"role": "user", "content": user_text}
    vision_b64 = _prepare_vision_b64(image_data_url) if image_data_url else ""
    if vision_b64:
        user_msg["images"] = [vision_b64]
    messages.append(user_msg)

    if on_progress:
        suffix = "・画像解析" if vision_b64 else ""
        on_progress(5, f"LLM ({model} / {profile['label']}{suffix}) で応答中…")

    payload = _build_chat_payload(
        model, messages, profile["think"], profile["num_predict"], 0.7, memory_mode, for_drawing=False, num_ctx=ctx_size
    )
    text, thinking, status, done_reason = _stream_ollama_chat(
        base_url, payload, on_progress=on_progress, phase_label="返答を作成中", cancel_event=cancel_event
    )

    if status != 200:
        payload = _build_chat_payload(
            model, messages, None, profile["num_predict"], 0.7, memory_mode, for_drawing=False, num_ctx=ctx_size
        )
        text, thinking, status, done_reason = _stream_ollama_chat(
            base_url, payload, on_progress=on_progress, phase_label="返答を作成中", cancel_event=cancel_event
        )
    if status != 200 and vision_b64:
        if on_progress:
            on_progress(15, "画像非対応LLMのためテキストのみで応答中…")
        payload = _build_chat_payload(
            model, _strip_images_from_messages(messages), None, profile["num_predict"], 0.7, memory_mode, for_drawing=False, num_ctx=ctx_size
        )
        text, thinking, _, done_reason = _stream_ollama_chat(
            base_url, payload, on_progress=on_progress, phase_label="返答を作成中", cancel_event=cancel_event
        )

    if not text:
        _check_cancel(cancel_event)
        if on_progress:
            on_progress(20, _retry_reason_message(done_reason, bool(thinking), for_drawing=False))
        payload = _build_chat_payload(
            model, messages, False, 1024, 0.7, memory_mode, for_drawing=False, num_ctx=ctx_size
        )
        text, _, retry_status, _ = _stream_ollama_chat(
            base_url, payload, on_progress=on_progress, phase_label="返答を作成中", cancel_event=cancel_event
        )
        if retry_status != 200 and vision_b64:
            payload = _build_chat_payload(
                model, _strip_images_from_messages(messages), False, 1024, 0.7, memory_mode, for_drawing=False, num_ctx=ctx_size
            )
            text, _, _, _ = _stream_ollama_chat(
                base_url, payload, on_progress=on_progress, phase_label="返答を作成中", cancel_event=cancel_event
            )

    if not text:
        raise RuntimeError("LLMから返答を取得できませんでした。思考レベルを「低」に変えるか、エンジン再起動をお試しください。")

    if on_progress:
        on_progress(100, "完了")
    return {"text": text.strip(), "thinking": thinking}


def make_prompt(
    base_url: str,
    model: str,
    user_text: str,
    style_mode: str = "auto",
    memory_mode: str = "handoff",
    model_family: str = "AUTO",
    think_level: str = "medium",
    history: list[dict] | None = None,
    image_data_url: str = "",
    has_mask: bool = False,
    character_info: dict | None = None,
    composite_mode: str = "",
    real_anime_fusion: bool = False,
    has_ref_character_image: bool = False,
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    _check_cancel(cancel_event)
    profile = THINK_PROFILES.get(think_level, THINK_PROFILES["medium"])
    ctx_size = int(profile.get("num_ctx", 8192))
    is_natural = model_family in ("KREA2", "FLUX", "QWEN", "ZIMAGE", "LUMINA2", "SD3", "KONTEXT", "QWEN_EDIT")
    style_prefix = {
        "auto": "",
        "photo": "photorealistic photo, ",
        "anime": "anime illustration, ",
    }.get(style_mode, "")

    vision_b64 = "" if composite_mode == "repose_cutout" else (_prepare_vision_b64(image_data_url) if image_data_url else "")
    messages = [
        {
            "role": "system",
            "content": _build_prompt_system(
                style_mode,
                model_family,
                has_image=bool(vision_b64),
                has_mask=has_mask,
                think_level=think_level,
                composite_mode=composite_mode,
                character_info=character_info,
                real_anime_fusion=real_anime_fusion,
                has_ref_character_image=has_ref_character_image,
            ),
        }
    ]
    for h in (history or [])[-8:]:
        role = h.get("role")
        content = h.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    if composite_mode == "repose_cutout":
        req_prefix = (
            "Write ONE English prompt to draw ONLY the standalone 2D anime character in the requested pose "
            "on a completely plain solid white background (NO scenery, NO background objects, simple background, white background):\n"
        )
    elif composite_mode == "spatial" and model_family in ("KONTEXT", "QWEN_EDIT"):
        if has_ref_character_image:
            req_prefix = (
                "Write ONE English editing prompt that places the 2D anime character from the character reference "
                "into the real-world background photo with natural physical interaction (leaning/posing), "
                "matching directional sunlight, grounded contact shadows, and realistic reflections on glass/water while preserving 2D anime style:\n"
            )
        else:
            req_prefix = (
                "Write ONE English editing prompt that keeps the real-world background photo unchanged and inserts "
                "a 2D anime illustration style character naturally interacting with the space (leaning/standing), "
                "with realistic grounded shadows, matching sunlight, and reflections on glass/water:\n"
            )
    elif composite_mode == "spatial_placed" and model_family in ("KONTEXT", "QWEN_EDIT"):
        req_prefix = (
            "Write ONE English editing prompt to seamlessly integrate the placed 2D anime character into the real-world photo "
            "(refine posture/leaning naturally if requested, add realistic grounded shadows, matching sunlight/bounce light, "
            "and reflections on glass or water while preserving 2D anime style and character identity):\n"
        )
    elif real_anime_fusion or composite_mode in ("repose", "spatial", "spatial_placed"):
        req_prefix = (
            "Write ONE English prompt focused primarily on the 2D ANIME CHARACTER to draw inside the masked area "
            "(do NOT list background railings/fences/mountains; add only brief daylight/shadow lighting match):\n"
        )
    elif composite_mode == "blend":
        req_prefix = (
            "Write ONE English prompt to blend the pasted anime character smoothly into the photo lighting and shadows "
            "(keep the character's pose and identity unchanged):\n"
        )
    elif vision_b64:
        req_prefix = "Write the final English image prompt describing the edited image based on the attached image and this request:\n"
    else:
        req_prefix = "Generate ONE English image prompt for this request (pick the best concrete option if multiple ideas were discussed):\n"

    req_body = f"{req_prefix}{user_text}"
    if character_info and character_info.get("prompt_tags"):
        req_body += f"\n\n[Character traits to preserve ({character_info.get('name', '')}): {character_info['prompt_tags']}]"

    user_msg = {"role": "user", "content": req_body}
    if vision_b64:
        user_msg["images"] = [vision_b64]
    messages.append(user_msg)

    if on_progress:
        suffix = "・画像解析" if vision_b64 else ""
        on_progress(5, f"LLM ({model} / {profile['label']}{suffix}) 変換開始…")

    payload = _build_chat_payload(
        model, messages, profile["think"], profile["num_predict"], 0.4, memory_mode, for_drawing=True, num_ctx=ctx_size
    )
    eng, thinking, status, done_reason = _stream_ollama_chat(
        base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中", cancel_event=cancel_event
    )

    if status != 200:
        payload = _build_chat_payload(
            model, messages, None, profile["num_predict"], 0.4, memory_mode, for_drawing=True, num_ctx=ctx_size
        )
        eng, thinking, status, done_reason = _stream_ollama_chat(
            base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中", cancel_event=cancel_event
        )

    if status != 200 and vision_b64:
        if on_progress:
            on_progress(15, "画像非対応LLMのためテキストのみで変換中…")
        payload = _build_chat_payload(
            model, _strip_images_from_messages(messages), None, profile["num_predict"], 0.4, memory_mode, for_drawing=True, num_ctx=ctx_size
        )
        eng, thinking, _, done_reason = _stream_ollama_chat(
            base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中", cancel_event=cancel_event
        )

    if not eng:
        _check_cancel(cancel_event)
        if on_progress:
            on_progress(25, _retry_reason_message(done_reason, bool(thinking), for_drawing=True))
        payload = _build_chat_payload(
            model, messages, False, 768, 0.4, memory_mode, for_drawing=True, num_ctx=ctx_size
        )
        eng, _, retry_status, _ = _stream_ollama_chat(
            base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中", cancel_event=cancel_event
        )
        if retry_status != 200 and vision_b64:
            payload = _build_chat_payload(
                model, _strip_images_from_messages(messages), False, 768, 0.4, memory_mode, for_drawing=True, num_ctx=ctx_size
            )
            eng, _, _, _ = _stream_ollama_chat(
                base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中", cancel_event=cancel_event
            )

    if not eng:
        _check_cancel(cancel_event)
        if on_progress:
            on_progress(35, "文脈を整理して再変換中…")
        short_msgs = [messages[0]] + _strip_images_from_messages(messages[-3:])
        payload = _build_chat_payload(
            model, short_msgs, False, 512, 0.4, memory_mode, for_drawing=True, num_ctx=8192
        )
        eng, _, _, _ = _stream_ollama_chat(
            base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中", cancel_event=cancel_event
        )

    eng = eng.strip().strip('"').strip("'").strip()
    if not eng:
        raise RuntimeError(
            "LLMから英語プロンプトが返ってきませんでした。思考レベルを「低」または「無制限」へ切り替えてお試しください。"
        )

    eng = _ensure_character_tags_present(eng, character_info, user_text, is_natural)

    low_eng = eng.lower()
    if composite_mode == "repose_cutout":
        if "simple background" not in low_eng and "white background" not in low_eng:
            eng = (eng + ", simple background, solid white background, plain background") if not is_natural else (eng + " Isolated on a completely plain solid white background with no scenery.")
        if "anime" not in low_eng:
            eng = ("2D anime illustration style, cel shading, " + eng) if not is_natural else ("2D Japanese anime illustration style. " + eng)
    elif (real_anime_fusion or composite_mode in ("repose", "spatial", "spatial_placed")) and "anime" not in low_eng:
        eng = ("2D anime illustration style character, cel shading. " + eng) if is_natural else ("anime style, 2d illustration, cel shading, " + eng)
    elif style_mode == "anime" and "anime" not in low_eng:
        eng = f"{style_prefix}{eng}"
    elif style_mode == "photo" and "photo" not in low_eng:
        eng = f"{style_prefix}{eng}"

    if on_progress:
        on_progress(100, "プロンプト変換完了")
    return {"prompt": eng.strip(), "thinking": thinking}
def unload_llm_model(base_url: str, model: str) -> None:
    """Ollama へ keep_alive: 0 を送り、ComfyUI 動画生成前に VRAM を確実に解放する"""
    if not base_url or not model:
        return
    try:
        requests.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={"model": model, "messages": [], "keep_alive": 0},
            timeout=5,
        )
    except Exception:
        pass


def make_video_prompt(
    base_url: str,
    model: str,
    user_text: str,
    duration_sec: float = 5.0,
    has_start_image: bool = False,
    start_image_data_url: str = "",
    audio_enabled: bool = True,
    character_info: dict | None = None,
    think_level: str = "medium",
    history: list[dict] | None = None,
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """
    日本語の動画指示から MiniMax H3 向けの構造化プロンプトを作成する。
    完了直後に keep_alive: 0 で VRAM を解放して ComfyUI へ渡す。
    """
    _check_cancel(cancel_event)
    profile = THINK_PROFILES.get(think_level, THINK_PROFILES["medium"])
    ctx_size = int(profile.get("num_ctx", 8192))
    budget_hint = _think_budget_hint(think_level)

    vision_b64 = _prepare_vision_b64(start_image_data_url) if (has_start_image and start_image_data_url) else ""
    char_line = ""
    if character_info and (character_info.get("prompt_tags") or character_info.get("summary_ja")):
        char_line = (
            f"CHARACTER TO KEEP ({character_info.get('name', 'Character')}): "
            f"{character_info.get('prompt_tags', '')} ({character_info.get('summary_ja', '')}). "
        )

    audio_rule = (
        "Include an 'Audio:' section specifying spoken dialogue in the requested language for lip-sync (if any), "
        "concrete sound effects (SFX), ambient sounds, and fitting background music (BGM)."
        if audio_enabled
        else "Keep audio silent / no background music, no speech, minimal silence."
    )
    i2v_rule = (
        "This is an IMAGE-TO-VIDEO (I2V) shot: preserve the exact appearance, art style (keep 2D anime as 2D anime), "
        "face, hair, outfit, and background layout of the provided starting frame, and focus on natural motion."
        if has_start_image
        else "This is a TEXT-TO-VIDEO (T2V) shot: describe the scene, character, lighting, and motion clearly from scratch."
    )

    system_msg = (
        "You are an expert director and prompt writer for MiniMax H3 (video + native stereo audio generation). "
        f"{budget_hint}"
        f"{i2v_rule} "
        f"{char_line}"
        f"Target duration: about {round(float(duration_sec), 1)} seconds. "
        "Write ONE structured English prompt using this exact layout:\n"
        "[Scene & Style]: visual style, setting, lighting, character appearance\n"
        "[Action & Motion]: clear step-by-step motion, facial expressions, physics\n"
        "[Camera & Cuts]: camera movement (e.g. slow dolly-in, static tripod, pan right) and cut pacing\n"
        "[Audio]: lip-sync dialogue (if requested), SFX, ambient audio, and BGM\n"
        f"{audio_rule} "
        "Output ONLY the structured prompt with no extra commentary."
    )

    messages = [{"role": "system", "content": system_msg}]
    for h in (history or [])[-4:]:
        role = h.get("role")
        content = h.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    user_msg = {"role": "user", "content": f"Create a MiniMax H3 video prompt for:\n{user_text}"}
    if vision_b64:
        user_msg["images"] = [vision_b64]
    messages.append(user_msg)

    if on_progress:
        on_progress(6, f"LLM ({model}) で動画プロンプトを構築中…")

    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": 0,  # 動画生成前に VRAM を空ける
        "options": {
            "num_predict": profile["num_predict"],
            "num_ctx": ctx_size,
            "temperature": 0.45,
        },
    }
    if profile["think"] is not None:
        payload["think"] = profile["think"]

    try:
        eng, thinking, status, _ = _stream_ollama_chat(
            base_url,
            payload,
            on_progress=on_progress,
            phase_label="動画プロンプト作成中",
            cancel_event=cancel_event,
        )
        if status != 200 and vision_b64:
            payload["messages"] = _strip_images_from_messages(messages)
            payload.pop("think", None)
            eng, thinking, _, _ = _stream_ollama_chat(
                base_url,
                payload,
                on_progress=on_progress,
                phase_label="動画プロンプト作成中",
                cancel_event=cancel_event,
            )
        if not eng:
            payload["think"] = False
            payload["options"]["num_predict"] = 768
            eng, _, _, _ = _stream_ollama_chat(
                base_url,
                payload,
                on_progress=on_progress,
                phase_label="動画プロンプト作成中",
                cancel_event=cancel_event,
            )
    finally:
        # 念押しで明示的に VRAM からアンロード
        unload_llm_model(base_url, model)

    eng = (eng or "").strip()
    if not eng:
        raise RuntimeError("動画プロンプトを生成できませんでした。思考レベルを「低」にして再試行してください。")

    if on_progress:
        on_progress(15, "LLMのVRAM解放完了。ComfyUIへ引き継ぎ中…")
    return {"prompt": eng, "thinking": thinking}
