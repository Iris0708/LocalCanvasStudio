import base64
import io
import json
import re
import threading
import requests
from PIL import Image


class RequestCancelled(Exception):
    """ユーザーによる途中停止を表す例外"""


_active_resp_lock = threading.Lock()
_active_responses: list = []


def _is_cancelled(cancel_event: threading.Event | None) -> bool:
    return cancel_event is not None and cancel_event.is_set()


def abort_active_requests() -> None:
    """実行中の Ollama HTTP ストリームを強制切断する"""
    with _active_resp_lock:
        targets = list(_active_responses)
        _active_responses.clear()
    for resp in targets:
        try:
            resp.close()
        except Exception:
            pass


def check_ollama(base_url: str) -> dict:
    try:
        res = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=3)
        res.raise_for_status()
        data = res.json()
        raw_models = data.get("models") or []
        names = []
        details = []
        for m in raw_models:
            name = str(m.get("name") or "").strip()
            if not name:
                continue
            names.append(name)
            size_b = float(m.get("size") or 0)
            details.append({
                "name": name,
                "size_gb": round(size_b / (1024 ** 3), 2),
            })
        return {"ok": True, "models": names, "model_details": details}
    except Exception as e:
        return {"ok": False, "models": [], "model_details": [], "error": str(e)}


def delete_model(base_url: str, model_name: str) -> dict:
    target = (model_name or "").strip()
    if not target:
        return {"ok": False, "error": "削除対象のモデル名が空です。"}
    try:
        res = requests.delete(
            f"{base_url.rstrip('/')}/api/delete",
            json={"name": target},
            timeout=15,
        )
        if res.status_code >= 400:
            return {"ok": False, "error": f"HTTP {res.status_code}: {res.text[:200]}"}
        return {"ok": True, "deleted": target}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def pick_default_model(models: list[str], configured: str = "") -> str:
    if not models:
        return ""
    if configured and configured in models:
        return configured
    # 画像認識対応・日本語が得意なモデルを優先
    preferred_keys = (
        "qwen3.5",
        "gemma-4",
        "gemma4",
        "qwen2.5vl",
        "qwen3",
        "gemma3",
        "llama3",
    )
    for kw in preferred_keys:
        for m in models:
            if kw in m.lower():
                return m
    return models[0]


def unload_llm_model(base_url: str, model: str) -> None:
    """VRAM を即座に解放するため keep_alive: 0 を送信する"""
    if not model:
        return
    try:
        requests.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={"model": model, "prompt": "", "keep_alive": 0},
            timeout=8,
        )
    except Exception:
        pass


def parse_size_from_text(text: str, default_w: int, default_h: int) -> tuple[int, int]:
    """ユーザーの指示文に明示的な解像度指定があれば反映し、なければデフォルト値を返す"""
    s = str(text or "")
    m = re.search(r"(\d{3,4})\s*[xX×\*]\s*(\d{3,4})", s)
    if m:
        w = max(256, min(4096, int(m.group(1))))
        h = max(256, min(4096, int(m.group(2))))
        return w, h
    return int(default_w), int(default_h)


def _trim_history(
    history: list[dict] | None,
    max_messages: int = 60,
    max_chars: int = 24000,
) -> list[dict]:
    """直近の会話履歴を件数・総文字数の両方で安全にトリミングして返す"""
    if not history:
        return []
    sliced = history[-max_messages:]
    picked: list[dict] = []
    total = 0
    for msg in reversed(sliced):
        role = str(msg.get("role") or "").strip()
        content = str(msg.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        if len(content) > 2400:
            content = content[:2400] + "…"
        if picked and (total + len(content) > max_chars):
            break
        picked.append({"role": role, "content": content})
        total += len(content)
    picked.reverse()
    return picked


def _encode_image_for_ollama(image_data_url: str, max_side: int = 1024) -> str:
    """data URL を Ollama Vision 向けにリサイズした Base64（ヘッダ無し）へ変換する"""
    if not image_data_url:
        return ""
    try:
        raw_b64 = image_data_url.split(",", 1)[-1] if "," in image_data_url else image_data_url
        img_bytes = base64.b64decode(raw_b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            img = img.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return image_data_url.split(",", 1)[-1] if "," in image_data_url else image_data_url


def _strip_think_tags(text: str) -> tuple[str, str]:
    """<think>...</think> タグを分離して (clean_text, thinking_text) を返す"""
    raw = str(text or "")
    thoughts = re.findall(r"<think>(.*?)</think>", raw, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    # 閉じタグが途中で切れた場合のフォールバック
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        thoughts.append(cleaned[idx + 7:].strip())
        cleaned = cleaned[:idx].strip()
    return cleaned, "\n".join(t.strip() for t in thoughts if t.strip())


def _think_options(think_level: str, memory_mode: str = "handoff", for_prompt: bool = False) -> tuple[dict, bool | None]:
    lv = (think_level or "medium").strip().lower()
    if for_prompt:
        num_predict_map = {"low": 512, "medium": 1024, "high": 2048, "unlimited": 4096}
    else:
        num_predict_map = {"low": 1024, "medium": 2048, "high": 4096, "unlimited": -1}

    opts: dict = {
        "temperature": 0.45 if for_prompt else 0.7,
        "num_predict": num_predict_map.get(lv, 1024 if for_prompt else 2048),
        "num_ctx": 16384 if lv in ("high", "unlimited") else 8192,
    }
    if memory_mode == "llm_cpu":
        opts["num_gpu"] = 0

    think_flag: bool | None = False if lv == "low" else True
    return opts, think_flag


def _stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    options: dict,
    keep_alive: str | int = "5m",
    think_flag: bool | None = None,
    on_progress=None,
    cancel_event: threading.Event | None = None,
    progress_start: int = 10,
    progress_end: int = 95,
    status_label: str = "応答を作成中…",
) -> tuple[str, str]:
    """Ollama /api/chat をストリーミング実行し、(reply_text, thinking_text) を返す"""
    if _is_cancelled(cancel_event):
        raise RequestCancelled()

    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": options,
        "keep_alive": keep_alive,
    }
    if think_flag is not None:
        payload["think"] = think_flag

    def _run_once(req_payload: dict) -> tuple[str, str, int]:
        resp = requests.post(url, json=req_payload, stream=True, timeout=(15, 300))
        with _active_resp_lock:
            _active_responses.append(resp)
        try:
            if resp.status_code >= 400:
                body = ""
                try:
                    body = resp.text[:400]
                except Exception:
                    pass
                return "", body, resp.status_code

            content_parts: list[str] = []
            thinking_parts: list[str] = []
            tok_count = 0
            if on_progress:
                on_progress(progress_start, status_label)

            for raw_line in resp.iter_lines(decode_unicode=True):
                if _is_cancelled(cancel_event):
                    raise RequestCancelled()
                if not raw_line:
                    continue
                try:
                    chunk = json.loads(raw_line)
                except Exception:
                    continue

                if chunk.get("error"):
                    raise RuntimeError(str(chunk["error"]))

                msg = chunk.get("message") or {}
                th = msg.get("thinking")
                if th:
                    thinking_parts.append(str(th))
                    tok_count += 1
                    if on_progress and tok_count % 12 == 0:
                        pct = min(progress_end - 5, progress_start + int(tok_count * 0.25))
                        on_progress(pct, "思考中…")

                ct = msg.get("content")
                if ct:
                    content_parts.append(str(ct))
                    tok_count += 1
                    if on_progress and tok_count % 8 == 0:
                        pct = min(progress_end, progress_start + int(tok_count * 0.45))
                        on_progress(pct, status_label)

                if chunk.get("done"):
                    break

            full_text = "".join(content_parts)
            clean_text, tag_think = _strip_think_tags(full_text)
            all_think = "\n".join(
                p for p in ["".join(thinking_parts).strip(), tag_think.strip()] if p
            )
            return clean_text, all_think, 200
        except RequestCancelled:
            raise
        except Exception:
            if _is_cancelled(cancel_event):
                raise RequestCancelled()
            raise
        finally:
            with _active_resp_lock:
                if resp in _active_responses:
                    _active_responses.remove(resp)
            try:
                resp.close()
            except Exception:
                pass

    text, thinking, status = _run_once(payload)
    # think パラメータ非対応モデルで 400 が返った場合は think を外して自動リトライ
    if status == 400 and "think" in payload:
        retry_payload = dict(payload)
        retry_payload.pop("think", None)
        text, thinking, status = _run_once(retry_payload)

    # 画像入力非対応モデルでエラーになった場合は画像を除いてフォールバック
    if status >= 400 and any("images" in m for m in messages):
        no_img_msgs = [{k: v for k, v in m.items() if k != "images"} for m in messages]
        retry_payload = dict(payload, messages=no_img_msgs)
        retry_payload.pop("think", None)
        text, thinking, status = _run_once(retry_payload)

    if status >= 400:
        raise RuntimeError(f"Ollama HTTP {status}: {thinking}")

    if on_progress:
        on_progress(progress_end, "完了")
    return text.strip(), thinking.strip()
    def _extract_json_block(raw_text: str) -> dict | None:
    s = str(raw_text or "").strip()
    if not s:
        return None
    # ```json ... ``` の除去
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    cand = m_fence.group(1) if m_fence else s
    if not cand.startswith("{"):
        m_obj = re.search(r"\{.*\}", cand, flags=re.DOTALL)
        if m_obj:
            cand = m_obj.group(0)
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _clean_prompt_output(text: str) -> str:
    s = str(text or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    s = re.sub(r"^(?:prompt|english prompt|video prompt)\s*:\s*", "", s, flags=re.IGNORECASE)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    joined = " ".join(lines).strip()
    if len(joined) >= 2 and joined[0] == joined[-1] and joined[0] in ('"', "'"):
        joined = joined[1:-1].strip()
    return joined


def _character_context_ja(character_info: dict | None) -> str:
    if not character_info:
        return ""
    name = str(character_info.get("name") or "").strip()
    summary = str(character_info.get("summary_ja") or "").strip()
    tags = str(character_info.get("prompt_tags") or "").strip()
    parts = [f"現在選択中のキャラクター: {name}"]
    if summary:
        parts.append(f"見た目の特徴(日本語): {summary}")
    if tags:
        parts.append(f"見た目の特徴(英語タグ): {tags}")
    return "\n".join(parts)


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
    sys_lines = [
        "あなたは Local Canvas Studio (LCS) の創作アシスタントです。",
        "日本語で自然かつ的確に、イラストの構図・画風・キャラ設定・動画の脚本やカメラワーク・セリフ演出などの相談に乗ってください。",
        "ユーザーから要望があればそのまま画像生成や動画生成に活かせる具体的な案を提案してください。",
    ]
    char_ctx = _character_context_ja(character_info)
    if char_ctx:
        sys_lines.append("")
        sys_lines.append("以下のキャラクターが現在選択されています。会話や提案に自然に反映してください。")
        sys_lines.append(char_ctx)

    messages: list[dict] = [{"role": "system", "content": "\n".join(sys_lines)}]
    messages.extend(_trim_history(history, max_messages=60, max_chars=24000))

    user_msg: dict = {"role": "user", "content": str(user_text or "").strip()}
    if image_data_url:
        b64 = _encode_image_for_ollama(image_data_url)
        if b64:
            user_msg["images"] = [b64]
    messages.append(user_msg)

    opts, think_flag = _think_options(think_level, memory_mode=memory_mode, for_prompt=False)
    reply, thinking = _stream_chat(
        base_url=base_url,
        model=model,
        messages=messages,
        options=opts,
        keep_alive="5m",
        think_flag=think_flag,
        on_progress=on_progress,
        cancel_event=cancel_event,
        status_label="返答を作成中…",
    )
    return {"text": reply or "（応答が空でした）", "thinking": thinking}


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
    fam = (model_family or "AUTO").upper()
    style_hint = {
        "photo": "Photorealistic photography style, natural lighting, sharp focus.",
        "anime": "High-quality anime illustration style, crisp lineart, vibrant colors.",
    }.get(style_mode, "Match the style requested by the user naturally.")

    is_tag_family = fam in ("ANIMA", "SDXL", "SD1.5")
    is_edit_model = fam in ("KONTEXT", "QWEN_EDIT")

    rules = [
        "You are an expert prompt engineer for image generation.",
        "Convert the user's request (and recent chat context if relevant) into ONE single English prompt.",
        "Output ONLY the final English prompt text. Do NOT add explanations, labels, markdown, or Japanese text.",
        f"Style guideline: {style_hint}",
    ]

    if composite_mode == "repose_cutout":
        rules.append(
            "IMPORTANT: Generate ONLY the single character in the requested new pose on a completely clean, "
            "plain solid white background (simple white background, isolated character, full body or requested framing, "
            "no scenery, no background objects, no ground shadows) so it can be cleanly cut out."
        )
    elif is_edit_model and image_data_url and not has_mask:
        if has_ref_character_image:
            rules.append(
                "This is a 2-image reference edit: Image 1 is the background photo/scene, and Image 2 is the character reference. "
                "Write a clear English edit instruction to seamlessly place the character from Image 2 into Image 1 with natural pose interaction, "
                "matching ambient lighting, contact shadows, and reflections while preserving the background scene and the character's identity."
            )
        elif real_anime_fusion or composite_mode in ("spatial", "spatial_placed"):
            rules.append(
                "Write a clear English spatial-fusion edit instruction for the attached photograph: seamlessly integrate the anime-style character "
                "into the real-world scene with realistic ambient lighting, cast/contact shadows, leaning/contact points, and subtle reflections "
                "without altering the rest of the background photograph."
            )
        else:
            rules.append(
                "Write a clear, direct English image-editing instruction describing only what to change in the attached image "
                "while keeping all untouched areas, composition, and identity consistent."
            )
    elif has_mask:
        rules.append(
            "This prompt is for inpainting the masked region of the attached image. "
            "Describe the desired content of the edited region seamlessly blending with the surrounding image."
        )
    elif is_tag_family:
        rules.append(
            "Format as concise comma-separated English descriptive tags/phrases (subject, appearance, outfit, pose, expression, setting, lighting, quality)."
        )
    else:
        rules.append(
            "Format as rich, natural English descriptive sentences (subject, pose, expression, environment, lighting, camera composition)."
        )

    if character_info:
        ctags = str(character_info.get("prompt_tags") or "").strip()
        csum = str(character_info.get("summary_ja") or "").strip()
        cname = str(character_info.get("name") or "").strip()
        if ctags or csum:
            rules.append(
                f"Preserve this selected character ({cname}) accurately in the prompt: "
                f"tags=[{ctags}], summary=[{csum}]."
            )

    messages: list[dict] = [{"role": "system", "content": "\n".join(rules)}]
    messages.extend(_trim_history(history, max_messages=20, max_chars=8000))

    user_msg: dict = {"role": "user", "content": str(user_text or "").strip()}
    if image_data_url:
        b64 = _encode_image_for_ollama(image_data_url, max_side=768)
        if b64:
            user_msg["images"] = [b64]
    messages.append(user_msg)

    opts, think_flag = _think_options(think_level, memory_mode=memory_mode, for_prompt=True)
    keep_alive = 0 if memory_mode == "handoff" else "5m"
    raw_out, thinking = _stream_chat(
        base_url=base_url,
        model=model,
        messages=messages,
        options=opts,
        keep_alive=keep_alive,
        think_flag=think_flag,
        on_progress=on_progress,
        cancel_event=cancel_event,
        status_label="英語プロンプトを作成中…",
    )
    cleaned = _clean_prompt_output(raw_out) or str(user_text or "").strip()
    return {"prompt": cleaned, "thinking": thinking}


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
    rules = [
        "You are an expert prompt writer for the MiniMax H3 video-and-audio generation model.",
        f"Target clip duration is approximately {duration_sec:.1f} seconds.",
        "Convert the user's request (and recent chat script/storyboard context if relevant) into ONE cohesive, vivid English video prompt.",
        "Include: subject appearance, smooth temporal motion progression, subtle secondary motion (hair, clothes, wind, particles), camera movement (pan/dolly/zoom/static), lighting, and visual style.",
        "Output ONLY the final prompt text with no markdown, no bullet points, and no commentary.",
    ]
    if has_start_image:
        rules.append(
            "This is Image-to-Video (I2V): the attached image is the exact starting frame. "
            "Maintain the exact art style, character appearance, outfit, and background of the starting frame, and focus on natural motion unfolding from that frame."
        )
    if audio_enabled:
        rules.append(
            "Audio is ENABLED: naturally include matching ambient sounds, sound effects, background music mood, and if the user specifies spoken dialogue, "
            "include the spoken line clearly (keep Japanese spoken dialogue inside quotes if the user requested Japanese speech)."
        )
    else:
        rules.append("Audio is DISABLED: focus purely on visual motion and cinematography.")

    if character_info:
        ctags = str(character_info.get("prompt_tags") or "").strip()
        cname = str(character_info.get("name") or "").strip()
        if ctags:
            rules.append(f"Selected character ({cname}) visual traits to keep consistent: {ctags}")

    messages: list[dict] = [{"role": "system", "content": "\n".join(rules)}]
    messages.extend(_trim_history(history, max_messages=30, max_chars=12000))

    user_msg: dict = {"role": "user", "content": str(user_text or "").strip()}
    if start_image_data_url:
        b64 = _encode_image_for_ollama(start_image_data_url, max_side=768)
        if b64:
            user_msg["images"] = [b64]
    messages.append(user_msg)

    opts, think_flag = _think_options(think_level, memory_mode="handoff", for_prompt=True)
    raw_out, thinking = _stream_chat(
        base_url=base_url,
        model=model,
        messages=messages,
        options=opts,
        keep_alive=0,
        think_flag=think_flag,
        on_progress=on_progress,
        cancel_event=cancel_event,
        status_label="動画用プロンプトを作成中…",
    )
    cleaned = _clean_prompt_output(raw_out) or str(user_text or "").strip()
    return {"prompt": cleaned, "thinking": thinking}


def make_outpaint_prompt(
    base_url: str,
    model: str,
    start_image_data_url: str,
    target_w: int,
    target_h: int,
    user_text: str = "",
    model_family: str = "AUTO",
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> str:
    """I2V 開始フレームの足りない余白だけを背景の続きで自然に補完するための短い英語プロンプトを作る"""
    fallback = (
        "seamless background extension matching the exact art style, lighting, colors, sky and scenery of the original image, "
        "natural continuation of the environment only, empty extended margins, no extra people, no duplicate characters"
    )
    if not start_image_data_url or not model:
        return fallback

    fam = (model_family or "AUTO").upper()
    orient = "wider horizontal" if target_w > target_h else ("taller vertical" if target_h > target_w else "square")
    if fam in ("KONTEXT", "QWEN_EDIT"):
        sys_txt = (
            f"Write ONE short English outpainting instruction to expand the {orient} background margins of the image. "
            "Keep the original central artwork and subject completely untouched; seamlessly continue only the surrounding background, sky, ground, lighting, and exact art style into the outer edges without adding extra people. "
            "Output ONLY the English instruction."
        )
    else:
        sys_txt = (
            f"Look at the image and write ONE concise English prompt describing ONLY the art style, lighting, color palette, and surrounding background scenery "
            f"needed to seamlessly outpaint the missing {orient} edges. "
            "Do NOT add new characters or duplicate people. Output ONLY the English prompt."
        )

    b64 = _encode_image_for_ollama(start_image_data_url, max_side=640)
    user_msg: dict = {
        "role": "user",
        "content": f"Target aspect: {target_w}x{target_h}. Scene hint: {str(user_text or '')[:200]}",
    }
    if b64:
        user_msg["images"] = [b64]

    try:
        opts = {"temperature": 0.25, "num_predict": 220, "num_ctx": 4096}
        raw_out, _ = _stream_chat(
            base_url=base_url,
            model=model,
            messages=[{"role": "system", "content": sys_txt}, user_msg],
            options=opts,
            keep_alive=0,
            think_flag=False,
            on_progress=on_progress,
            cancel_event=cancel_event,
            progress_start=10,
            progress_end=20,
            status_label="背景の続きを解析中…",
        )
        cleaned = _clean_prompt_output(raw_out)
        if cleaned:
            return f"{cleaned}, seamless background continuation, no extra people"
    except RequestCancelled:
        raise
    except Exception:
        pass
    return fallback


def detect_edit_regions_via_vision(
    base_url: str,
    model: str,
    user_text: str,
    image_data_url: str,
    target_part: str = "auto",
    cancel_event: threading.Event | None = None,
    on_progress=None,
) -> dict:
    sys_txt = (
        "You are an image region detector for inpainting. "
        "Given an image and an edit request, return ONLY valid JSON with keys: "
        '{"detected": true/false, "boxes": [[x1, y1, x2, y2]], "denoise": 0.45-0.95, "reason": "short Japanese explanation"}. '
        "Coordinates must be integers from 0 to 1000 (0=top/left, 1000=bottom/right). "
        "If the request affects the whole image (e.g. overall lighting or style), return boxes=[[0,0,1000,1000]] and denoise around 0.55."
    )
    b64 = _encode_image_for_ollama(image_data_url, max_side=768)
    user_msg: dict = {
        "role": "user",
        "content": f"Target part hint: {target_part}\nEdit request: {user_text}",
    }
    if b64:
        user_msg["images"] = [b64]

    opts = {"temperature": 0.15, "num_predict": 512, "num_ctx": 4096}
    raw_out, _ = _stream_chat(
        base_url=base_url,
        model=model,
        messages=[{"role": "system", "content": sys_txt}, user_msg],
        options=opts,
        keep_alive="5m",
        think_flag=False,
        on_progress=on_progress,
        cancel_event=cancel_event,
        progress_start=8,
        progress_end=45,
        status_label="変更範囲を認識中…",
    )
    data = _extract_json_block(raw_out) or {}
    boxes = data.get("boxes") if isinstance(data.get("boxes"), list) else []
    denoise = 0.78
    try:
        denoise = float(data.get("denoise", 0.78))
    except Exception:
        denoise = 0.78
    return {
        "detected": bool(data.get("detected", bool(boxes))),
        "boxes": boxes,
        "denoise": max(0.35, min(0.95, denoise)),
        "reason": str(data.get("reason") or "変更範囲を自動検出しました"),
    }


def extract_character_profile(
    base_url: str,
    model: str,
    image_data_url: str,
    hint_name: str = "",
    cancel_event: threading.Event | None = None,
) -> dict:
    sys_txt = (
        "Analyze the main character/subject in the image and return ONLY valid JSON with keys: "
        '{"name": "short Japanese name", '
        '"summary_ja": "concise Japanese summary of hair, eyes, outfit, vibe", '
        '"prompt_tags": "detailed comma-separated English visual tags describing fixed appearance (hair color/style, eye color, face, outfit, accessories; exclude background)", '
        '"subject_box": [x1, y1, x2, y2]}. '
        "subject_box coordinates are integers 0..1000 tightly enclosing the main subject."
    )
    b64 = _encode_image_for_ollama(image_data_url, max_side=768)
    user_msg: dict = {
        "role": "user",
        "content": f"Name hint (keep if provided): {hint_name}" if hint_name else "Extract character profile.",
    }
    if b64:
        user_msg["images"] = [b64]

    opts = {"temperature": 0.2, "num_predict": 768, "num_ctx": 4096}
    raw_out, _ = _stream_chat(
        base_url=base_url,
        model=model,
        messages=[{"role": "system", "content": sys_txt}, user_msg],
        options=opts,
        keep_alive="5m",
        think_flag=False,
        cancel_event=cancel_event,
    )
    data = _extract_json_block(raw_out) or {}
    box = data.get("subject_box")
    if not (isinstance(box, list) and len(box) >= 4):
        box = None
    return {
        "name": str(data.get("name") or hint_name or "マイキャラ").strip()[:40],
        "summary_ja": str(data.get("summary_ja") or "").strip()[:200],
        "prompt_tags": str(data.get("prompt_tags") or "").strip(),
        "subject_box": box,
    }
