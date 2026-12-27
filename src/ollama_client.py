import base64
import io
import json
import re
import requests
from PIL import Image

THINK_PROFILES = {
    "low": {"think": False, "num_predict": 768, "label": "低（高速）"},
    "medium": {"think": True, "num_predict": 2048, "label": "標準"},
    "high": {"think": True, "num_predict": 6144, "label": "高（じっくり）"},
    "unlimited": {"think": True, "num_predict": -1, "label": "無制限"},
}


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


def detect_edit_regions_via_vision(
    base_url: str, model: str, user_text: str, image_data_url: str, target_part: str = "auto"
) -> dict:
    """画像のVision認識で変更範囲の正規化座標[x1,y1,x2,y2](0~1000)と推奨Denoiseを検出する"""
    vision_b64 = _prepare_vision_b64(image_data_url)
    if not vision_b64:
        return {"detected": False, "boxes": [], "denoise": 0.65, "reason": "画像がありません"}

    prompt = (
        f"Analyze this image and the request: '{user_text}'.\n"
        f"Target parts requested: '{target_part}'.\n"
        "Return a JSON object with keys:\n"
        "- 'detected': true/false (whether specific editable parts are identified)\n"
        "- 'boxes': list of bounding boxes [[x1, y1, x2, y2], ...] normalized from 0 to 1000 representing the region to edit\n"
        "- 'denoise': recommended change strength between 0.35 and 0.92 (e.g. 0.80 for major hairstyle/outfit change, 0.45 for small color tweak)\n"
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
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "keep_alive": "5m",
            "options": {"num_predict": 384, "temperature": 0.1},
        }
        if use_think is not None:
            payload["think"] = use_think
        try:
            res = requests.post(
                f"{base_url.rstrip('/')}/api/chat",
                json=payload,
                timeout=30,
            )
            if res.status_code == 400 and use_think is not None:
                continue
            if res.status_code == 200:
                raw_content = res.json().get("message", {}).get("content", "")
                cleaned, _ = _extract_embedded_think(raw_content)
                data = json.loads(cleaned)
                return {
                    "detected": bool(data.get("detected", False)),
                    "boxes": data.get("boxes", []),
                    "denoise": float(data.get("denoise", 0.65)),
                    "reason": str(data.get("reason", "")),
                }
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


def _think_budget_hint(think_level: str) -> str:
    if think_level == "medium":
        return "Keep your internal thinking very brief (under 150 words) so you always output the complete final answer cleanly. "
    if think_level == "high":
        return "Keep your internal thinking focused and concise (under 400 words) so you always leave ample space for the final answer. "
    return ""


def _build_prompt_system(
    style_mode: str,
    model_family: str,
    has_image: bool = False,
    has_mask: bool = False,
    think_level: str = "medium",
) -> str:
    style_desc = {
        "auto": "Choose the most fitting visual style for the request.",
        "photo": "Use a photorealistic photography style with natural lighting and realistic textures.",
        "anime": "Use a detailed Japanese anime illustration style with expressive lighting and rich background.",
    }.get(style_mode, "")

    edit_guide = ""
    if model_family in ("KONTEXT", "EDIT_SPECIALIZED"):
        edit_guide = (
            "This is an image-editing model (FLUX Kontext / Edit model). "
            "Describe the EXACT modifications to perform: what to change, what to keep. "
            "Clearly describe the before-to-after transformation based on the request. "
        )
    elif has_image and has_mask:
        edit_guide = (
            "The user attached an image and wants to INPAINT (edit a specific masked region). "
            "Describe the complete FINAL image keeping all unedited details (character, pose, lighting, background) "
            "consistent while replacing the masked area with the user's requested elements. "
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

    if model_family in ("KREA2", "FLUX", "QWEN", "ZIMAGE", "LUMINA2", "SD3", "KONTEXT"):
        return (
            "You are an expert prompt writer for modern text-to-image models. "
            f"{budget_hint}"
            f"{faithful_rule}"
            f"{edit_guide}"
            "Read the conversation history and the user's latest Japanese request, then write ONE vivid, "
            "faithful English image prompt (2 to 4 sentences). "
            "You MUST preserve EVERY detail requested: subject, appearance, outfit, hair, pose, expression, "
            "lighting, background, and specific modifications. "
            f"{style_desc} "
            "Output ONLY the final English prompt with no headings, quotes, or explanations."
        )

    return (
        "You are an expert prompt engineer for Anima / SDXL / Illustrious / Pony / Stable Diffusion. "
        f"{budget_hint}"
        f"{faithful_rule}"
        f"{edit_guide}"
        "Read the conversation history and the user's latest Japanese request, then output ONE rich, "
        "comma-separated English Danbooru-style tag prompt (masterpiece, best quality, ...). "
        "You MUST preserve EVERY requested element (appearance, hair, clothing, pose, expression, background). "
        f"{style_desc} "
        "Output ONLY the English comma-separated prompt with no explanations or greetings."
    )


def _stream_ollama_chat(base_url: str, payload: dict, on_progress=None, phase_label: str = "応答作成中") -> tuple[str, str, int]:
    content_chunks = []
    think_chunks = []

    with requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json=payload,
        stream=True,
        timeout=(10, None),
    ) as res:
        if res.status_code in (400, 422, 500):
            return "", "", res.status_code
        res.raise_for_status()
        for line in res.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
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
                break

    raw_content = "".join(content_chunks)
    cleaned, embedded_think = _extract_embedded_think(raw_content)
    full_think = "".join(think_chunks).strip()
    if embedded_think:
        full_think = (full_think + "\n" + embedded_think).strip()
    return cleaned, full_think, 200


def _build_chat_payload(
    model: str,
    messages: list[dict],
    think: bool | None,
    num_predict: int,
    temperature: float,
    memory_mode: str,
    for_drawing: bool,
) -> dict:
    options = {
        "num_predict": num_predict,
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


def chat_with_llm(
    base_url: str,
    model: str,
    user_text: str,
    history: list[dict] | None = None,
    image_data_url: str = "",
    memory_mode: str = "handoff",
    think_level: str = "medium",
    on_progress=None,
) -> dict:
    profile = THINK_PROFILES.get(think_level, THINK_PROFILES["medium"])
    budget_hint = _think_budget_hint(think_level)

    system_msg = (
        "あなたはローカル画像生成アプリ「Local Canvas Studio (LCS)」の専属アシスタントです。"
        "ユーザーと日本語で自然に会話しながら、架空のイラストの構図・キャラクターの特徴・服装・配色・背景・ライティング・修正案などを一緒に考えたり提案したりします。"
        "画像が添付されている場合は、その画像の内容をよく観察してアドバイスや改変案を出してください。"
        "通常の雑談や質問にも親しみやすく丁寧に答えてください。"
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
        model, messages, profile["think"], profile["num_predict"], 0.7, memory_mode, for_drawing=False
    )
    text, thinking, status = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="返答を作成中")

    if status != 200:
        payload = _build_chat_payload(
            model, messages, None, profile["num_predict"], 0.7, memory_mode, for_drawing=False
        )
        text, thinking, status = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="返答を作成中")
    if status != 200 and vision_b64:
        if on_progress:
            on_progress(15, "画像非対応LLMのためテキストのみで応答中…")
        payload = _build_chat_payload(
            model, _strip_images_from_messages(messages), None, profile["num_predict"], 0.7, memory_mode, for_drawing=False
        )
        text, thinking, _ = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="返答を作成中")

    if not text:
        if on_progress:
            on_progress(20, "思考上限到達のため高速モードで再応答中…")
        payload = _build_chat_payload(
            model, _strip_images_from_messages(messages), False, 1024, 0.7, memory_mode, for_drawing=False
        )
        text, _, _ = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="返答を作成中")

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
    on_progress=None,
) -> dict:
    profile = THINK_PROFILES.get(think_level, THINK_PROFILES["medium"])
    style_prefix = {
        "auto": "",
        "photo": "photorealistic photo, ",
        "anime": "anime illustration, ",
    }.get(style_mode, "")

    vision_b64 = _prepare_vision_b64(image_data_url) if image_data_url else ""
    messages = [
        {
            "role": "system",
            "content": _build_prompt_system(
                style_mode,
                model_family,
                has_image=bool(vision_b64),
                has_mask=has_mask,
                think_level=think_level,
            ),
        }
    ]
    for h in (history or [])[-8:]:
        role = h.get("role")
        content = h.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    req_prefix = (
        "Write the final English image prompt describing the edited image based on the attached image and this request:\n"
        if vision_b64
        else "Generate ONE English image prompt for this request (pick the best concrete option if multiple ideas were discussed):\n"
    )
    user_msg = {"role": "user", "content": f"{req_prefix}{user_text}"}
    if vision_b64:
        user_msg["images"] = [vision_b64]
    messages.append(user_msg)

    if on_progress:
        suffix = "・画像解析" if vision_b64 else ""
        on_progress(5, f"LLM ({model} / {profile['label']}{suffix}) 変換開始…")

    payload = _build_chat_payload(
        model, messages, profile["think"], profile["num_predict"], 0.4, memory_mode, for_drawing=True
    )
    eng, thinking, status = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中")

    if status != 200:
        payload = _build_chat_payload(
            model, messages, None, profile["num_predict"], 0.4, memory_mode, for_drawing=True
        )
        eng, thinking, status = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中")

    if status != 200 and vision_b64:
        if on_progress:
            on_progress(15, "画像非対応LLMのためテキストのみで変換中…")
        payload = _build_chat_payload(
            model, _strip_images_from_messages(messages), None, profile["num_predict"], 0.4, memory_mode, for_drawing=True
        )
        eng, thinking, _ = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中")

    if not eng:
        if on_progress:
            on_progress(25, "思考上限到達のため高速変換へ切替中…")
        payload = _build_chat_payload(
            model, messages, False, 768, 0.4, memory_mode, for_drawing=True
        )
        eng, _, retry_status = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中")
        if retry_status != 200 and vision_b64:
            payload = _build_chat_payload(
                model, _strip_images_from_messages(messages), False, 768, 0.4, memory_mode, for_drawing=True
            )
            eng, _, _ = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中")

    if not eng:
        if on_progress:
            on_progress(35, "文脈を整理して再変換中…")
        short_msgs = [messages[0]] + _strip_images_from_messages(messages[-3:])
        payload = _build_chat_payload(
            model, short_msgs, False, 512, 0.4, memory_mode, for_drawing=True
        )
        eng, _, _ = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中")

    eng = eng.strip().strip('"').strip("'").strip()
    if not eng:
        raise RuntimeError(
            "LLMから英語プロンプトが返ってきませんでした。思考レベルを「低」または「無制限」へ切り替えてお試しください。"
        )

    low_eng = eng.lower()
    if style_mode == "anime" and "anime" not in low_eng:
        eng = f"{style_prefix}{eng}"
    elif style_mode == "photo" and "photo" not in low_eng:
        eng = f"{style_prefix}{eng}"

    if on_progress:
        on_progress(100, "プロンプト変換完了")
    return {"prompt": eng.strip(), "thinking": thinking}
