import json
import re
import requests

THINK_PROFILES = {
    "low": {"think": False, "num_predict": 512, "label": "低（高速）"},
    "medium": {"think": True, "num_predict": 1536, "label": "標準"},
    "high": {"think": True, "num_predict": 4096, "label": "高（じっくり）"},
    "unlimited": {"think": True, "num_predict": -1, "label": "無制限"},
}


def check_ollama(base_url: str) -> dict:
    try:
        res = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=3)
        res.raise_for_status()
        models = [m["name"] for m in res.json().get("models", [])]
        return {"ok": True, "models": models}
    except Exception as e:
        return {"ok": False, "models": [], "error": str(e)}


def pick_default_model(models: list[str], preferred: str = "") -> str:
    if preferred and preferred in models:
        return preferred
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
    m = re.search(r"(\d{3,4})\s*[x×X]\s*(\d{3,4})", text)
    if m:
        return int(m.group(1)), int(m.group(2))
    if "16:9" in text or "横長" in text or "PC壁紙" in text:
        return 1344, 768
    if "9:16" in text or "縦長" in text or "スマホ壁紙" in text:
        return 768, 1344
    if "4:3" in text:
        return 1152, 896
    if "3:4" in text:
        return 896, 1152
    if "1:1" in text or "正方形" in text:
        return 1024, 1024
    return default_w, default_h


def _extract_embedded_think(text: str) -> tuple[str, str]:
    """本文内に <think>...</think> が混ざっている場合に分離する"""
    found = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip(), "\n".join(x.strip() for x in found if x.strip())


def _build_prompt_system(style_mode: str, model_family: str) -> str:
    style_desc = {
        "auto": "Choose the most fitting visual style for the request.",
        "photo": "Use a photorealistic photography style with natural lighting and realistic textures.",
        "anime": "Use a detailed Japanese anime illustration style with expressive lighting and rich background.",
    }.get(style_mode, "")

    if model_family in ("KREA2", "FLUX", "QWEN"):
        return (
            "You are an expert prompt writer for modern text-to-image models (FLUX / Krea 2). "
            "Read the conversation history and the user's latest Japanese request, then write ONE vivid, "
            "faithful English image prompt (2 to 4 sentences). "
            "You MUST preserve EVERY detail discussed or requested: subject, appearance, outfit, pose, "
            "gaze direction, facial expression, weather, time of day, background scenery, lighting, and atmosphere. "
            f"{style_desc} "
            "Output ONLY the final English prompt with no headings, no bullet points, no quotes, and no explanations."
        )

    return (
        "You are an expert prompt engineer for Stable Diffusion / SDXL / Illustrious. "
        "Read the conversation history and the user's latest Japanese request, then output ONE rich, "
        "comma-separated English prompt. "
        "You MUST preserve EVERY requested element (subject, appearance, outfit, pose, gaze direction, "
        "expression, weather, time of day, background scenery, lighting, composition). "
        f"{style_desc} "
        "Output ONLY the English comma-separated prompt with no explanations or greetings."
    )


def _stream_ollama_chat(base_url: str, payload: dict, on_progress=None, phase_label: str = "応答作成中") -> tuple[str, str, int]:
    """Ollama /api/chat をストリーミング実行し、(本文, 思考テキスト, HTTPステータス) を返す"""
    content_chunks = []
    think_chunks = []

    with requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json=payload,
        stream=True,
        timeout=(10, None),
    ) as res:
        if res.status_code == 400:
            return "", "", 400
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
        # 作画直前はVRAMを即解放してComfyUIへバトンタッチする
        payload["keep_alive"] = 0
    else:
        # 通常チャット中は毎回ロードし直さないよう5分キープ
        payload["keep_alive"] = "5m"

    return payload


def chat_with_llm(
    base_url: str,
    model: str,
    user_text: str,
    history: list[dict] | None = None,
    memory_mode: str = "handoff",
    think_level: str = "medium",
    on_progress=None,
) -> dict:
    """イラスト相談・通常会話用のチャット応答を返す"""
    profile = THINK_PROFILES.get(think_level, THINK_PROFILES["medium"])

    system_msg = (
        "あなたはローカル画像生成アプリ「Local Canvas Studio (LCS)」の専属アシスタントです。"
        "ユーザーと日本語で自然に会話しながら、イラストの構図・キャラクターの特徴・服装・配色・背景・ライティング・雰囲気などを一緒に楽しく考えたり提案したりします。"
        "通常の雑談や質問にも親しみやすく丁寧に答えてください。"
        "構図案を提案したときは、ユーザーが『🎨 画像を作成』をONにして『これで描いて』と言えばそのまま作画できる形でわかりやすくまとめてください。"
    )

    messages = [{"role": "system", "content": system_msg}]
    for h in (history or [])[-12:]:
        role = h.get("role")
        content = h.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_text})

    if on_progress:
        on_progress(5, f"LLM ({model} / {profile['label']}) で応答中…")

    payload = _build_chat_payload(
        model, messages, profile["think"], profile["num_predict"], 0.7, memory_mode, for_drawing=False
    )
    text, thinking, status = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="返答を作成中")

    # think非対応モデル(400)や、思考だけでトークン消費して本文が空になった場合は思考OFFで再試行
    if status == 400:
        payload = _build_chat_payload(
            model, messages, None, profile["num_predict"], 0.7, memory_mode, for_drawing=False
        )
        text, thinking, _ = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="返答を作成中")
    elif not text:
        if on_progress:
            on_progress(15, "トークン上限到達のため高速モードで再応答中…")
        payload = _build_chat_payload(
            model, messages, False, 1024, 0.7, memory_mode, for_drawing=False
        )
        text, _, _ = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="返答を作成中")

    if not text:
        raise RuntimeError("LLMから返答を取得できませんでした。思考レベルを下げるか、エンジン再起動をお試しください。")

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
    on_progress=None,
) -> dict:
    """会話履歴＋最新指示をもとに画像生成用の英語プロンプトを作成する"""
    profile = THINK_PROFILES.get(think_level, THINK_PROFILES["medium"])
    style_prefix = {
        "auto": "",
        "photo": "photorealistic photo, ",
        "anime": "anime illustration, ",
    }.get(style_mode, "")

    messages = [{"role": "system", "content": _build_prompt_system(style_mode, model_family)}]
    for h in (history or [])[-8:]:
        role = h.get("role")
        content = h.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append(
        {
            "role": "user",
            "content": (
                f"Generate the English image prompt for this request (taking our prior discussion into account if relevant):\n"
                f"{user_text}"
            ),
        }
    )

    if on_progress:
        on_progress(5, f"LLM ({model} / {profile['label']}) 変換開始…")

    payload = _build_chat_payload(
        model, messages, profile["think"], profile["num_predict"], 0.4, memory_mode, for_drawing=True
    )
    eng, thinking, status = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中")

    if status == 400:
        payload = _build_chat_payload(
            model, messages, None, profile["num_predict"], 0.4, memory_mode, for_drawing=True
        )
        eng, thinking, _ = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中")
    elif not eng:
        # 思考だけでトークン上限を使い切った場合、思考OFFで確実に英語プロンプトを取り直す
        if on_progress:
            on_progress(20, "思考上限到達のため高速変換へ切替中…")
        payload = _build_chat_payload(
            model, messages, False, 512, 0.4, memory_mode, for_drawing=True
        )
        eng, _, _ = _stream_ollama_chat(base_url, payload, on_progress=on_progress, phase_label="プロンプト作成中")

    eng = eng.strip().strip('"').strip("'").strip()
    if not eng:
        raise RuntimeError(
            "LLMから英語プロンプトが返ってきませんでした。思考レベルを「低」または「高 / 無制限」に変えてお試しください。"
        )

    low_eng = eng.lower()
    if style_mode == "anime" and "anime" not in low_eng:
        eng = f"{style_prefix}{eng}"
    elif style_mode == "photo" and "photo" not in low_eng:
        eng = f"{style_prefix}{eng}"

    if on_progress:
        on_progress(100, "プロンプト変換完了")
    return {"prompt": eng.strip(), "thinking": thinking}
