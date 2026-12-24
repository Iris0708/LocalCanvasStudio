import json
import re
import requests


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


def make_prompt(
    base_url: str,
    model: str,
    user_text: str,
    style_mode: str = "auto",
    memory_mode: str = "handoff",
    on_progress=None,
) -> str:
    style_hint = {
        "auto": "",
        "photo": "photorealistic, ultra detailed photo, natural lighting, ",
        "anime": "anime style, vibrant illustration, clean lineart, ",
    }.get(style_mode, "")

    system_prompt = (
        "You are an expert prompt engineer for image generation. "
        "Convert the user's Japanese request into a concise English comma-separated prompt. "
        "Output ONLY the English tags/prompt with no explanations or greetings."
    )
    options = {
        "num_predict": 160,
        "temperature": 0.4,
    }
    payload = {
        "model": model,
        "prompt": f"{system_prompt}\nRequest: {user_text}",
        "stream": True,
        "options": options,
    }

    if memory_mode == "handoff":
        payload["keep_alive"] = 0
    elif memory_mode == "llm_cpu":
        options["num_gpu"] = 0
        payload["keep_alive"] = "10m"
    else:
        payload["keep_alive"] = "5m"

    if on_progress:
        on_progress(5, f"LLM ({model}) 読み込み・変換開始…")

    chunks = []
    # 接続確認は10秒、読み取り（推論待ち）はタイムアウトなし
    with requests.post(
        f"{base_url.rstrip('/')}/api/generate",
        json=payload,
        stream=True,
        timeout=(10, None),
    ) as res:
        res.raise_for_status()
        for line in res.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            piece = data.get("response", "")
            if piece:
                chunks.append(piece)
                if on_progress:
                    cur = "".join(chunks)
                    pct = min(95, 10 + int(len(cur) * 0.6))
                    on_progress(pct, f"プロンプト作成中… ({len(cur)}文字)")
            if data.get("done"):
                break

    eng = "".join(chunks).strip()
    if on_progress:
        on_progress(100, "プロンプト変換完了")
    return f"{style_hint}{eng}".strip()
