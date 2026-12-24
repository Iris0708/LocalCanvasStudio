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
    # gemma4 系を最優先で自動選択
    for m in models:
        if "gemma4" in m.lower() or "gemma-4" in m.lower():
            return m
    for m in models:
        if "gemma" in m.lower():
            return m
    return models[0] if models else ""


def parse_size_from_text(text: str, default_w: int, default_h: int) -> tuple[int, int]:
    """テキスト内に 1280x720 や 16:9 などの指定があれば反映する"""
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
) -> str:
    style_hint = {
        "auto": "",
        "photo": "photorealistic, ultra detailed photo, natural lighting, ",
        "anime": "anime style, vibrant illustration, clean lineart, ",
    }.get(style_mode, "")

    system_prompt = (
        "あなたは画像生成AIのプロンプト作成専門家です。"
        "ユーザーの日本語の指示を、ComfyUI向けの簡潔で高品質な英語プロンプトに変換してください。"
        "説明や挨拶は一切出力せず、英語のカンマ区切りプロンプトだけを返してください。"
    )
    payload = {
        "model": model,
        "prompt": f"{system_prompt}\n指示: {user_text}",
        "stream": False,
    }

    if memory_mode == "handoff":
        # バトンタッチ方式：プロンプト生成直後にLLMをVRAMから解放
        payload["keep_alive"] = 0
    elif memory_mode == "llm_cpu":
        # LLMだけ通常RAM（CPU実行）にしてVRAMを作画モデル専用にする
        payload["options"] = {"num_gpu": 0}
        payload["keep_alive"] = "10m"
    else:
        # hybrid（自動オフロード任せ）
        payload["keep_alive"] = "5m"

    res = requests.post(f"{base_url.rstrip('/')}/api/generate", json=payload, timeout=120)
    res.raise_for_status()
    eng = res.json().get("response", "").strip()
    return f"{style_hint}{eng}".strip()
