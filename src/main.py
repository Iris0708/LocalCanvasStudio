import os
import sys
import webview

from config import load_config, save_config, ensure_dirs, MODELS_DIR, OUTPUTS_DIR
from ollama_client import check_ollama, pick_default_model, parse_size_from_text, make_prompt
from comfy_client import check_comfy, generate_image, free_memory
from engine_manager import (
    ENGINES_DIR,
    COMFY_DIR,
    is_ollama_installed,
    is_comfy_installed,
    start_ollama,
    start_comfy,
    stop_all,
    download_and_install_ollama,
    download_and_install_comfy,
    pull_llm_model,
    get_setup_state,
)


def resource_path(relative_path: str) -> str:
    base_path = getattr(
        sys, "_MEIPASS", os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    )
    return os.path.join(base_path, relative_path)


class LCSApi:
    """JavaScriptから呼び出すPythonブリッジAPI"""

    def get_config(self) -> dict:
        return load_config()

    def update_config(self, new_cfg: dict) -> dict:
        cfg = load_config()
        cfg.update(new_cfg or {})
        save_config(cfg)
        return {"ok": True, "config": cfg}

    def get_status(self) -> dict:
        cfg = load_config()
        ollama = check_ollama(cfg["ollama_url"])
        comfy = check_comfy(cfg["comfy_url"])
        selected_llm = pick_default_model(ollama.get("models", []), cfg.get("ollama_model", ""))
        return {
            "ollama": ollama,
            "comfy": comfy,
            "ollama_installed": is_ollama_installed(),
            "comfy_installed": is_comfy_installed(),
            "selected_llm": selected_llm,
            "models_dir": MODELS_DIR,
            "outputs_dir": OUTPUTS_DIR,
            "engines_dir": ENGINES_DIR,
            "comfy_dir": COMFY_DIR,
            "setup": get_setup_state(),
        }

    def start_ollama_install(self) -> dict:
        cfg = load_config()
        download_and_install_ollama(cfg["ollama_url"])
        return {"ok": True}

    def start_comfy_install(self) -> dict:
        cfg = load_config()
        download_and_install_comfy(cfg["comfy_url"])
        return {"ok": True}

    def start_llm_pull(self, model_name: str) -> dict:
        cfg = load_config()
        if not model_name.strip():
            return {"ok": False, "error": "モデル名を入力してください。"}
        pull_llm_model(cfg["ollama_url"], model_name.strip())
        return {"ok": True}

    def restart_engines(self) -> dict:
        cfg = load_config()
        start_ollama(cfg["ollama_url"])
        start_comfy(cfg["comfy_url"])
        return {"ok": True}

    def open_folder(self, kind: str = "models") -> dict:
        ensure_dirs()
        target = {
            "models": MODELS_DIR,
            "outputs": OUTPUTS_DIR,
            "engines": ENGINES_DIR,
        }.get(kind, MODELS_DIR)
        os.makedirs(target, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(target)
        return {"ok": True, "path": target}

    def generate(
        self,
        user_text: str,
        width: int = 0,
        height: int = 0,
        checkpoint: str = "",
        style_mode: str = "",
    ) -> dict:
        cfg = load_config()
        ollama_info = check_ollama(cfg["ollama_url"])
        if not ollama_info["ok"]:
            return {
                "ok": False,
                "error": "Ollama（ポート 11435）に接続できません。上のランプからセットアップを実行してください。",
            }

        comfy_info = check_comfy(cfg["comfy_url"])
        if not comfy_info["ok"]:
            return {
                "ok": False,
                "error": "ComfyUI（ポート 8189）に接続できません。エンジンフォルダまたは接続設定を確認してください。",
            }

        llm = pick_default_model(ollama_info["models"], cfg.get("ollama_model", ""))
        if not llm:
            return {"ok": False, "error": "対話用LLMがありません。セットアップ画面からダウンロードしてください。"}

        ckpt = (
            checkpoint
            or cfg.get("checkpoint")
            or (comfy_info["models"][0]["name"] if comfy_info["models"] else "")
        )
        if not ckpt:
            return {
                "ok": False,
                "error": "画像生成モデル(.safetensors)がありません。「モデルフォルダ」に配置してください。",
            }

        w = int(width) if width else int(cfg.get("default_width", 1024))
        h = int(height) if height else int(cfg.get("default_height", 1024))
        w, h = parse_size_from_text(user_text, w, h)

        style = style_mode or cfg.get("style_mode", "auto")
        memory_mode = cfg.get("memory_mode", "handoff")

        eng_prompt = make_prompt(cfg["ollama_url"], llm, user_text, style, memory_mode)
        result = generate_image(cfg["comfy_url"], ckpt, eng_prompt, w, h, OUTPUTS_DIR)

        if memory_mode == "handoff":
            free_memory(cfg["comfy_url"])

        result["english_prompt"] = eng_prompt
        result["checkpoint"] = ckpt
        result["memory_mode"] = memory_mode
        return result


def main() -> None:
    ensure_dirs()
    cfg = load_config()
    # LCS専用エンジンが導入済みなら裏で自動起動
    start_ollama(cfg["ollama_url"])
    start_comfy(cfg["comfy_url"])

    api = LCSApi()
    html_path = resource_path(os.path.join("ui", "index.html"))
    file_url = f"file:///{html_path.replace(os.sep, '/')}"

    window = webview.create_window(
        title="Local Canvas Studio (LCS)",
        url=file_url,
        js_api=api,
        width=1280,
        height=820,
        min_size=(960, 640),
        background_color="#0f1115",
    )
    window.events.closed += stop_all
    webview.start()


if __name__ == "__main__":
    main()
