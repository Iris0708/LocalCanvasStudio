import json
import os
import sys

APP_DIR = os.path.dirname(
    os.path.abspath(
        sys.executable if getattr(sys, "frozen", False) else os.path.join(__file__, "..")
    )
)
DATA_DIR = os.path.join(APP_DIR, "lcs_data")
MODELS_DIR = os.path.join(DATA_DIR, "models")
DIFFUSION_MODELS_DIR = os.path.join(DATA_DIR, "diffusion_models")
LORAS_DIR = os.path.join(DATA_DIR, "loras")
TEXT_ENCODERS_DIR = os.path.join(DATA_DIR, "text_encoders")
VAE_DIR = os.path.join(DATA_DIR, "vae")
OUTPUTS_DIR = os.path.join(DATA_DIR, "outputs")
WORKFLOWS_DIR = os.path.join(DATA_DIR, "workflows")
OLLAMA_MODELS_DIR = os.path.join(DATA_DIR, "ollama_models")
CONFIG_PATH = os.path.join(DATA_DIR, "config.json")

DEFAULT_CONFIG = {
    "ollama_url": "http://127.0.0.1:11435",
    "comfy_url": "http://127.0.0.1:8189",
    "ollama_model": "",          # 空なら自動検出（軽量モデル優先）
    "think_level": "medium",     # low / medium / high / unlimited
    "checkpoint": "",            # 空なら先頭モデルを自動選択
    "lora": "",                  # 空ならLoRAなし
    "lora_strength": 0.8,        # LoRAの強さ (0.0〜1.5)
    "perf_mode": "auto",         # auto / low / normal / high
    "memory_mode": "handoff",    # handoff / llm_cpu / hybrid
    "show_english_prompt": False,
    "default_width": 1024,
    "default_height": 1024,
    "style_mode": "auto",        # auto / photo / anime
}


def ensure_dirs() -> None:
    for d in (
        DATA_DIR,
        MODELS_DIR,
        DIFFUSION_MODELS_DIR,
        LORAS_DIR,
        TEXT_ENCODERS_DIR,
        VAE_DIR,
        OUTPUTS_DIR,
        WORKFLOWS_DIR,
        OLLAMA_MODELS_DIR,
    ):
        os.makedirs(d, exist_ok=True)


def load_config() -> dict:
    ensure_dirs()
    if not os.path.exists(CONFIG_PATH):
        save_config(DEFAULT_CONFIG)
        return dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        merged = dict(DEFAULT_CONFIG)
        merged.update(data)
        return merged
    except Exception:
        return dict(DEFAULT_CONFIG)


def save_config(cfg: dict) -> None:
    ensure_dirs()
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
