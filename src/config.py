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
TMP_VIDEOS_DIR = os.path.join(DATA_DIR, "tmp_videos")
WORKFLOWS_DIR = os.path.join(DATA_DIR, "workflows")
OLLAMA_MODELS_DIR = os.path.join(DATA_DIR, "ollama_models")
CONFIG_PATH = os.path.join(DATA_DIR, "config.json")

# 動画解像度・タイムアウトの安全ガード定数
VIDEO_DIM_STEP = 32
VIDEO_DIM_MIN = 384
VIDEO_DIM_MAX = 1920
VIDEO_TIMEOUT_MIN = 300    # 最小5分
VIDEO_TIMEOUT_MAX = 7200   # 最大120分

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
    # ===== 動画生成（MiniMax H3）設定 =====
    "video_model": "",           # 空なら MINIMAX_H3 モデルを自動選択
    "video_res_preset": "864x480",  # プリセット名 または "custom"
    "video_width": 864,          # 32の倍数（16:9 軽量デフォルト）
    "video_height": 480,         # 32の倍数
    "video_frames": 124,         # 17k + 5（約5秒 @ 24fps）
    "video_fps": 24,
    "video_steps": 20,
    "video_timeout_sec": 1800,   # 動画完了待機（デフォルト30分・設定から変更可）
    "video_audio_enabled": True,
    "video_upscale_scale": 2,    # 後処理アップスケール倍率 (1 / 2)
    "video_interp_fps": 0,       # 後処理フレーム補間 (0=OFF / 48 / 60)
    "video_post_style": "anime", # anime / real
}


def normalize_video_resolution(width: int, height: int) -> tuple[int, int]:
    """任意の解像度を MiniMax H3 向けの32の倍数・上下限内へ丸める"""
    def _clamp_round(val: int) -> int:
        try:
            n = int(val)
        except Exception:
            n = 480
        n = max(VIDEO_DIM_MIN, min(VIDEO_DIM_MAX, n))
        return max(VIDEO_DIM_MIN, round(n / VIDEO_DIM_STEP) * VIDEO_DIM_STEP)

    return _clamp_round(width), _clamp_round(height)


def clamp_video_timeout(seconds: int) -> int:
    """動画待機タイムアウト（秒）を安全範囲内に収める"""
    try:
        s = int(seconds)
    except Exception:
        s = int(DEFAULT_CONFIG["video_timeout_sec"])
    return max(VIDEO_TIMEOUT_MIN, min(VIDEO_TIMEOUT_MAX, s))


def ensure_dirs() -> None:
    for d in (
        DATA_DIR,
        MODELS_DIR,
        DIFFUSION_MODELS_DIR,
        LORAS_DIR,
        TEXT_ENCODERS_DIR,
        VAE_DIR,
        OUTPUTS_DIR,
        TMP_VIDEOS_DIR,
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
        w, h = normalize_video_resolution(merged.get("video_width", 864), merged.get("video_height", 480))
        merged["video_width"] = w
        merged["video_height"] = h
        merged["video_timeout_sec"] = clamp_video_timeout(merged.get("video_timeout_sec", 1800))
        return merged
    except Exception:
        return dict(DEFAULT_CONFIG)


def save_config(cfg: dict) -> None:
    ensure_dirs()
    to_save = dict(cfg)
    if "video_width" in to_save or "video_height" in to_save:
        w, h = normalize_video_resolution(to_save.get("video_width", 864), to_save.get("video_height", 480))
        to_save["video_width"] = w
        to_save["video_height"] = h
    if "video_timeout_sec" in to_save:
        to_save["video_timeout_sec"] = clamp_video_timeout(to_save["video_timeout_sec"])
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(to_save, f, ensure_ascii=False, indent=2)
