import base64
import os
import random
import time
import requests


def check_comfy(base_url: str) -> dict:
    try:
        stats = requests.get(f"{base_url.rstrip('/')}/system_stats", timeout=3).json()
        devices = stats.get("devices", [])
        gpu_name = devices[0].get("name", "CPU") if devices else "Unknown"
        vram_gb = round(devices[0].get("vram_total", 0) / (1024 ** 3), 1) if devices else 0.0
        models = list_checkpoints(base_url)
        return {"ok": True, "gpu": gpu_name, "vram_gb": vram_gb, "models": models}
    except Exception as e:
        return {"ok": False, "gpu": "", "vram_gb": 0.0, "models": [], "error": str(e)}


def detect_family(filename: str) -> str:
    low = filename.lower()
    if "flux" in low:
        return "FLUX"
    if "sdxl" in low or "xl" in low or "pony" in low or "illustrious" in low:
        return "SDXL"
    if "sd15" in low or "1.5" in low or "v1-5" in low:
        return "SD1.5"
    return "AUTO"


def list_checkpoints(base_url: str) -> list[dict]:
    res = requests.get(f"{base_url.rstrip('/')}/models/checkpoints", timeout=5)
    res.raise_for_status()
    names = res.json()
    return [{"name": n, "family": detect_family(n)} for n in names]


def round_dim(value: int, step: int = 8) -> int:
    value = max(256, min(2048, int(value)))
    return max(256, (value // step) * step)


def free_memory(base_url: str) -> None:
    """ComfyUIのVRAM・キャッシュを解放する"""
    try:
        requests.post(
            f"{base_url.rstrip('/')}/free",
            json={"unload_models": True, "free_memory": True},
            timeout=5,
        )
    except Exception:
        pass


def build_txt2img_workflow(checkpoint: str, prompt: str, width: int, height: int, family: str) -> dict:
    step = 16 if family == "FLUX" else 8
    w = round_dim(width, step)
    h = round_dim(height, step)
    seed = random.randint(1, 2**32 - 1)
    steps = 20 if family == "FLUX" else 24
    cfg = 1.0 if family == "FLUX" else 7.0

    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "low quality, blurry, watermark, text", "clip": ["4", 1]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "LCS", "images": ["8", 0]}},
    }


def generate_image(base_url: str, checkpoint: str, prompt: str, width: int, height: int, outputs_dir: str) -> dict:
    family = detect_family(checkpoint)
    step = 16 if family == "FLUX" else 8
    wf = build_txt2img_workflow(checkpoint, prompt, width, height, family)

    res = requests.post(f"{base_url.rstrip('/')}/prompt", json={"prompt": wf}, timeout=15)
    res.raise_for_status()
    prompt_id = res.json()["prompt_id"]

    for _ in range(180):
        hist_res = requests.get(f"{base_url.rstrip('/')}/history/{prompt_id}", timeout=5)
        hist = hist_res.json()
        if prompt_id in hist:
            outputs = hist[prompt_id].get("outputs", {})
            for node_out in outputs.values():
                if "images" in node_out:
                    info = node_out["images"][0]
                    params = {
                        "filename": info["filename"],
                        "subfolder": info.get("subfolder", ""),
                        "type": info.get("type", "output"),
                    }
                    img_bytes = requests.get(f"{base_url.rstrip('/')}/view", params=params, timeout=30).content
                    os.makedirs(outputs_dir, exist_ok=True)
                    save_path = os.path.join(outputs_dir, f"lcs_{int(time.time())}.png")
                    with open(save_path, "wb") as f:
                        f.write(img_bytes)
                    b64 = base64.b64encode(img_bytes).decode("ascii")
                    return {
                        "ok": True,
                        "image_data_url": f"data:image/png;base64,{b64}",
                        "saved_path": save_path,
                        "width": round_dim(width, step),
                        "height": round_dim(height, step),
                    }
        time.sleep(1.0)

    return {"ok": False, "error": "画像生成がタイムアウトしました。"}
