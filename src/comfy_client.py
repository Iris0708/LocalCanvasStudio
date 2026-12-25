import base64
import json
import os
import random
import time
import uuid
import requests
import websocket


def check_comfy(base_url: str) -> dict:
    try:
        stats = requests.get(f"{base_url.rstrip('/')}/system_stats", timeout=3).json()
        devices = stats.get("devices", [])
        gpu_name = devices[0].get("name", "CPU") if devices else "Unknown"
        vram_gb = round(devices[0].get("vram_total", 0) / (1024 ** 3), 1) if devices else 0.0
        models = list_checkpoints(base_url)
        loras = list_loras(base_url)
        return {"ok": True, "gpu": gpu_name, "vram_gb": vram_gb, "models": models, "loras": loras}
    except Exception as e:
        return {"ok": False, "gpu": "", "vram_gb": 0.0, "models": [], "loras": [], "error": str(e)}


def detect_family(filename: str) -> str:
    low = filename.lower()
    if "flux" in low:
        return "FLUX"
    if "sdxl" in low or "xl" in low or "pony" in low or "illustrious" in low or "wai" in low:
        return "SDXL"
    if "sd15" in low or "1.5" in low or "v1-5" in low:
        return "SD1.5"
    return "AUTO"


def list_checkpoints(base_url: str) -> list[dict]:
    res = requests.get(f"{base_url.rstrip('/')}/models/checkpoints", timeout=5)
    res.raise_for_status()
    names = res.json()
    return [{"name": n, "family": detect_family(n)} for n in names]


def list_loras(base_url: str) -> list[str]:
    try:
        res = requests.get(f"{base_url.rstrip('/')}/models/loras", timeout=5)
        res.raise_for_status()
        data = res.json()
        return data if isinstance(data, list) else []
    except Exception:
        return []


def round_dim(value: int, step: int = 8) -> int:
    value = max(256, min(2048, int(value)))
    return max(256, (value // step) * step)


def free_memory(base_url: str) -> None:
    try:
        requests.post(
            f"{base_url.rstrip('/')}/free",
            json={"unload_models": True, "free_memory": True},
            timeout=5,
        )
    except Exception:
        pass


def build_txt2img_workflow(
    checkpoint: str,
    prompt: str,
    width: int,
    height: int,
    family: str,
    lora: str = "",
    lora_strength: float = 0.8,
) -> dict:
    step = 16 if family == "FLUX" else 8
    w = round_dim(width, step)
    h = round_dim(height, step)
    seed = random.randint(1, 2**32 - 1)
    steps = 20 if family == "FLUX" else 24
    cfg = 1.0 if family == "FLUX" else 7.0

    model_ref = ["4", 0]
    clip_ref = ["4", 1]

    wf = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "LCS", "images": ["8", 0]}},
    }

    if lora:
        strength = max(0.0, min(2.0, float(lora_strength)))
        wf["10"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "lora_name": lora,
                "strength_model": strength,
                "strength_clip": strength,
                "model": ["4", 0],
                "clip": ["4", 1],
            },
        }
        model_ref = ["10", 0]
        clip_ref = ["10", 1]

    wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip_ref}}
    wf["7"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "low quality, blurry, watermark, text", "clip": clip_ref}}
    wf["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
            "model": model_ref,
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0],
        },
    }
    return wf


def _format_error(node_type: str, err_msg: str) -> str:
    msg = f"ComfyUI実行エラー ({node_type}): {err_msg}".strip()
    if "Could not detect model type" in err_msg:
        msg += "（※LoRAファイルを本体モデルフォルダに入れている可能性があります。本体は2〜6.5GBのCheckpointを「モデルフォルダ」へ、LoRAは「LoRAフォルダ」へ入れてください）"
    return msg


def _extract_error_message(entry: dict) -> str:
    status = entry.get("status", {})
    for msg in status.get("messages", []):
        if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
            detail = msg[1] or {}
            return _format_error(detail.get("node_type", ""), detail.get("exception_message", ""))
    return "ComfyUI側で実行エラーが発生しました。"


def _to_ws_url(base_url: str, client_id: str) -> str:
    url = base_url.rstrip("/")
    if url.startswith("https://"):
        url = "wss://" + url[len("https://"):]
    elif url.startswith("http://"):
        url = "ws://" + url[len("http://"):]
    return f"{url}/ws?clientId={client_id}"


def generate_image(
    base_url: str,
    checkpoint: str,
    prompt: str,
    width: int,
    height: int,
    outputs_dir: str,
    lora: str = "",
    lora_strength: float = 0.8,
    on_progress=None,
) -> dict:
    family = detect_family(checkpoint)
    step = 16 if family == "FLUX" else 8
    wf = build_txt2img_workflow(checkpoint, prompt, width, height, family, lora=lora, lora_strength=lora_strength)
    client_id = str(uuid.uuid4())

    if on_progress:
        on_progress(5, "ComfyUIへ接続中…")

    ws = websocket.create_connection(_to_ws_url(base_url, client_id), timeout=None)
    try:
        res = requests.post(
            f"{base_url.rstrip('/')}/prompt",
            json={"prompt": wf, "client_id": client_id},
            timeout=15,
        )
        if res.status_code >= 400:
            return {"ok": False, "error": f"ComfyUI送信エラー ({res.status_code}): {res.text}"}

        data = res.json()
        if data.get("node_errors"):
            return {"ok": False, "error": f"ワークフローエラー: {data['node_errors']}"}

        prompt_id = data["prompt_id"]
        node_labels = {
            "4": "本体モデル読み込み中…",
            "10": "LoRA適用中…",
            "5": "キャンバス準備中…",
            "6": "プロンプト解析中…",
            "7": "ネガティブ解析中…",
            "3": "画像生成中…",
            "8": "画像を現像(VAE)中…",
            "9": "画像を保存中…",
        }

        while True:
            raw = ws.recv()
            if not isinstance(raw, str):
                continue
            msg = json.loads(raw)
            mtype = msg.get("type")
            mdata = msg.get("data", {})

            if mtype == "executing":
                if mdata.get("prompt_id") == prompt_id:
                    node = mdata.get("node")
                    if node is None:
                        break
                    if on_progress:
                        pct = 10 if str(node) == "4" else 14 if str(node) == "10" else 92 if str(node) == "8" else 18
                        on_progress(pct, node_labels.get(str(node), f"ノード {node} 実行中…"))

            elif mtype == "progress":
                if mdata.get("prompt_id") == prompt_id or not mdata.get("prompt_id"):
                    val = int(mdata.get("value", 0))
                    mx = max(1, int(mdata.get("max", 1)))
                    pct = int(val * 100 / mx)
                    if on_progress:
                        on_progress(pct, f"ステップ {val} / {mx} ({pct}%)")

            elif mtype == "execution_error":
                if mdata.get("prompt_id") == prompt_id:
                    return {
                        "ok": False,
                        "error": _format_error(mdata.get("node_type", ""), mdata.get("exception_message", "")),
                    }
    finally:
        try:
            ws.close()
        except Exception:
            pass

    hist = requests.get(f"{base_url.rstrip('/')}/history/{prompt_id}", timeout=10).json()
    entry = hist.get(prompt_id, {})
    if entry.get("status", {}).get("status_str") == "error":
        return {"ok": False, "error": _extract_error_message(entry)}

    outputs = entry.get("outputs", {})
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
            if on_progress:
                on_progress(100, "完了")
            return {
                "ok": True,
                "image_data_url": f"data:image/png;base64,{b64}",
                "saved_path": save_path,
                "width": round_dim(width, step),
                "height": round_dim(height, step),
            }

    return {"ok": False, "error": "ComfyUIから画像が返ってきませんでした。"}
