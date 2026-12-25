import base64
import json
import os
import random
import time
import uuid
import requests
import websocket

from model_inspector import (
    scan_local_models,
    get_missing_parts,
    resolve_installed_parts,
    check_lora_compatibility,
    diagnose_error,
)


def _fetch_model_list(base_url: str, endpoint: str) -> list[str]:
    try:
        res = requests.get(f"{base_url.rstrip('/')}/models/{endpoint}", timeout=5)
        if res.status_code == 200:
            data = res.json()
            return data if isinstance(data, list) else []
    except Exception:
        pass
    return []


def _fetch_cliploader_types(base_url: str) -> list[str]:
    try:
        res = requests.get(f"{base_url.rstrip('/')}/object_info/CLIPLoader", timeout=5)
        if res.status_code == 200:
            info = res.json().get("CLIPLoader", {})
            req = info.get("input", {}).get("required", {})
            type_spec = req.get("type", [])
            if isinstance(type_spec, list) and type_spec and isinstance(type_spec[0], list):
                return type_spec[0]
    except Exception:
        pass
    return []


def check_comfy(base_url: str) -> dict:
    local = scan_local_models()
    try:
        stats = requests.get(f"{base_url.rstrip('/')}/system_stats", timeout=3).json()
        devices = stats.get("devices", [])
        gpu_name = devices[0].get("name", "CPU") if devices else "Unknown"
        vram_gb = round(devices[0].get("vram_total", 0) / (1024 ** 3), 1) if devices else 0.0

        comfy_ckpts = _fetch_model_list(base_url, "checkpoints")
        comfy_diffs = _fetch_model_list(base_url, "diffusion_models") or _fetch_model_list(base_url, "unet")
        comfy_loras = _fetch_model_list(base_url, "loras")

        models = []
        seen = set()

        # 1. 全部入りCheckpoint
        for name in sorted(set(comfy_ckpts) | set(local["checkpoints"].keys())):
            if name in seen:
                continue
            seen.add(name)
            info = local["checkpoints"].get(name) or {
                "filename": name,
                "kind": "checkpoint",
                "kind_ja": "本体モデル (Checkpoint)",
                "family": detect_family(name),
                "family_ja": detect_family(name),
                "size_mb": 0,
                "description": "ComfyUI側で検出された本体モデルです。",
                "missing_parts": [],
            }
            models.append({
                "name": name,
                "source": "checkpoint",
                "family": info.get("family", detect_family(name)),
                "family_ja": info.get("family_ja", ""),
                "kind_ja": info.get("kind_ja", "本体モデル"),
                "description": info.get("description", ""),
                "size_mb": info.get("size_mb", 0),
                "missing_parts": info.get("missing_parts", []),
                "recognized_by_comfy": name in comfy_ckpts,
            })

        # 2. パーツ分離型 Diffusion Model (FLUX / Krea 2 等)
        for name in sorted(set(comfy_diffs) | set(local["diffusion_models"].keys())):
            if name in seen:
                continue
            seen.add(name)
            info = local["diffusion_models"].get(name) or {
                "filename": name,
                "kind": "diffusion_model",
                "kind_ja": "本体モデル（パーツ分離型）",
                "family": detect_family(name),
                "family_ja": detect_family(name),
                "size_mb": 0,
                "description": "パーツ分離型の本体モデルです。",
                "missing_parts": [],
            }
            models.append({
                "name": name,
                "source": "diffusion_model",
                "family": info.get("family", detect_family(name)),
                "family_ja": info.get("family_ja", ""),
                "kind_ja": info.get("kind_ja", "本体モデル（パーツ分離型）"),
                "description": info.get("description", ""),
                "size_mb": info.get("size_mb", 0),
                "missing_parts": info.get("missing_parts", []),
                "recognized_by_comfy": name in comfy_diffs,
            })

        # 3. LoRA一覧（世代情報付き）
        loras = []
        for lname in sorted(set(comfy_loras) | set(local["loras"].keys())):
            linfo = local["loras"].get(lname) or {"family": "UNKNOWN", "family_ja": "世代不明", "size_mb": 0}
            loras.append({
                "name": lname,
                "family": linfo.get("family", "UNKNOWN"),
                "family_ja": linfo.get("family_ja", "世代不明"),
                "size_mb": linfo.get("size_mb", 0),
            })

        return {
            "ok": True,
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "models": models,
            "loras": loras,
        }
    except Exception as e:
        return {"ok": False, "gpu": "", "vram_gb": 0.0, "models": [], "loras": [], "error": str(e)}


def detect_family(filename: str) -> str:
    low = filename.lower()
    if "krea" in low:
        return "KREA2"
    if "flux" in low:
        return "FLUX"
    if "sdxl" in low or "xl" in low or "pony" in low or "illustrious" in low or "wai" in low:
        return "SDXL"
    if "sd15" in low or "1.5" in low or "v1-5" in low:
        return "SD1.5"
    return "AUTO"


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
    base_url: str,
    model_name: str,
    source: str,
    prompt: str,
    width: int,
    height: int,
    family: str,
    lora: str = "",
    lora_strength: float = 0.8,
) -> tuple[dict | None, str]:
    """モデルの種類・世代に合わせてComfyUIワークフローを自動構築する"""
    step = 16 if family in ("FLUX", "KREA2", "QWEN") else 8
    w = round_dim(width, step)
    h = round_dim(height, step)
    seed = random.randint(1, 2**32 - 1)
    low = model_name.lower()

    # A. パーツ分離型: Krea 2
    if source == "diffusion_model" and family == "KREA2":
        parts = resolve_installed_parts("KREA2")
        clip_file = parts.get("qwen3vl_4b_fp8_scaled.safetensors", "")
        vae_file = parts.get("qwen_image_vae.safetensors", "")
        if not clip_file or not vae_file:
            return None, "Krea 2 用の頭脳パーツまたはVAEパーツが見つかりません。"

        avail_types = _fetch_cliploader_types(base_url)
        if "krea2" in avail_types:
            clip_type = "krea2"
        elif "qwen_image" in avail_types:
            clip_type = "qwen_image"
        elif avail_types:
            return None, f"ComfyUIのCLIPLoaderが krea2 に対応していません（利用可能: {', '.join(avail_types[:8])}）。ComfyUIの更新が必要です。"
        else:
            clip_type = "krea2"

        steps = 8 if "turbo" in low else 28
        model_ref = ["4", 0]
        wf = {
            "4": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
            "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_file, "type": clip_type}},
            "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
            "5": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["11", 0]}},
            "7": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["12", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "LCS", "images": ["8", 0]}},
        }
        if lora:
            wf["10"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "lora_name": lora,
                    "strength_model": max(0.0, min(2.0, float(lora_strength))),
                    "model": ["4", 0],
                },
            }
            model_ref = ["10", 0]
        wf["3"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": model_ref,
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        }
        return wf, ""

    # B. パーツ分離型: FLUX
    if source == "diffusion_model" and family == "FLUX":
        parts = resolve_installed_parts("FLUX")
        t5_file = parts.get("t5xxl_fp8_e4m3fn.safetensors", "")
        clip_l = parts.get("clip_l.safetensors", "")
        vae_file = parts.get("ae.safetensors", "")
        if not t5_file or not clip_l or not vae_file:
            return None, "FLUX 用の頭脳パーツ（T5 / CLIP-L）またはVAE（ae.safetensors）が見つかりません。"

        steps = 4 if "schnell" in low else 20
        model_ref = ["4", 0]
        wf = {
            "4": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
            "11": {
                "class_type": "DualCLIPLoader",
                "inputs": {"clip_name1": t5_file, "clip_name2": clip_l, "type": "flux"},
            },
            "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
            "5": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["11", 0]}},
            "13": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["6", 0], "guidance": 3.5}},
            "7": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["12", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "LCS", "images": ["8", 0]}},
        }
        if lora:
            wf["10"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "lora_name": lora,
                    "strength_model": max(0.0, min(2.0, float(lora_strength))),
                    "model": ["4", 0],
                },
            }
            model_ref = ["10", 0]
        wf["3"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": model_ref,
                "positive": ["13", 0] if "schnell" not in low else ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        }
        return wf, ""

    # C. 未対応のパーツ分離型
    if source == "diffusion_model":
        return None, f"このパーツ分離型モデル（{family}）の自動配線はまだ未対応です。CLIP・VAEが内蔵された通常Checkpoint（SDXL / Illustrious等）または FLUX / Krea 2 をご使用ください。"

    # D. 全部入り Checkpoint (SD1.5 / SDXL / Illustrious / Pony / FLUX全部入り)
    steps = 20 if family == "FLUX" else 24
    cfg = 1.0 if family == "FLUX" else 7.0
    model_ref = ["4", 0]
    clip_ref = ["4", 1]

    wf = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": model_name}},
        "5": {
            "class_type": "EmptySD3LatentImage" if family == "FLUX" else "EmptyLatentImage",
            "inputs": {"width": w, "height": h, "batch_size": 1},
        },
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
            "scheduler": "simple" if family == "FLUX" else "normal",
            "denoise": 1.0,
            "model": model_ref,
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0],
        },
    }
    return wf, ""


def _extract_raw_error(entry: dict) -> str:
    status = entry.get("status", {})
    for msg in status.get("messages", []):
        if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
            detail = msg[1] or {}
            return f"{detail.get('node_type', '')}: {detail.get('exception_message', '')}".strip()
    return "ComfyUI execution error"


def _to_ws_url(base_url: str, client_id: str) -> str:
    url = base_url.rstrip("/")
    if url.startswith("https://"):
        url = "wss://" + url[len("https://"):]
    elif url.startswith("http://"):
        url = "ws://" + url[len("http://"):]
    return f"{url}/ws?clientId={client_id}"


def generate_image(
    base_url: str,
    model_name: str,
    prompt: str,
    width: int,
    height: int,
    outputs_dir: str,
    lora: str = "",
    lora_strength: float = 0.8,
    vram_gb: float = 0.0,
    on_progress=None,
) -> dict:
    local = scan_local_models()
    model_info = local["checkpoints"].get(model_name) or local["diffusion_models"].get(model_name)
    lora_info = local["loras"].get(lora) if lora else None

    source = "diffusion_model" if model_name in local["diffusion_models"] else "checkpoint"
    family = model_info.get("family", detect_family(model_name)) if model_info else detect_family(model_name)

    # 事前チェック1：不足パーツ確認
    missing = get_missing_parts(model_info) if model_info else []
    if missing:
        diag = diagnose_error("missing required parts", model_info, lora_info, vram_gb)
        return {"ok": False, "error": diag["cause"], "diagnosis": diag}

    # 事前チェック2：LoRA世代の互換性確認
    compat_warn = check_lora_compatibility(model_info, lora_info)
    if compat_warn:
        diag = {
            "what": diagnose_error("", model_info, lora_info, vram_gb)["what"],
            "cause": compat_warn,
            "missing": f"{model_info.get('family_ja', family)} に対応した LoRA（またはLoRAなしでの実行）",
            "action": "入力欄の上にある LoRA を「LoRA: なし」に切り替えてもう一度送信してください。",
            "raw": "LoRA base model mismatch",
            "missing_parts": [],
        }
        return {"ok": False, "error": compat_warn, "diagnosis": diag}

    wf, wf_err = build_txt2img_workflow(
        base_url, model_name, source, prompt, width, height, family, lora=lora, lora_strength=lora_strength
    )
    if not wf:
        diag = diagnose_error(wf_err, model_info, lora_info, vram_gb)
        return {"ok": False, "error": wf_err, "diagnosis": diag}

    step = 16 if family in ("FLUX", "KREA2", "QWEN") else 8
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
            raw_err = f"HTTP {res.status_code}: {res.text}"
            diag = diagnose_error(raw_err, model_info, lora_info, vram_gb)
            return {"ok": False, "error": diag["cause"], "diagnosis": diag}

        data = res.json()
        if data.get("node_errors"):
            raw_err = json.dumps(data["node_errors"], ensure_ascii=False)
            diag = diagnose_error(raw_err, model_info, lora_info, vram_gb)
            return {"ok": False, "error": diag["cause"], "diagnosis": diag}

        prompt_id = data["prompt_id"]
        node_labels = {
            "4": "本体モデル読み込み中…",
            "11": "頭脳パーツ(CLIP/Text Encoder)読み込み中…",
            "12": "現像パーツ(VAE)読み込み中…",
            "10": "LoRA適用中…",
            "5": "キャンバス準備中…",
            "6": "プロンプト解析中…",
            "7": "ネガティブ解析中…",
            "13": "ガイダンス設定中…",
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
                        pct = 10 if str(node) in ("4", "11", "12") else 16 if str(node) != "8" else 92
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
                    raw_err = f"{mdata.get('node_type', '')}: {mdata.get('exception_message', '')}"
                    diag = diagnose_error(raw_err, model_info, lora_info, vram_gb)
                    return {"ok": False, "error": diag["cause"], "diagnosis": diag}
    finally:
        try:
            ws.close()
        except Exception:
            pass

    hist = requests.get(f"{base_url.rstrip('/')}/history/{prompt_id}", timeout=10).json()
    entry = hist.get(prompt_id, {})
    if entry.get("status", {}).get("status_str") == "error":
        raw_err = _extract_raw_error(entry)
        diag = diagnose_error(raw_err, model_info, lora_info, vram_gb)
        return {"ok": False, "error": diag["cause"], "diagnosis": diag}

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

    diag = diagnose_error("ComfyUI returned no images", model_info, lora_info, vram_gb)
    return {"ok": False, "error": diag["cause"], "diagnosis": diag}
