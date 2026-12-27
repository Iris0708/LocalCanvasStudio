import base64
import io
import json
import os
import random
import time
import uuid
import requests
import websocket
from PIL import Image, ImageDraw, ImageFilter

from model_inspector import (
    scan_local_models,
    get_missing_parts,
    resolve_installed_parts,
    check_lora_compatibility,
    diagnose_error,
    is_edit_family,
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


def _fetch_node_info(base_url: str, node_name: str) -> dict | None:
    try:
        res = requests.get(f"{base_url.rstrip('/')}/object_info/{node_name}", timeout=5)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, dict) and node_name in data:
                return data[node_name]
    except Exception:
        pass
    return None


def _fetch_cliploader_types(base_url: str) -> list[str]:
    info = _fetch_node_info(base_url, "CLIPLoader")
    if not info:
        return []
    req = info.get("input", {}).get("required", {})
    type_spec = req.get("type", [])
    if isinstance(type_spec, list) and type_spec and isinstance(type_spec[0], list):
        return type_spec[0]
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

        for name in sorted(set(comfy_ckpts) | set(local["checkpoints"].keys())):
            if name in seen:
                continue
            seen.add(name)
            fam_fallback = detect_family(name)
            info = local["checkpoints"].get(name) or {
                "filename": name,
                "kind": "checkpoint",
                "kind_ja": "本体モデル (Checkpoint)",
                "family": fam_fallback,
                "family_ja": fam_fallback,
                "is_edit_model": is_edit_family(fam_fallback),
                "size_mb": 0,
                "description": "ComfyUI側で検出された本体モデルです。",
                "missing_parts": [],
            }
            src_kind = "checkpoint_no_clip" if info.get("kind") == "checkpoint_no_clip" else "checkpoint"
            fam = info.get("family", fam_fallback)
            models.append({
                "name": name,
                "source": src_kind,
                "family": fam,
                "family_ja": info.get("family_ja", ""),
                "kind_ja": info.get("kind_ja", "本体モデル"),
                "is_edit_model": bool(info.get("is_edit_model", is_edit_family(fam))),
                "description": info.get("description", ""),
                "size_mb": info.get("size_mb", 0),
                "missing_parts": info.get("missing_parts", []),
                "recognized_by_comfy": name in comfy_ckpts,
            })

        for name in sorted(set(comfy_diffs) | set(local["diffusion_models"].keys())):
            if name in seen:
                continue
            seen.add(name)
            fam_fallback = detect_family(name)
            info = local["diffusion_models"].get(name) or {
                "filename": name,
                "kind": "diffusion_model",
                "kind_ja": "本体モデル（パーツ分離型）",
                "family": fam_fallback,
                "family_ja": fam_fallback,
                "is_edit_model": is_edit_family(fam_fallback),
                "size_mb": 0,
                "description": "パーツ分離型の本体モデルです。",
                "missing_parts": [],
            }
            fam = info.get("family", fam_fallback)
            models.append({
                "name": name,
                "source": "diffusion_model",
                "family": fam,
                "family_ja": info.get("family_ja", ""),
                "kind_ja": info.get("kind_ja", "本体モデル（パーツ分離型）"),
                "is_edit_model": bool(info.get("is_edit_model", is_edit_family(fam))),
                "description": info.get("description", ""),
                "size_mb": info.get("size_mb", 0),
                "missing_parts": info.get("missing_parts", []),
                "recognized_by_comfy": name in comfy_diffs,
            })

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
    if "kontext" in low:
        return "KONTEXT"
    if "qwen" in low and "edit" in low:
        return "QWEN_EDIT"
    if "anima" in low or "novaanime" in low or "nova_anime" in low:
        return "ANIMA"
    if "krea" in low:
        return "KREA2"
    if "z_image" in low or "z-image" in low or "zimage" in low:
        return "ZIMAGE"
    if "qwen_image" in low or "qwen-image" in low or "qwenimage" in low:
        return "QWEN"
    if "lumina" in low:
        return "LUMINA2"
    if "sd3" in low:
        return "SD3"
    if "flux" in low:
        return "FLUX"
    if "sdxl" in low or "xl" in low or "pony" in low or "illustrious" in low or "noob" in low or "wai" in low:
        return "SDXL"
    if "sd15" in low or "1.5" in low or "v1-5" in low:
        return "SD1.5"
    return "AUTO"


def round_dim(value: int, step: int = 8, max_val: int = 4096) -> int:
    value = max(256, min(max_val, int(value)))
    rounded = int(round(value / float(step))) * step
    return max(256, min((max_val // step) * step, rounded))


def _safe_diffusion_max_side(family: str, vram_gb: float) -> int:
    """VRAM容量とモデル系統に応じて、1枚の拡散生成がOOMしない安全な長辺上限を返す"""
    if vram_gb and vram_gb <= 10.5:
        return 1536
    if family in ("KREA2", "QWEN", "QWEN_EDIT", "KONTEXT", "FLUX", "SD3"):
        return 1920
    return 2048


def _plan_generation_dims(
    target_w: int,
    target_h: int,
    step: int,
    family: str,
    vram_gb: float,
    hires_fix: bool,
) -> tuple[int, int, int, int, bool]:
    """
    指定解像度から、1段階目(base_w, base_h)・2段階目(gen_w, gen_h)・Hires.fix実施有無を決定する。
    """
    safe_max = _safe_diffusion_max_side(family, vram_gb)
    if max(target_w, target_h) > safe_max:
        scale = safe_max / float(max(target_w, target_h))
        gen_w = round_dim(int(round(target_w * scale)), step, max_val=safe_max)
        gen_h = round_dim(int(round(target_h * scale)), step, max_val=safe_max)
    else:
        gen_w = round_dim(target_w, step, max_val=safe_max)
        gen_h = round_dim(target_h, step, max_val=safe_max)

    if not hires_fix:
        return gen_w, gen_h, gen_w, gen_h, False

    # 高解像度（長辺1344px超 または 総画素数が約137万px超）は2段階仕上げで構図崩れを防止
    trigger_long = 1024 if family == "SD1.5" else 1344
    trigger_area = (768 * 768) if family == "SD1.5" else (1344 * 1024)
    if max(gen_w, gen_h) <= trigger_long and (gen_w * gen_h) <= trigger_area:
        return gen_w, gen_h, gen_w, gen_h, False

    base_long_cap = 896 if family == "SD1.5" else 1280
    base_area_cap = (768 * 768) if family == "SD1.5" else (1024 * 1024)
    s_long = base_long_cap / float(max(gen_w, gen_h))
    s_area = (base_area_cap / float(gen_w * gen_h)) ** 0.5
    s = min(1.0, s_long, s_area)

    base_w = round_dim(int(round(gen_w * s)), step, max_val=safe_max)
    base_h = round_dim(int(round(gen_h * s)), step, max_val=safe_max)

    # 1段階目と2段階目の差が小さすぎる場合は1段階でそのまま生成
    if gen_w < int(base_w * 1.12) and gen_h < int(base_h * 1.12):
        return gen_w, gen_h, gen_w, gen_h, False

    return base_w, base_h, gen_w, gen_h, True


def free_memory(base_url: str) -> None:
    try:
        requests.post(
            f"{base_url.rstrip('/')}/free",
            json={"unload_models": True, "free_memory": True},
            timeout=5,
        )
    except Exception:
        pass


def _decode_data_url(data_url: str) -> bytes:
    raw = data_url.split(",", 1)[-1] if "," in data_url else data_url
    return base64.b64decode(raw)


def build_mask_from_boxes(
    image_data_url: str,
    boxes: list,
    expand_ratio: float = 0.08,
    allow_full_fallback: bool = True,
) -> tuple[str, bool]:
    if not image_data_url or not boxes:
        return "", False

    try:
        orig = Image.open(io.BytesIO(_decode_data_url(image_data_url)))
        w, h = orig.size
    except Exception:
        w, h = 1024, 1024

    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    valid = 0

    for box in boxes:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
        except Exception:
            continue

        if max(x1, y1, x2, y2) <= 1.0:
            x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0

        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        if x2 - x1 < 10 or y2 - y1 < 10:
            continue

        pad_x = (x2 - x1) * expand_ratio + 24.0
        pad_y = (y2 - y1) * expand_ratio + 24.0
        px1 = int(max(0, min(w, (x1 - pad_x) / 1000.0 * w)))
        py1 = int(max(0, min(h, (y1 - pad_y) / 1000.0 * h)))
        px2 = int(max(0, min(w, (x2 + pad_x) / 1000.0 * w)))
        py2 = int(max(0, min(h, (y2 + pad_y) / 1000.0 * h)))

        radius = max(12, int(min(px2 - px1, py2 - py1) * 0.22))
        if hasattr(draw, "rounded_rectangle"):
            draw.rounded_rectangle([px1, py1, px2, py2], radius=radius, fill=255)
        else:
            draw.rectangle([px1, py1, px2, py2], fill=255)
        valid += 1

    if valid == 0:
        return "", False

    hist = mask.histogram()
    white_pixels = sum(hist[128:])
    coverage = white_pixels / float(max(1, w * h))
    if allow_full_fallback and coverage >= 0.85:
        return "", True

    blur_r = max(8, int(min(w, h) * 0.018))
    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_r))

    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", False


def _prepare_and_upload_edit_image(
    base_url: str,
    init_image_data_url: str,
    mask_data_url: str,
    step: int,
    max_side: int = 2048,
) -> tuple[str, Image.Image, Image.Image | None, int, int, int, int]:
    """
    元画像（＋マスク）をComfyUIへアップロードする。
    戻り値: (uploaded_name, resized_rgb, mask_gray, gen_w, gen_h, exact_w, exact_h)
    """
    orig = Image.open(io.BytesIO(_decode_data_url(init_image_data_url))).convert("RGB")
    ow, oh = orig.size
    exact_w = max(256, min(4096, ow))
    exact_h = max(256, min(4096, oh))

    scale = min(1.0, max_side / float(max(ow, oh)))
    if max(ow, oh) < 512:
        scale = 768.0 / float(max(ow, oh))
        exact_w = int(round(ow * scale))
        exact_h = int(round(oh * scale))
    tw = round_dim(int(round(ow * scale)), step, max_val=max_side)
    th = round_dim(int(round(oh * scale)), step, max_val=max_side)
    resized_rgb = orig.resize((tw, th), Image.LANCZOS)

    mask_gray = None
    if mask_data_url:
        m_img = Image.open(io.BytesIO(_decode_data_url(mask_data_url))).convert("L")
        mask_gray = m_img.resize((tw, th), Image.LANCZOS).filter(ImageFilter.GaussianBlur(radius=6))
        alpha_band = mask_gray.point(lambda p: 255 - p)
        r, g, b = resized_rgb.split()
        upload_img = Image.merge("RGBA", (r, g, b, alpha_band))
    else:
        upload_img = resized_rgb

    buf = io.BytesIO()
    upload_img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    fname = f"lcs_edit_{int(time.time())}_{random.randint(1000, 9999)}.png"
    res = requests.post(
        f"{base_url.rstrip('/')}/upload/image",
        files={"image": (fname, png_bytes, "image/png")},
        data={"overwrite": "true", "type": "input"},
        timeout=20,
    )
    res.raise_for_status()
    uploaded_name = res.json().get("name", fname)
    return uploaded_name, resized_rgb, mask_gray, tw, th, exact_w, exact_h


def _pick_clip_type(avail_types: list[str], preferred: list[str], fallback: str) -> str:
    if not avail_types:
        return fallback
    for cand in preferred:
        if cand in avail_types:
            return cand
    return ""


def build_workflow(
    base_url: str,
    model_name: str,
    source: str,
    prompt: str,
    base_w: int,
    base_h: int,
    gen_w: int,
    gen_h: int,
    family: str,
    lora: str = "",
    lora_strength: float = 0.8,
    uploaded_image_name: str = "",
    has_mask: bool = False,
    denoise: float = 1.0,
    use_hires_pass: bool = False,
) -> tuple[dict | None, str, bool]:
    """
    あらゆる主要モデル形式へ自動配線する（高解像度2段階仕上げ Hires.fix 対応）。
    戻り値: (workflow_dict, error_message, used_native_edit)
    """
    seed = random.randint(1, 2**32 - 1)
    low = model_name.lower()
    actual_denoise = max(0.05, min(1.0, float(denoise))) if uploaded_image_name else 1.0
    neg_default = "worst quality, low quality, blurry, watermark, text, jpeg artifacts, deformed"
    used_native_edit = False

    # 1. モデル系統別の読み込みノード＆生成パラメータ
    if family == "KONTEXT":
        steps = 8 if ("turbo" in low or "schnell" in low) else 20
        cfg = 1.0
        scheduler = "simple"
        use_sd3_latent = True
        use_zero_neg = True
        use_flux_guidance = True
        flux_guidance_val = 2.5

        if source == "diffusion_model":
            parts = resolve_installed_parts("KONTEXT")
            t5_file = parts.get("t5xxl_fp8_e4m3fn.safetensors", "")
            clip_l = parts.get("clip_l.safetensors", "")
            vae_file = parts.get("ae.safetensors", "")
            if not t5_file or not clip_l or not vae_file:
                return None, "FLUX Kontext 用の頭脳パーツ（T5 / CLIP-L）またはVAE（ae.safetensors）が見つかりません。", False
            wf = {
                "4": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
                "11": {
                    "class_type": "DualCLIPLoader",
                    "inputs": {"clip_name1": t5_file, "clip_name2": clip_l, "type": "flux"},
                },
                "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
            }
            model_ref = ["4", 0]
            clip_ref = ["11", 0]
            vae_ref = ["12", 0]
            lora_model_only = True
        else:
            wf = {"4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": model_name}}}
            model_ref = ["4", 0]
            clip_ref = ["4", 1]
            vae_ref = ["4", 2]
            lora_model_only = False

    elif source == "diffusion_model" and family == "QWEN_EDIT":
        parts = resolve_installed_parts("QWEN_EDIT")
        clip_file = parts.get("qwen_2.5_vl_7b_fp8_scaled.safetensors", "")
        vae_file = parts.get("qwen_image_vae.safetensors", "")
        if not clip_file or not vae_file:
            return None, "Qwen-Image-Edit 用の頭脳パーツ（qwen_2.5_vl_7b）またはVAE（qwen_image_vae）が見つかりません。", False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["qwen_image"], "qwen_image")
        if not clip_type:
            return None, "ComfyUIのCLIPLoaderが qwen_image に対応していません。", False

        is_fast = "lightning" in low or "turbo" in low
        steps = 8 if is_fast else 20
        cfg = 1.0 if is_fast else 4.0
        scheduler = "simple"
        wf = {
            "4": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
            "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_file, "type": clip_type}},
            "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
        }
        model_ref = ["4", 0]
        clip_ref = ["11", 0]
        vae_ref = ["12", 0]
        use_sd3_latent = True
        use_zero_neg = is_fast
        use_flux_guidance = False
        flux_guidance_val = 3.5
        lora_model_only = True

    elif source == "diffusion_model" and family == "ANIMA":
        parts = resolve_installed_parts("ANIMA")
        clip_file = parts.get("qwen_3_06b_base.safetensors", "")
        vae_file = parts.get("qwen_image_vae.safetensors", "")
        if not clip_file or not vae_file:
            return None, "Anima 用の頭脳パーツ（qwen_3_06b_base）またはVAE（qwen_image_vae）が見つかりません。", False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["anima", "qwen_image"], "qwen_image")
        if not clip_type:
            return None, f"ComfyUIのCLIPLoaderが Anima (qwen_image) に対応していません（利用可能: {', '.join(avail_types[:8])}）。", False

        is_turbo = "turbo" in low
        steps = 8 if is_turbo else 28
        cfg = 1.0 if is_turbo else 4.0
        scheduler = "simple"
        wf = {
            "4": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
            "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_file, "type": clip_type}},
            "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
        }
        model_ref = ["4", 0]
        clip_ref = ["11", 0]
        vae_ref = ["12", 0]
        use_sd3_latent = False
        use_zero_neg = is_turbo
        use_flux_guidance = False
        flux_guidance_val = 3.5
        lora_model_only = True
        neg_default = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts"

    elif source == "diffusion_model" and family == "KREA2":
        parts = resolve_installed_parts("KREA2")
        clip_file = parts.get("qwen3vl_4b_fp8_scaled.safetensors", "")
        vae_file = parts.get("qwen_image_vae.safetensors", "")
        if not clip_file or not vae_file:
            return None, "Krea 2 用の頭脳パーツまたはVAEパーツが見つかりません。", False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["krea2", "qwen_image"], "krea2")
        if not clip_type:
            return None, f"ComfyUIのCLIPLoaderが krea2 に対応していません（利用可能: {', '.join(avail_types[:8])}）。", False

        steps = 8 if "turbo" in low else 28
        cfg = 1.0
        scheduler = "simple"
        wf = {
            "4": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
            "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_file, "type": clip_type}},
            "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
        }
        model_ref = ["4", 0]
        clip_ref = ["11", 0]
        vae_ref = ["12", 0]
        use_sd3_latent = True
        use_zero_neg = True
        use_flux_guidance = False
        flux_guidance_val = 3.5
        lora_model_only = True

    elif source == "diffusion_model" and family == "ZIMAGE":
        parts = resolve_installed_parts("ZIMAGE")
        clip_file = parts.get("qwen_3_4b.safetensors", "")
        vae_file = parts.get("ae.safetensors", "")
        if not clip_file or not vae_file:
            return None, "Z-Image 用の頭脳パーツ（qwen_3_4b）またはVAE（ae.safetensors）が見つかりません。", False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["lumina2", "qwen_image"], "lumina2")
        if not clip_type:
            return None, "ComfyUIのCLIPLoaderが Z-Image (lumina2) に対応していません。", False

        is_turbo = "turbo" in low
        steps = 9 if is_turbo else 28
        cfg = 1.0 if is_turbo else 4.0
        scheduler = "simple"
        wf = {
            "4": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
            "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_file, "type": clip_type}},
            "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
        }
        model_ref = ["4", 0]
        clip_ref = ["11", 0]
        vae_ref = ["12", 0]
        use_sd3_latent = True
        use_zero_neg = is_turbo
        use_flux_guidance = False
        flux_guidance_val = 3.5
        lora_model_only = True

    elif source == "diffusion_model" and family == "QWEN":
        parts = resolve_installed_parts("QWEN")
        clip_file = parts.get("qwen_2.5_vl_7b_fp8_scaled.safetensors", "")
        vae_file = parts.get("qwen_image_vae.safetensors", "")
        if not clip_file or not vae_file:
            return None, "Qwen-Image 用の頭脳パーツ（qwen_2.5_vl_7b）またはVAE（qwen_image_vae）が見つかりません。", False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["qwen_image"], "qwen_image")
        if not clip_type:
            return None, "ComfyUIのCLIPLoaderが qwen_image に対応していません。", False

        is_fast = "lightning" in low or "turbo" in low
        steps = 8 if is_fast else 24
        cfg = 1.0 if is_fast else 4.0
        scheduler = "simple"
        wf = {
            "4": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
            "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_file, "type": clip_type}},
            "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
        }
        model_ref = ["4", 0]
        clip_ref = ["11", 0]
        vae_ref = ["12", 0]
        use_sd3_latent = True
        use_zero_neg = is_fast
        use_flux_guidance = False
        flux_guidance_val = 3.5
        lora_model_only = True

    elif source == "diffusion_model" and family == "LUMINA2":
        parts = resolve_installed_parts("LUMINA2")
        clip_file = parts.get("gemma_2_2b_fp16.safetensors", "")
        vae_file = parts.get("ae.safetensors", "")
        if not clip_file or not vae_file:
            return None, "Lumina 2 用の頭脳パーツ（gemma_2_2b）またはVAE（ae.safetensors）が見つかりません。", False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["lumina2"], "lumina2")
        if not clip_type:
            return None, "ComfyUIのCLIPLoaderが lumina2 に対応していません。", False

        steps = 24
        cfg = 4.0
        scheduler = "simple"
        wf = {
            "4": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
            "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_file, "type": clip_type}},
            "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
        }
        model_ref = ["4", 0]
        clip_ref = ["11", 0]
        vae_ref = ["12", 0]
        use_sd3_latent = True
        use_zero_neg = False
        use_flux_guidance = False
        flux_guidance_val = 3.5
        lora_model_only = True

    elif source == "diffusion_model" and family == "FLUX":
        parts = resolve_installed_parts("FLUX")
        t5_file = parts.get("t5xxl_fp8_e4m3fn.safetensors", "")
        clip_l = parts.get("clip_l.safetensors", "")
        vae_file = parts.get("ae.safetensors", "")
        if not t5_file or not clip_l or not vae_file:
            return None, "FLUX 用の頭脳パーツ（T5 / CLIP-L）またはVAE（ae.safetensors）が見つかりません。", False

        steps = 4 if "schnell" in low else 20
        cfg = 1.0
        scheduler = "simple"
        wf = {
            "4": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
            "11": {
                "class_type": "DualCLIPLoader",
                "inputs": {"clip_name1": t5_file, "clip_name2": clip_l, "type": "flux"},
            },
            "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
        }
        model_ref = ["4", 0]
        clip_ref = ["11", 0]
        vae_ref = ["12", 0]
        use_sd3_latent = True
        use_zero_neg = True
        use_flux_guidance = "schnell" not in low
        flux_guidance_val = 3.5
        lora_model_only = True

    elif source == "checkpoint_no_clip" and family == "SD3":
        parts = resolve_installed_parts("SD3")
        clip_l = parts.get("clip_l.safetensors", "")
        clip_g = parts.get("clip_g.safetensors", "")
        t5_file = parts.get("t5xxl_fp8_e4m3fn.safetensors", "")
        if not (clip_l and clip_g and t5_file):
            return None, "SD 3.5 用の頭脳パーツ（CLIP-L / CLIP-G / T5-XXL）が見つかりません。", False

        steps = 8 if "turbo" in low else 24
        cfg = 1.0 if "turbo" in low else 4.5
        scheduler = "simple"
        wf = {
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": model_name}},
            "11": {
                "class_type": "TripleCLIPLoader",
                "inputs": {"clip_name1": clip_l, "clip_name2": clip_g, "clip_name3": t5_file},
            },
        }
        model_ref = ["4", 0]
        clip_ref = ["11", 0]
        vae_ref = ["4", 2]
        use_sd3_latent = True
        use_zero_neg = "turbo" in low
        use_flux_guidance = False
        flux_guidance_val = 3.5
        lora_model_only = True

    elif source == "diffusion_model":
        return None, (
            f"このパーツ分離型モデル（{model_name} / 系統: {family}）の自動配線はまだ未対応です。"
            "Anima / Krea 2 / FLUX / FLUX Kontext / Z-Image / Qwen-Image / Qwen-Image-Edit / Lumina 2 / SD3.5 "
            "または全部入り Checkpoint（SDXL / Illustrious / Pony / SD1.5）をご使用ください。"
        ), False

    else:
        steps = 20 if family == "FLUX" else 24
        cfg = 1.0 if family == "FLUX" else (4.5 if family == "SD3" else 7.0)
        scheduler = "simple" if family in ("FLUX", "SD3") else "normal"
        wf = {
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": model_name}},
        }
        model_ref = ["4", 0]
        clip_ref = ["4", 1]
        vae_ref = ["4", 2]
        use_sd3_latent = family in ("FLUX", "SD3")
        use_zero_neg = family == "FLUX"
        use_flux_guidance = False
        flux_guidance_val = 3.5
        lora_model_only = False

    # 2. LoRA の接続
    if lora:
        strength = max(0.0, min(2.0, float(lora_strength)))
        if lora_model_only:
            wf["10"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"lora_name": lora, "strength_model": strength, "model": model_ref},
            }
            model_ref = ["10", 0]
        else:
            wf["10"] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "lora_name": lora,
                    "strength_model": strength,
                    "strength_clip": strength,
                    "model": model_ref,
                    "clip": clip_ref,
                },
            }
            model_ref = ["10", 0]
            clip_ref = ["10", 1]

    # 3. 編集特化モデル（Kontext / Qwen-Image-Edit）のネイティブ編集配線
    if uploaded_image_name and not has_mask and family == "KONTEXT" and _fetch_node_info(base_url, "ReferenceLatent"):
        used_native_edit = True
        wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
        wf["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": vae_ref}}
        wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip_ref}}
        wf["23"] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": ["6", 0], "latent": ["21", 0]},
        }
        wf["13"] = {"class_type": "FluxGuidance", "inputs": {"conditioning": ["23", 0], "guidance": flux_guidance_val}}
        wf["7"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
        wf["5"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}}
        pos_ref = ["13", 0]
        neg_ref = ["7", 0]
        latent_ref = ["5", 0]
        actual_denoise = 1.0

    elif uploaded_image_name and not has_mask and family == "QWEN_EDIT":
        qedit_node = _fetch_node_info(base_url, "TextEncodeQwenImageEdit")
        ref_node = _fetch_node_info(base_url, "ReferenceLatent")
        if qedit_node:
            used_native_edit = True
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
            q_inputs = {"clip": clip_ref, "prompt": prompt}
            all_keys = set(qedit_node.get("input", {}).get("required", {}).keys()) | set(
                qedit_node.get("input", {}).get("optional", {}).keys()
            )
            if "vae" in all_keys:
                q_inputs["vae"] = vae_ref
            if "image" in all_keys:
                q_inputs["image"] = ["20", 0]
            wf["6"] = {"class_type": "TextEncodeQwenImageEdit", "inputs": q_inputs}
            if use_zero_neg:
                wf["7"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
            else:
                neg_inputs = dict(q_inputs)
                neg_inputs["prompt"] = ""
                wf["7"] = {"class_type": "TextEncodeQwenImageEdit", "inputs": neg_inputs}
            wf["5"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}}
            pos_ref = ["6", 0]
            neg_ref = ["7", 0]
            latent_ref = ["5", 0]
            actual_denoise = 1.0
        elif ref_node:
            used_native_edit = True
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
            wf["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": vae_ref}}
            wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip_ref}}
            wf["23"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["6", 0], "latent": ["21", 0]}}
            wf["7"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
            wf["5"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}}
            pos_ref = ["23", 0]
            neg_ref = ["7", 0]
            latent_ref = ["5", 0]
            actual_denoise = 1.0

    # 4. 通常生成 / 汎用 img2img / インペイント
    if not used_native_edit:
        wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip_ref}}
        pos_ref = ["6", 0]
        if use_flux_guidance:
            wf["13"] = {"class_type": "FluxGuidance", "inputs": {"conditioning": ["6", 0], "guidance": flux_guidance_val}}
            pos_ref = ["13", 0]

        if use_zero_neg:
            wf["7"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
        else:
            wf["7"] = {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": neg_default, "clip": clip_ref},
            }
        neg_ref = ["7", 0]

        if uploaded_image_name:
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
            wf["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": vae_ref}}
            latent_ref = ["21", 0]
            if has_mask:
                wf["22"] = {
                    "class_type": "SetLatentNoiseMask",
                    "inputs": {"samples": ["21", 0], "mask": ["20", 1]},
                }
                latent_ref = ["22", 0]
        else:
            canvas_w = base_w if use_hires_pass else gen_w
            canvas_h = base_h if use_hires_pass else gen_h
            wf["5"] = {
                "class_type": "EmptySD3LatentImage" if use_sd3_latent else "EmptyLatentImage",
                "inputs": {"width": canvas_w, "height": canvas_h, "batch_size": 1},
            }
            latent_ref = ["5", 0]

    # 5. KSampler（1段階目）→ VAEDecode
    wf["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": scheduler,
            "denoise": actual_denoise,
            "model": model_ref,
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": latent_ref,
        },
    }
    wf["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": vae_ref}}

    # 6. 高解像度2段階仕上げ（Hires.fix：新規生成かつ拡大が必要なときのみ接続）
    if use_hires_pass and not uploaded_image_name:
        hires_steps = max(8, steps) if steps <= 10 else max(14, int(round(steps * 0.65)))
        hires_denoise = 0.45 if steps <= 10 else 0.42
        wf["30"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["8", 0],
                "upscale_method": "lanczos",
                "width": gen_w,
                "height": gen_h,
                "crop": "disabled",
            },
        }
        wf["31"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["30", 0], "vae": vae_ref},
        }
        wf["32"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed + 1,
                "steps": hires_steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": scheduler,
                "denoise": hires_denoise,
                "model": model_ref,
                "positive": pos_ref,
                "negative": neg_ref,
                "latent_image": ["31", 0],
            },
        }
        wf["33"] = {"class_type": "VAEDecode", "inputs": {"samples": ["32", 0], "vae": vae_ref}}
        final_img_ref = ["33", 0]
    else:
        final_img_ref = ["8", 0]

    wf["9"] = {"class_type": "SaveImage", "inputs": {"filename_prefix": "LCS", "images": final_img_ref}}
    return wf, "", used_native_edit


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
    init_image_data_url: str = "",
    mask_data_url: str = "",
    denoise: float = 0.65,
    auto_masked: bool = False,
    hires_fix: bool = True,
    on_progress=None,
) -> dict:
    local = scan_local_models()
    model_info = local["checkpoints"].get(model_name) or local["diffusion_models"].get(model_name)
    lora_info = local["loras"].get(lora) if lora else None

    if model_name in local["diffusion_models"]:
        source = "diffusion_model"
    elif model_info and model_info.get("kind") == "checkpoint_no_clip":
        source = "checkpoint_no_clip"
    else:
        source = "checkpoint"

    family = model_info.get("family", detect_family(model_name)) if model_info else detect_family(model_name)
    step = 16 if family in ("ANIMA", "FLUX", "KONTEXT", "KREA2", "QWEN", "QWEN_EDIT", "ZIMAGE", "LUMINA2", "SD3") else 8

    missing = get_missing_parts(model_info) if model_info else []
    if missing:
        diag = diagnose_error("missing required parts", model_info, lora_info, vram_gb)
        return {"ok": False, "error": diag["cause"], "diagnosis": diag}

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

    uploaded_name = ""
    base_rgb_img = None
    mask_gray_img = None
    target_w = max(256, min(4096, int(width)))
    target_h = max(256, min(4096, int(height)))
    safe_max = _safe_diffusion_max_side(family, vram_gb)

    if init_image_data_url:
        if on_progress:
            on_progress(4, "元画像（・マスク）をComfyUIへ送信中…")
        uploaded_name, base_rgb_img, mask_gray_img, gen_w, gen_h, target_w, target_h = _prepare_and_upload_edit_image(
            base_url, init_image_data_url, mask_data_url, step=step, max_side=safe_max
        )
        base_w, base_h = gen_w, gen_h
        use_hires_pass = False
    else:
        base_w, base_h, gen_w, gen_h, use_hires_pass = _plan_generation_dims(
            target_w, target_h, step, family, vram_gb, hires_fix=bool(hires_fix)
        )

    wf, wf_err, used_native_edit = build_workflow(
        base_url,
        model_name,
        source,
        prompt,
        base_w,
        base_h,
        gen_w,
        gen_h,
        family,
        lora=lora,
        lora_strength=lora_strength,
        uploaded_image_name=uploaded_name,
        has_mask=bool(mask_gray_img),
        denoise=denoise,
        use_hires_pass=use_hires_pass,
    )
    if not wf:
        diag = diagnose_error(wf_err, model_info, lora_info, vram_gb)
        return {"ok": False, "error": wf_err, "diagnosis": diag}

    client_id = str(uuid.uuid4())
    if on_progress:
        on_progress(6, "ComfyUIへ接続中…")

    ws = websocket.create_connection(_to_ws_url(base_url, client_id), timeout=None)
    active_node = ""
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
            "20": "元画像を読み込み中…",
            "21": "元画像を解析(VAE Encode)中…",
            "22": "部分修正マスクを適用中…",
            "23": "元画像の構造を参照設定中…",
            "5": "キャンバス準備中…",
            "6": "プロンプト解析中…",
            "7": "ネガティブ解析中…",
            "13": "ガイダンス設定中…",
            "3": f"1段階目生成中 ({base_w}×{base_h})…" if use_hires_pass else f"画像生成中 ({gen_w}×{gen_h})…",
            "8": "1段階目を現像中…" if use_hires_pass else "画像を現像(VAE)中…",
            "30": f"高解像度へ拡大中 ({gen_w}×{gen_h})…",
            "31": "高解像度画像を再エンコード中…",
            "32": f"2段階目・高解像度仕上げ中 ({gen_w}×{gen_h})…",
            "33": "高解像度画像を現像(VAE)中…",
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
                    active_node = str(node)
                    if on_progress:
                        if active_node in ("4", "11", "12"):
                            pct = 10
                        elif active_node == "30":
                            pct = 55
                        elif active_node == "31":
                            pct = 57
                        elif active_node == "33":
                            pct = 94
                        elif active_node == "8":
                            pct = 53 if use_hires_pass else 92
                        else:
                            pct = 15
                        on_progress(pct, node_labels.get(active_node, f"ノード {active_node} 実行中…"))

            elif mtype == "progress":
                if mdata.get("prompt_id") == prompt_id or not mdata.get("prompt_id"):
                    val = int(mdata.get("value", 0))
                    mx = max(1, int(mdata.get("max", 1)))
                    ratio = val / float(mx)
                    if use_hires_pass and active_node == "3":
                        pct = int(15 + ratio * 37)
                        label = f"1段階目 {val}/{mx} ({int(ratio * 100)}%)"
                    elif use_hires_pass and active_node == "32":
                        pct = int(58 + ratio * 35)
                        label = f"2段階仕上げ {val}/{mx} ({int(ratio * 100)}%)"
                    else:
                        pct = int(ratio * 100)
                        label = f"ステップ {val} / {mx} ({pct}%)"
                    if on_progress:
                        on_progress(pct, label)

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

            # インペイント仕上げ合成 ＆ 指定サイズ（例: 1920x1080 / 3840x2160）への厳密仕上げ
            try:
                final_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                if base_rgb_img is not None and mask_gray_img is not None and not used_native_edit:
                    if final_img.size != base_rgb_img.size:
                        final_img = final_img.resize(base_rgb_img.size, Image.LANCZOS)
                    final_img = Image.composite(final_img, base_rgb_img, mask_gray_img)

                if final_img.size != (target_w, target_h):
                    final_img = final_img.resize((target_w, target_h), Image.LANCZOS)

                out_buf = io.BytesIO()
                final_img.save(out_buf, format="PNG")
                img_bytes = out_buf.getvalue()
            except Exception:
                pass

            os.makedirs(outputs_dir, exist_ok=True)
            save_path = os.path.join(outputs_dir, f"lcs_{int(time.time())}.png")
            with open(save_path, "wb") as f:
                f.write(img_bytes)
            b64 = base64.b64encode(img_bytes).decode("ascii")
            if on_progress:
                on_progress(100, "完了")

            if used_native_edit:
                edit_mode = "native_edit"
            elif mask_gray_img is not None:
                edit_mode = "auto_inpaint" if auto_masked else "inpaint"
            elif base_rgb_img is not None:
                edit_mode = "img2img"
            else:
                edit_mode = "txt2img"

            return {
                "ok": True,
                "image_data_url": f"data:image/png;base64,{b64}",
                "saved_path": save_path,
                "width": target_w,
                "height": target_h,
                "gen_width": gen_w,
                "gen_height": gen_h,
                "used_hires": use_hires_pass,
                "edit_mode": edit_mode,
            }

    diag = diagnose_error("ComfyUI returned no images", model_info, lora_info, vram_gb)
    return {"ok": False, "error": diag["cause"], "diagnosis": diag}
