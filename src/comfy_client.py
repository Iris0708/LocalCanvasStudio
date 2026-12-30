import base64
import io
import json
import os
import random
import subprocess
import threading
import time
import uuid
from urllib.parse import urlencode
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
    is_video_family,
)

_active_ws_lock = threading.Lock()
_active_ws_list: list = []


def _is_cancelled(cancel_event: threading.Event | None) -> bool:
    return cancel_event is not None and cancel_event.is_set()


def _cancelled_result() -> dict:
    return {
        "ok": False,
        "cancelled": True,
        "error": "ユーザーにより処理が停止されました。",
    }


def interrupt_comfy(base_url: str) -> None:
    """ComfyUI の実行中ジョブを中断し、待機キュー消去と WebSocket 切断を行う"""
    url = base_url.rstrip("/")
    try:
        requests.post(f"{url}/interrupt", timeout=3)
    except Exception:
        pass
    try:
        requests.post(f"{url}/queue", json={"clear": True}, timeout=3)
    except Exception:
        pass

    with _active_ws_lock:
        targets = list(_active_ws_list)
        _active_ws_list.clear()
    for ws in targets:
        try:
            ws.close()
        except Exception:
            pass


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


def _node_input_keys(node_info: dict | None) -> set[str]:
    if not isinstance(node_info, dict):
        return set()
    inp = node_info.get("input", {}) or {}
    return set((inp.get("required") or {}).keys()) | set((inp.get("optional") or {}).keys())


def _find_output_index(
    node_info: dict | None,
    target_type: str,
    default_idx: int,
    occurrence: int = 0,
) -> int:
    """ComfyUI ノード定義の output 配列から指定データ型のポート番号を自動検出する"""
    if not isinstance(node_info, dict):
        return default_idx
    outputs = node_info.get("output") or []
    if not isinstance(outputs, list) or not outputs:
        return default_idx
    target_up = target_type.upper()
    hits = [i for i, t in enumerate(outputs) if str(t).upper() == target_up]
    if len(hits) > occurrence:
        return hits[occurrence]
    return min(default_idx, len(outputs) - 1)


def _fetch_cliploader_types(base_url: str) -> list[str]:
    info = _fetch_node_info(base_url, "CLIPLoader")
    if not info:
        return []
    req = info.get("input", {}).get("required", {})
    type_spec = req.get("type", [])
    if isinstance(type_spec, list) and type_spec and isinstance(type_spec[0], list):
        return type_spec[0]
    return []


def _pick_sampler_name(base_url: str, preferred: list[str], fallback: str = "euler") -> str:
    info = _fetch_node_info(base_url, "KSamplerSelect") or _fetch_node_info(base_url, "KSampler")
    if not info:
        return fallback
    req = info.get("input", {}).get("required", {})
    spec = req.get("sampler_name", [])
    avail = spec[0] if (isinstance(spec, list) and spec and isinstance(spec[0], list)) else []
    if not avail:
        return fallback
    for name in preferred:
        if name in avail:
            return name
    return fallback if fallback in avail else avail[0]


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
                "is_video_model": is_video_family(fam_fallback),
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
                "is_video_model": bool(info.get("is_video_model", is_video_family(fam))),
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
                "is_video_model": is_video_family(fam_fallback),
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
                "is_video_model": bool(info.get("is_video_model", is_video_family(fam))),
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
    if "minimax_h3" in low or "h3_fl2va" in low:
        return "MINIMAX_H3"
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

    blur_r = max(4, min(10, int(min(w, h) * 0.01)))
    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_r))

    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", False


def _erase_masked_area_rgb(rgb_img: Image.Image, mask_gray: Image.Image) -> Image.Image:
    w, h = rgb_img.size
    sw = max(16, min(128, w // 4))
    sh = max(16, min(128, h // 4))
    s_rgb = rgb_img.resize((sw, sh), Image.BILINEAR)
    s_mask = mask_gray.resize((sw, sh), Image.NEAREST)

    r_sum = g_sum = b_sum = cnt = 0
    for (r, g, b), m in zip(s_rgb.getdata(), s_mask.getdata()):
        if m < 64:
            r_sum += r
            g_sum += g
            b_sum += b
            cnt += 1
    avg_color = (r_sum // cnt, g_sum // cnt, b_sum // cnt) if cnt > 0 else (128, 128, 128)

    fill_base = Image.new("RGB", (w, h), avg_color)
    nw = max(1, w // 4)
    nh = max(1, h // 4)
    noise_rgb = Image.frombytes("RGB", (nw, nh), os.urandom(nw * nh * 3)).resize((w, h), Image.BILINEAR)
    fill_img = Image.blend(fill_base, noise_rgb, 0.22)

    erase_mask = mask_gray.point(lambda p: 255 if p >= 96 else 0).filter(ImageFilter.GaussianBlur(radius=3))
    return Image.composite(fill_img, rgb_img, erase_mask)


def _compute_crop_box(
    mask_gray: Image.Image,
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.45,
    min_pad_px: int = 64,
    max_cover_ratio: float = 0.58,
) -> tuple[int, int, int, int] | None:
    binary = mask_gray.point(lambda p: 255 if p >= 20 else 0)
    bbox = binary.getbbox()
    if not bbox:
        return None

    bx1, by1, bx2, by2 = bbox
    bw = bx2 - bx1
    bh = by2 - by1
    if bw < 8 or bh < 8:
        return None
    if (bw * bh) >= (img_w * img_h * max_cover_ratio):
        return None

    pad_x = max(min_pad_px, int(bw * pad_ratio))
    pad_y = max(min_pad_px, int(bh * pad_ratio))
    cx1 = max(0, bx1 - pad_x)
    cy1 = max(0, by1 - pad_y)
    cx2 = min(img_w, bx2 + pad_x)
    cy2 = min(img_h, by2 + pad_y)

    cw = cx2 - cx1
    ch = cy2 - cy1
    if cw < ch * 0.55:
        target_cw = min(img_w, int(ch * 0.65))
        center_x = (cx1 + cx2) // 2
        cx1 = max(0, center_x - target_cw // 2)
        cx2 = min(img_w, cx1 + target_cw)
        if cx2 - cx1 < target_cw:
            cx1 = max(0, cx2 - target_cw)
    elif ch < cw * 0.55:
        target_ch = min(img_h, int(cw * 0.65))
        center_y = (cy1 + cy2) // 2
        cy1 = max(0, center_y - target_ch // 2)
        cy2 = min(img_h, cy1 + target_ch)
        if cy2 - cy1 < target_ch:
            cy1 = max(0, cy2 - target_ch)

    if ((cx2 - cx1) * (cy2 - cy1)) >= (img_w * img_h * 0.82):
        return None

    return (cx1, cy1, cx2, cy2)


def _upload_png_to_comfy(base_url: str, img: Image.Image, prefix: str = "lcs_edit") -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    fname = f"{prefix}_{int(time.time())}_{random.randint(1000, 9999)}.png"
    res = requests.post(
        f"{base_url.rstrip('/')}/upload/image",
        files={"image": (fname, png_bytes, "image/png")},
        data={"overwrite": "true", "type": "input"},
        timeout=20,
    )
    res.raise_for_status()
    return res.json().get("name", fname)


def _upload_reference_character_image(base_url: str, ref_data_url: str, max_side: int = 1024) -> str:
    """2枚同時参照用の登録キャラ画像を白背景RGBへ整えて ComfyUI へアップロードする"""
    img = Image.open(io.BytesIO(_decode_data_url(ref_data_url))).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(bg, img).convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.LANCZOS)
    return _upload_png_to_comfy(base_url, rgb, prefix="lcs_refchar")


def _prepare_and_upload_edit_image(
    base_url: str,
    init_image_data_url: str,
    mask_data_url: str,
    step: int,
    family: str,
    safe_max: int = 2048,
    erase_masked_bg: bool = False,
    crop_stitch: bool = True,
) -> dict:
    orig = Image.open(io.BytesIO(_decode_data_url(init_image_data_url))).convert("RGB")
    ow, oh = orig.size
    exact_w = max(256, min(4096, ow))
    exact_h = max(256, min(4096, oh))

    full_mask = None
    if mask_data_url:
        m_img = Image.open(io.BytesIO(_decode_data_url(mask_data_url))).convert("L")
        if m_img.size != (ow, oh):
            m_img = m_img.resize((ow, oh), Image.LANCZOS)
        full_mask = m_img

    crop_box = None
    if full_mask is not None and crop_stitch:
        crop_box = _compute_crop_box(full_mask, ow, oh)

    did_erase = False
    if crop_box is not None:
        cx1, cy1, cx2, cy2 = crop_box
        work_orig_rgb = orig.crop(crop_box)
        crop_w, crop_h = work_orig_rgb.size
        blur_r = max(2, min(7, int(min(crop_w, crop_h) * 0.008)))
        stitch_mask = full_mask.crop(crop_box).filter(ImageFilter.GaussianBlur(radius=blur_r))

        ideal_long = 768.0 if family == "SD1.5" else (min(float(safe_max), 1280.0) if max(crop_w, crop_h) > 1280 else 1024.0)
        scale = ideal_long / float(max(crop_w, crop_h))
        tw = round_dim(int(round(crop_w * scale)), step, max_val=safe_max)
        th = round_dim(int(round(crop_h * scale)), step, max_val=safe_max)

        resized_rgb = work_orig_rgb.resize((tw, th), Image.LANCZOS)
        resized_mask = stitch_mask.resize((tw, th), Image.LANCZOS)

        if erase_masked_bg:
            upload_rgb = _erase_masked_area_rgb(resized_rgb, resized_mask)
            did_erase = True
        else:
            upload_rgb = resized_rgb

        alpha_band = resized_mask.point(lambda p: 255 - p)
        r, g, b = upload_rgb.split()
        upload_img = Image.merge("RGBA", (r, g, b, alpha_band))
        uploaded_name = _upload_png_to_comfy(base_url, upload_img)

        return {
            "uploaded_name": uploaded_name,
            "full_orig_rgb": orig,
            "crop_box": crop_box,
            "stitch_mask": stitch_mask,
            "base_rgb": work_orig_rgb,
            "mask_gray": stitch_mask,
            "gen_w": tw,
            "gen_h": th,
            "target_w": exact_w,
            "target_h": exact_h,
            "used_crop_stitch": True,
            "erased_bg": did_erase,
        }

    scale = min(1.0, safe_max / float(max(ow, oh)))
    if max(ow, oh) < 512:
        scale = 768.0 / float(max(ow, oh))
        exact_w = int(round(ow * scale))
        exact_h = int(round(oh * scale))
    tw = round_dim(int(round(ow * scale)), step, max_val=safe_max)
    th = round_dim(int(round(oh * scale)), step, max_val=safe_max)
    resized_rgb = orig.resize((tw, th), Image.LANCZOS)

    mask_gray = None
    if full_mask is not None:
        blur_r = max(2, min(8, int(min(tw, th) * 0.008)))
        mask_gray = full_mask.resize((tw, th), Image.LANCZOS).filter(ImageFilter.GaussianBlur(radius=blur_r))
        if erase_masked_bg:
            upload_rgb = _erase_masked_area_rgb(resized_rgb, mask_gray)
            did_erase = True
        else:
            upload_rgb = resized_rgb
        alpha_band = mask_gray.point(lambda p: 255 - p)
        r, g, b = upload_rgb.split()
        upload_img = Image.merge("RGBA", (r, g, b, alpha_band))
    else:
        upload_img = resized_rgb

    uploaded_name = _upload_png_to_comfy(base_url, upload_img)
    return {
        "uploaded_name": uploaded_name,
        "full_orig_rgb": orig,
        "crop_box": None,
        "stitch_mask": None,
        "base_rgb": resized_rgb,
        "mask_gray": mask_gray,
        "gen_w": tw,
        "gen_h": th,
        "target_w": exact_w,
        "target_h": exact_h,
        "used_crop_stitch": False,
        "erased_bg": did_erase,
    }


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
    uploaded_ref_name: str = "",
    has_mask: bool = False,
    denoise: float = 1.0,
    use_hires_pass: bool = False,
    auto_save: bool = False,
) -> tuple[dict | None, str, bool, bool]:
    seed = random.randint(1, 2**32 - 1)
    low = model_name.lower()
    actual_denoise = max(0.05, min(1.0, float(denoise))) if uploaded_image_name else 1.0
    neg_default = "worst quality, low quality, blurry, watermark, text, jpeg artifacts, deformed"
    used_native_edit = False
    used_two_image_ref = False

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
                return None, "FLUX Kontext 用の頭脳パーツ（T5 / CLIP-L）またはVAE（ae.safetensors）が見つかりません。", False, False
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
            return None, "Qwen-Image-Edit 用の頭脳パーツ（qwen_2.5_vl_7b）またはVAE（qwen_image_vae）が見つかりません。", False, False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["qwen_image"], "qwen_image")
        if not clip_type:
            return None, "ComfyUIのCLIPLoaderが qwen_image に対応していません。", False, False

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
            return None, "Anima 用の頭脳パーツ（qwen_3_06b_base）またはVAE（qwen_image_vae）が見つかりません。", False, False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["anima", "qwen_image"], "qwen_image")
        if not clip_type:
            return None, f"ComfyUIのCLIPLoaderが Anima (qwen_image) に対応していません（利用可能: {', '.join(avail_types[:8])}）。", False, False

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
            return None, "Krea 2 用の頭脳パーツまたはVAEパーツが見つかりません。", False, False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["krea2", "qwen_image"], "krea2")
        if not clip_type:
            return None, f"ComfyUIのCLIPLoaderが krea2 に対応していません（利用可能: {', '.join(avail_types[:8])}）。", False, False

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
            return None, "Z-Image 用の頭脳パーツ（qwen_3_4b）またはVAE（ae.safetensors）が見つかりません。", False, False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["lumina2", "qwen_image"], "lumina2")
        if not clip_type:
            return None, "ComfyUIのCLIPLoaderが Z-Image (lumina2) に対応していません。", False, False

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
            return None, "Qwen-Image 用の頭脳パーツ（qwen_2.5_vl_7b）またはVAE（qwen_image_vae）が見つかりません。", False, False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["qwen_image"], "qwen_image")
        if not clip_type:
            return None, "ComfyUIのCLIPLoaderが qwen_image に対応していません。", False, False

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
            return None, "Lumina 2 用の頭脳パーツ（gemma_2_2b）またはVAE（ae.safetensors）が見つかりません。", False, False

        avail_types = _fetch_cliploader_types(base_url)
        clip_type = _pick_clip_type(avail_types, ["lumina2"], "lumina2")
        if not clip_type:
            return None, "ComfyUIのCLIPLoaderが lumina2 に対応していません。", False, False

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
            return None, "FLUX 用の頭脳パーツ（T5 / CLIP-L）またはVAE（ae.safetensors）が見つかりません。", False, False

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
            return None, "SD 3.5 用の頭脳パーツ（CLIP-L / CLIP-G / T5-XXL）が見つかりません。", False, False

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
            "（動画モデル MiniMax H3 は「🎬 動画を作成」モードから実行してください。）"
        ), False, False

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

    # ===== 編集特化モデル（FLUX Kontext / Qwen-Image-Edit）ネイティブ編集・2枚同時参照 =====
    if uploaded_image_name and not has_mask and family == "KONTEXT" and _fetch_node_info(base_url, "ReferenceLatent"):
        used_native_edit = True
        wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
        wf["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": vae_ref}}
        wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip_ref}}
        wf["23"] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": ["6", 0], "latent": ["21", 0]},
        }
        cond_ref = ["23", 0]
        if uploaded_ref_name:
            used_two_image_ref = True
            wf["25"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_ref_name}}
            wf["26"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["25", 0], "vae": vae_ref}}
            wf["27"] = {
                "class_type": "ReferenceLatent",
                "inputs": {"conditioning": ["23", 0], "latent": ["26", 0]},
            }
            cond_ref = ["27", 0]

        wf["13"] = {"class_type": "FluxGuidance", "inputs": {"conditioning": cond_ref, "guidance": flux_guidance_val}}
        wf["7"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
        wf["5"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}}
        pos_ref = ["13", 0]
        neg_ref = ["7", 0]
        latent_ref = ["5", 0]
        actual_denoise = 1.0

    elif uploaded_image_name and not has_mask and family == "QWEN_EDIT":
        qplus_node = _fetch_node_info(base_url, "TextEncodeQwenImageEditPlus")
        qedit_node = _fetch_node_info(base_url, "TextEncodeQwenImageEdit")
        ref_node = _fetch_node_info(base_url, "ReferenceLatent")

        if uploaded_ref_name and qplus_node:
            used_native_edit = True
            used_two_image_ref = True
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
            wf["25"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_ref_name}}
            all_keys = _node_input_keys(qplus_node)
            q_inputs = {"clip": clip_ref, "prompt": prompt}
            if "vae" in all_keys:
                q_inputs["vae"] = vae_ref
            if "image1" in all_keys:
                q_inputs["image1"] = ["20", 0]
            elif "image" in all_keys:
                q_inputs["image"] = ["20", 0]
            if "image2" in all_keys:
                q_inputs["image2"] = ["25", 0]
            wf["6"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": q_inputs}
            if use_zero_neg:
                wf["7"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
            else:
                neg_inputs = dict(q_inputs)
                neg_inputs["prompt"] = ""
                wf["7"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": neg_inputs}
            wf["5"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}}
            pos_ref = ["6", 0]
            neg_ref = ["7", 0]
            latent_ref = ["5", 0]
            actual_denoise = 1.0

        elif qedit_node:
            used_native_edit = True
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
            q_inputs = {"clip": clip_ref, "prompt": prompt}
            all_keys = _node_input_keys(qedit_node)
            if "vae" in all_keys:
                q_inputs["vae"] = vae_ref
            if "image" in all_keys:
                q_inputs["image"] = ["20", 0]
            wf["6"] = {"class_type": "TextEncodeQwenImageEdit", "inputs": q_inputs}
            pos_ref = ["6", 0]
            if uploaded_ref_name and ref_node:
                used_two_image_ref = True
                wf["25"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_ref_name}}
                wf["26"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["25", 0], "vae": vae_ref}}
                wf["27"] = {
                    "class_type": "ReferenceLatent",
                    "inputs": {"conditioning": ["6", 0], "latent": ["26", 0]},
                }
                pos_ref = ["27", 0]
            if use_zero_neg:
                wf["7"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
            else:
                neg_inputs = dict(q_inputs)
                neg_inputs["prompt"] = ""
                wf["7"] = {"class_type": "TextEncodeQwenImageEdit", "inputs": neg_inputs}
            wf["5"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}}
            neg_ref = ["7", 0]
            latent_ref = ["5", 0]
            actual_denoise = 1.0

        elif ref_node:
            used_native_edit = True
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}}
            wf["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": vae_ref}}
            wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip_ref}}
            wf["23"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["6", 0], "latent": ["21", 0]}}
            pos_ref = ["23", 0]
            if uploaded_ref_name:
                used_two_image_ref = True
                wf["25"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_ref_name}}
                wf["26"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["25", 0], "vae": vae_ref}}
                wf["27"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["23", 0], "latent": ["26", 0]}}
                pos_ref = ["27", 0]
            wf["7"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
            wf["5"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}}
            neg_ref = ["7", 0]
            latent_ref = ["5", 0]
            actual_denoise = 1.0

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

    if auto_save or not _fetch_node_info(base_url, "PreviewImage"):
        wf["9"] = {"class_type": "SaveImage", "inputs": {"filename_prefix": "LCS", "images": final_img_ref}}
    else:
        wf["9"] = {"class_type": "PreviewImage", "inputs": {"images": final_img_ref}}

    return wf, "", used_native_edit, used_two_image_ref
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
    ref_character_image_data_url: str = "",
    mask_data_url: str = "",
    denoise: float = 0.65,
    auto_masked: bool = False,
    hires_fix: bool = True,
    erase_masked_bg: bool = False,
    crop_stitch: bool = True,
    composite_mode: str = "",
    real_anime_fusion: bool = False,
    on_progress=None,
    cancel_event: threading.Event | None = None,
    auto_save: bool = False,
) -> dict:
    if _is_cancelled(cancel_event):
        return _cancelled_result()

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

    should_erase_bg = bool(erase_masked_bg) and composite_mode != "blend"
    effective_denoise = float(denoise)

    uploaded_name = ""
    uploaded_ref_name = ""
    prep = None
    target_w = max(256, min(4096, int(width)))
    target_h = max(256, min(4096, int(height)))
    safe_max = _safe_diffusion_max_side(family, vram_gb)

    if init_image_data_url:
        if on_progress:
            on_progress(4, "元画像（・マスク）を準備してComfyUIへ送信中…")
        if _is_cancelled(cancel_event):
            return _cancelled_result()
        prep = _prepare_and_upload_edit_image(
            base_url,
            init_image_data_url,
            mask_data_url,
            step=step,
            family=family,
            safe_max=safe_max,
            erase_masked_bg=should_erase_bg,
            crop_stitch=bool(crop_stitch),
        )
        uploaded_name = prep["uploaded_name"]
        gen_w = prep["gen_w"]
        gen_h = prep["gen_h"]
        base_w, base_h = gen_w, gen_h
        target_w = prep["target_w"]
        target_h = prep["target_h"]
        use_hires_pass = False
        if prep["erased_bg"]:
            effective_denoise = max(0.95, min(1.0, effective_denoise))

        if ref_character_image_data_url and not mask_data_url and is_edit_family(family):
            if on_progress:
                on_progress(5, "2枚同時参照用の登録キャラ画像をComfyUIへ送信中…")
            uploaded_ref_name = _upload_reference_character_image(base_url, ref_character_image_data_url)
    else:
        base_w, base_h, gen_w, gen_h, use_hires_pass = _plan_generation_dims(
            target_w, target_h, step, family, vram_gb, hires_fix=bool(hires_fix)
        )

    if _is_cancelled(cancel_event):
        return _cancelled_result()

    has_mask = bool(prep and (prep["mask_gray"] is not None or prep["stitch_mask"] is not None))
    wf, wf_err, used_native_edit, used_two_image_ref = build_workflow(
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
        uploaded_ref_name=uploaded_ref_name,
        has_mask=has_mask,
        denoise=effective_denoise,
        use_hires_pass=use_hires_pass,
        auto_save=bool(auto_save),
    )
    if not wf:
        diag = diagnose_error(wf_err, model_info, lora_info, vram_gb)
        return {"ok": False, "error": wf_err, "diagnosis": diag}

    client_id = str(uuid.uuid4())
    if on_progress:
        on_progress(6, "ComfyUIへ接続中…")

    ws = websocket.create_connection(_to_ws_url(base_url, client_id), timeout=10)
    ws.settimeout(0.5)
    with _active_ws_lock:
        _active_ws_list.append(ws)

    active_node = ""
    try:
        if _is_cancelled(cancel_event):
            return _cancelled_result()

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
        crop_suffix = " [切り出し高精細]" if (prep and prep["used_crop_stitch"]) else ""
        ref_suffix = " [2枚同時参照]" if used_two_image_ref else ""
        node_labels = {
            "4": "本体モデル読み込み中…",
            "11": "頭脳パーツ(CLIP/Text Encoder)読み込み中…",
            "12": "現像パーツ(VAE)読み込み中…",
            "10": "LoRA適用中…",
            "20": "背景画像を読み込み中…",
            "21": "背景画像を解析(VAE Encode)中…",
            "22": "部分修正マスクを適用中…",
            "23": "背景画像の構造を参照設定中…",
            "25": "登録キャラ画像を読み込み中…",
            "26": "登録キャラ画像を解析中…",
            "27": "背景＋キャラの2枚参照を統合中…",
            "5": "キャンバス準備中…",
            "6": "プロンプト解析中…",
            "7": "ネガティブ解析中…",
            "13": "ガイダンス設定中…",
            "3": f"1段階目生成中 ({base_w}×{base_h})…" if use_hires_pass else f"画像生成中 ({gen_w}×{gen_h}){crop_suffix}{ref_suffix}…",
            "8": "1段階目を現像中…" if use_hires_pass else "画像を現像(VAE)中…",
            "30": f"高解像度へ拡大中 ({gen_w}×{gen_h})…",
            "31": "高解像度画像を再エンコード中…",
            "32": f"2段階目・高解像度仕上げ中 ({gen_w}×{gen_h})…",
            "33": "高解像度画像を現像(VAE)中…",
            "9": "画像を保存中…" if auto_save else "画像を出力中…",
        }

        while True:
            if _is_cancelled(cancel_event):
                return _cancelled_result()
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            except Exception:
                if _is_cancelled(cancel_event):
                    return _cancelled_result()
                raise

            if not isinstance(raw, str):
                continue
            msg = json.loads(raw)
            mtype = msg.get("type")
            mdata = msg.get("data", {})

            if mtype == "execution_interrupted":
                if mdata.get("prompt_id") == prompt_id or _is_cancelled(cancel_event):
                    return _cancelled_result()

            elif mtype == "executing":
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
                        label = f"ステップ {val} / {mx} ({pct}%){crop_suffix}{ref_suffix}"
                    if on_progress:
                        on_progress(pct, label)

            elif mtype == "execution_error":
                if mdata.get("prompt_id") == prompt_id:
                    if _is_cancelled(cancel_event):
                        return _cancelled_result()
                    raw_err = f"{mdata.get('node_type', '')}: {mdata.get('exception_message', '')}"
                    diag = diagnose_error(raw_err, model_info, lora_info, vram_gb)
                    return {"ok": False, "error": diag["cause"], "diagnosis": diag}
    except Exception as e:
        if _is_cancelled(cancel_event):
            return _cancelled_result()
        diag = diagnose_error(str(e), model_info, lora_info, vram_gb)
        return {"ok": False, "error": diag["cause"], "diagnosis": diag}
    finally:
        with _active_ws_lock:
            if ws in _active_ws_list:
                _active_ws_list.remove(ws)
        try:
            ws.close()
        except Exception:
            pass

    if _is_cancelled(cancel_event):
        return _cancelled_result()

    hist = requests.get(f"{base_url.rstrip('/')}/history/{prompt_id}", timeout=10).json()
    entry = hist.get(prompt_id, {})
    if entry.get("status", {}).get("status_str") == "error":
        raw_err = _extract_raw_error(entry)
        diag = diagnose_error(raw_err, model_info, lora_info, vram_gb)
        return {"ok": False, "error": diag["cause"], "diagnosis": diag}

    outputs = entry.get("outputs", {})
    for node_out in outputs.values():
        if "images" in node_out:
            if _is_cancelled(cancel_event):
                return _cancelled_result()

            info = node_out["images"][0]
            params = {
                "filename": info["filename"],
                "subfolder": info.get("subfolder", ""),
                "type": info.get("type", "output"),
            }
            img_bytes = requests.get(f"{base_url.rstrip('/')}/view", params=params, timeout=30).content

            try:
                gen_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                if prep is not None and not used_native_edit and prep["used_crop_stitch"]:
                    cx1, cy1, cx2, cy2 = prep["crop_box"]
                    crop_w = cx2 - cx1
                    crop_h = cy2 - cy1
                    if gen_img.size != (crop_w, crop_h):
                        gen_img = gen_img.resize((crop_w, crop_h), Image.LANCZOS)
                    blended_crop = Image.composite(gen_img, prep["base_rgb"], prep["stitch_mask"])
                    final_img = prep["full_orig_rgb"].copy()
                    final_img.paste(blended_crop, (cx1, cy1))
                elif prep is not None and not used_native_edit and prep["mask_gray"] is not None:
                    if gen_img.size != prep["base_rgb"].size:
                        gen_img = gen_img.resize(prep["base_rgb"].size, Image.LANCZOS)
                    final_img = Image.composite(gen_img, prep["base_rgb"], prep["mask_gray"])
                else:
                    final_img = gen_img

                if final_img.size != (target_w, target_h):
                    final_img = final_img.resize((target_w, target_h), Image.LANCZOS)

                out_buf = io.BytesIO()
                final_img.save(out_buf, format="PNG")
                img_bytes = out_buf.getvalue()
            except Exception:
                pass

            save_path = ""
            if auto_save:
                os.makedirs(outputs_dir, exist_ok=True)
                save_path = os.path.join(outputs_dir, f"lcs_{int(time.time())}.png")
                with open(save_path, "wb") as f:
                    f.write(img_bytes)

            b64 = base64.b64encode(img_bytes).decode("ascii")
            if on_progress:
                on_progress(100, "完了")

            if used_two_image_ref:
                edit_mode = "spatial_2ref"
            elif used_native_edit and composite_mode in ("spatial", "spatial_placed"):
                edit_mode = "spatial_fusion"
            elif used_native_edit:
                edit_mode = "native_edit"
            elif composite_mode == "blend":
                edit_mode = "composite_blend"
            elif has_mask and (real_anime_fusion or composite_mode == "repose"):
                edit_mode = "fusion_inpaint"
            elif has_mask:
                edit_mode = "auto_inpaint" if auto_masked else "inpaint"
            elif prep is not None:
                edit_mode = "img2img"
            else:
                edit_mode = "txt2img"

            return {
                "ok": True,
                "image_data_url": f"data:image/png;base64,{b64}",
                "saved_path": save_path,
                "saved": bool(save_path),
                "width": target_w,
                "height": target_h,
                "gen_width": gen_w,
                "gen_height": gen_h,
                "used_hires": use_hires_pass,
                "used_crop_stitch": bool(prep and prep["used_crop_stitch"] and not used_native_edit),
                "erased_bg": bool(prep and prep["erased_bg"] and not used_native_edit),
                "used_two_image_ref": used_two_image_ref,
                "applied_denoise": round(effective_denoise, 2),
                "edit_mode": edit_mode,
            }

    diag = diagnose_error("ComfyUI returned no images", model_info, lora_info, vram_gb)
    return {"ok": False, "error": diag["cause"], "diagnosis": diag}


# ===== I2V 自動アスペクト比補完（元絵無改変アウトペインティング） =====
def _open_image_any(image_data_url: str = "", image_path: str = "") -> Image.Image | None:
    try:
        if image_path and os.path.isfile(image_path):
            return Image.open(image_path).convert("RGB")
        if image_data_url:
            return Image.open(io.BytesIO(_decode_data_url(image_data_url))).convert("RGB")
    except Exception:
        pass
    return None


def needs_aspect_outpaint(
    target_w: int,
    target_h: int,
    image_data_url: str = "",
    image_path: str = "",
    tolerance: float = 0.04,
) -> bool:
    """元画像と動画目標サイズのアスペクト比が一定以上ズレているか判定する"""
    img = _open_image_any(image_data_url=image_data_url, image_path=image_path)
    if img is None or target_w <= 0 or target_h <= 0:
        return False
    ow, oh = img.size
    if ow <= 0 or oh <= 0:
        return False
    src_ratio = ow / float(oh)
    dst_ratio = target_w / float(target_h)
    diff = abs(src_ratio - dst_ratio) / max(src_ratio, dst_ratio)
    return diff > float(tolerance)


def pick_outpaint_image_model(comfy_models: list[dict], preferred_model: str = "") -> tuple[str, str]:
    """余白補完に使える導入済み画像モデル (model_name, family) を自動選択する"""
    usable = [
        m for m in (comfy_models or [])
        if not m.get("is_video_model")
        and not is_video_family(m.get("family", ""))
        and not (m.get("missing_parts") or [])
    ]
    if not usable:
        return "", ""

    pref = (preferred_model or "").strip()
    if pref:
        for m in usable:
            if m.get("name") == pref:
                return m["name"], m.get("family", detect_family(m["name"]))

    # 通常画像生成モデル（インペイントマスクが確実に効く系統）を優先
    priority = ("ANIMA", "SDXL", "FLUX", "QWEN", "ZIMAGE", "LUMINA2", "KREA2", "SD3", "SD1.5", "KONTEXT", "QWEN_EDIT")
    for fam in priority:
        for m in usable:
            if (m.get("family") or "").upper() == fam:
                return m["name"], fam
    first = usable[0]
    return first["name"], first.get("family", detect_family(first["name"]))


def _build_outpaint_canvas_and_mask(orig_img: Image.Image, target_w: int, target_h: int) -> dict:
    """
    元絵を縦横比維持で中央配置し、足りない余白を「端ピクセル延長＋ぼかし」で仮埋めしたキャンバスと、
    余白だけを描き足すマスク（元絵保護用マスク含む）を作成する。
    """
    ow, oh = orig_img.size
    scale = min(target_w / float(ow), target_h / float(oh))
    fit_w = max(16, min(target_w, int(round(ow * scale))))
    fit_h = max(16, min(target_h, int(round(oh * scale))))
    fit_img = orig_img.resize((fit_w, fit_h), Image.LANCZOS)

    px = (target_w - fit_w) // 2
    py = (target_h - fit_h) // 2

    # 余白下地：元絵の端の1〜8px帯を引き伸ばしてぼかし、色味と明るさを自然に繋ぐ
    canvas = fit_img.resize((target_w, target_h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(radius=24))
    if px > 0:
        strip_w = max(2, min(8, fit_w // 12))
        left_strip = fit_img.crop((0, 0, strip_w, fit_h)).resize((px, target_h), Image.BILINEAR)
        right_strip = fit_img.crop((fit_w - strip_w, 0, fit_w, fit_h)).resize((target_w - (px + fit_w), target_h), Image.BILINEAR)
        canvas.paste(left_strip, (0, 0))
        canvas.paste(right_strip, (px + fit_w, 0))
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=14))
    if py > 0:
        strip_h = max(2, min(8, fit_h // 12))
        top_strip = fit_img.crop((0, 0, fit_w, strip_h)).resize((target_w, py), Image.BILINEAR)
        bot_strip = fit_img.crop((0, fit_h - strip_h, fit_w, fit_h)).resize((target_w, target_h - (py + fit_h)), Image.BILINEAR)
        canvas.paste(top_strip, (0, 0))
        canvas.paste(bot_strip, (0, py + fit_h))
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=14))

    canvas.paste(fit_img, (px, py))

    # インペイント用マスク（白=描き足す余白、黒=元絵を保護）
    # 継ぎ目を消すため元絵の内側へわずかに重ねてフェザーする
    overlap = max(6, min(18, int(min(fit_w, fit_h) * 0.025)))
    inpaint_mask = Image.new("L", (target_w, target_h), 255)
    draw_m = ImageDraw.Draw(inpaint_mask)
    ix1 = px + (overlap if px > 0 else 0)
    iy1 = py + (overlap if py > 0 else 0)
    ix2 = px + fit_w - (overlap if (px + fit_w) < target_w else 0)
    iy2 = py + fit_h - (overlap if (py + fit_h) < target_h else 0)
    if ix2 > ix1 and iy2 > iy1:
        draw_m.rectangle([ix1, iy1, ix2, iy2], fill=0)
    inpaint_mask = inpaint_mask.filter(ImageFilter.GaussianBlur(radius=max(4, overlap // 2)))

    # 最終仕上げ用の元絵保護マスク（白=元絵を100%そのまま保持、黒=AI補完された余白を採用）
    keep_mask = Image.new("L", (target_w, target_h), 0)
    draw_k = ImageDraw.Draw(keep_mask)
    feather = max(3, min(10, overlap // 2))
    kx1 = px + (feather if px > 0 else 0)
    ky1 = py + (feather if py > 0 else 0)
    kx2 = px + fit_w - (feather if (px + fit_w) < target_w else 0)
    ky2 = py + fit_h - (feather if (py + fit_h) < target_h else 0)
    if kx2 > kx1 and ky2 > ky1:
        draw_k.rectangle([kx1, ky1, kx2, ky2], fill=255)
    keep_mask = keep_mask.filter(ImageFilter.GaussianBlur(radius=max(2, feather // 2)))

    return {
        "canvas": canvas,
        "fit_img": fit_img,
        "px": px,
        "py": py,
        "inpaint_mask": inpaint_mask,
        "keep_mask": keep_mask,
    }


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def outpaint_frame_to_aspect(
    base_url: str,
    model_name: str,
    prompt: str,
    target_w: int,
    target_h: int,
    tmp_dir: str,
    image_data_url: str = "",
    image_path: str = "",
    vram_gb: float = 0.0,
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """
    元絵を引き伸ばさず、目標アスペクト比 (target_w x target_h) の足りない余白だけを
    AI インペイントで補完した開始フレームを作成する（元絵の領域は元のピクセルを完全維持）。
    """
    if _is_cancelled(cancel_event):
        return _cancelled_result()

    orig_img = _open_image_any(image_data_url=image_data_url, image_path=image_path)
    if orig_img is None:
        return {"ok": False, "error": "開始フレーム画像を読み込めませんでした。"}

    os.makedirs(tmp_dir, exist_ok=True)
    # 補完は高品質に行うため、長辺が最低 1024px 程度になる作業解像度でインペイントし、最後に target_w x target_h へ整える
    work_scale = max(1.0, 1024.0 / float(max(target_w, target_h)))
    work_w = round_dim(int(round(target_w * work_scale)), step=16, max_val=1536)
    work_h = round_dim(int(round(target_h * work_scale)), step=16, max_val=1536)

    prep = _build_outpaint_canvas_and_mask(orig_img, work_w, work_h)
    canvas_url = _pil_to_data_url(prep["canvas"])
    mask_url = _pil_to_data_url(prep["inpaint_mask"])

    final_img = None
    used_ai = False
    if model_name:
        res = generate_image(
            base_url=base_url,
            model_name=model_name,
            prompt=prompt,
            width=work_w,
            height=work_h,
            outputs_dir=tmp_dir,
            vram_gb=vram_gb,
            init_image_data_url=canvas_url,
            mask_data_url=mask_url,
            denoise=0.92,
            auto_masked=False,
            hires_fix=False,
            erase_masked_bg=False,
            crop_stitch=False,
            composite_mode="",
            real_anime_fusion=False,
            on_progress=on_progress,
            cancel_event=cancel_event,
            auto_save=False,
        )
        # 動画モデルへ VRAM を譲るため即解放
        free_memory(base_url)

        if _is_cancelled(cancel_event) or res.get("cancelled"):
            return _cancelled_result()

        if res.get("ok") and res.get("image_data_url"):
            try:
                gen_img = Image.open(io.BytesIO(_decode_data_url(res["image_data_url"]))).convert("RGB")
                if gen_img.size != (work_w, work_h):
                    gen_img = gen_img.resize((work_w, work_h), Image.LANCZOS)
                # 元絵部分は元のピクセルをそのまま保護合成（1ピクセルも改変・歪みさせない）
                final_img = Image.composite(prep["canvas"], gen_img, prep["keep_mask"])
                used_ai = True
            except Exception:
                final_img = None

    if final_img is None:
        # 万一画像モデル未導入・補完失敗時は端ぼかし拡張キャンバスを安全フォールバックとして使用（引き伸ばしは絶対しない）
        final_img = prep["canvas"]

    if final_img.size != (target_w, target_h):
        final_img = final_img.resize((target_w, target_h), Image.LANCZOS)

    out_png = os.path.join(tmp_dir, f"lcs_outpaint_{int(time.time())}_{random.randint(100, 999)}.png")
    final_img.save(out_png, format="PNG")
    return {
        "ok": True,
        "used_ai": used_ai,
        "model_used": model_name if used_ai else "",
        "frame_path": out_png,
        "image_data_url": _pil_to_data_url(final_img),
        "width": target_w,
        "height": target_h,
    }


# ===== 動画生成（MiniMax H3 自己適応自動配線）＆ 後処理 =====
def normalize_video_frames(frames: int) -> int:
    """MiniMax H3 のフレーム制約 (17k + 5 @ 24fps) へ近い値に丸める"""
    try:
        n = int(frames)
    except Exception:
        n = 124
    n = max(22, min(362, n))
    k = max(1, round((n - 5) / 17.0))
    return min(362, 17 * k + 5)


def normalize_video_dim_safe(val: int) -> int:
    """32の倍数へ丸め（384〜1920）"""
    try:
        n = int(val)
    except Exception:
        n = 480
    n = max(384, min(1920, n))
    return max(384, round(n / 32.0) * 32)


def _upload_image_file_to_comfy(base_url: str, image_path: str) -> str:
    fname = f"lcs_vid_start_{int(time.time())}_{random.randint(1000, 9999)}.png"
    with open(image_path, "rb") as f:
        res = requests.post(
            f"{base_url.rstrip('/')}/upload/image",
            files={"image": (fname, f.read(), "image/png")},
            data={"overwrite": "true", "type": "input"},
            timeout=30,
        )
    res.raise_for_status()
    return res.json().get("name", fname)


def _find_video_output(entry: dict) -> dict | None:
    outputs = entry.get("outputs", {}) or {}
    for node_out in outputs.values():
        for key in ("videos", "video", "gifs", "images"):
            items = node_out.get(key) or []
            if isinstance(items, dict):
                items = [items]
            for item in items:
                fname = str(item.get("filename") or "")
                if fname.lower().endswith((".mp4", ".webm", ".mov", ".mkv")):
                    return item
    return None


def _resolve_minimax_h3_parts(base_url: str) -> tuple[str, str, str]:
    """ローカルと ComfyUI 認識済みリストの両方から MiniMax H3 の頭脳・映像VAE・音声VAEを自動解決する"""
    parts = resolve_installed_parts("MINIMAX_H3")
    clip_file = parts.get("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "")
    v_vae_file = parts.get("minimax_h3_video_vae_int8_convrot.safetensors", "")
    a_vae_file = parts.get("minimax_h3_audio_vae_fp32.safetensors", "")

    if not clip_file:
        for f in _fetch_model_list(base_url, "text_encoders") + _fetch_model_list(base_url, "clip"):
            fl = f.lower()
            if "minimax" in fl or ("qwen3vl" in fl and "32b" in fl):
                clip_file = f
                break
    if not v_vae_file or not a_vae_file:
        for f in _fetch_model_list(base_url, "vae"):
            fl = f.lower()
            if not v_vae_file and "minimax" in fl and ("video_vae" in fl or "sol_vae" in fl):
                v_vae_file = f
            if not a_vae_file and "minimax" in fl and "audio_vae" in fl:
                a_vae_file = f

    return clip_file, v_vae_file, a_vae_file


def build_minimax_h3_workflow(
    base_url: str,
    model_name: str,
    prompt: str,
    width: int,
    height: int,
    frames: int,
    fps: int = 24,
    steps: int = 20,
    uploaded_start_image: str = "",
    audio_enabled: bool = True,
) -> tuple[dict | None, str]:
    clip_file, v_vae_file, a_vae_file = _resolve_minimax_h3_parts(base_url)
    if not clip_file or not v_vae_file:
        return None, "MiniMax H3 の必要パーツ（Qwen3-VL / 映像VAE）が見つかりません。"

    h3_node_info = _fetch_node_info(base_url, "MiniMaxH3ImageToVideo")
    if not h3_node_info:
        return None, "ComfyUI に MiniMaxH3ImageToVideo ノードがありません。セットアップから ComfyUI を最新版へアップデートしてください。"

    avail_clip_types = _fetch_cliploader_types(base_url)
    clip_type = _pick_clip_type(avail_clip_types, ["minimax", "minimax_h3", "qwen_image"], "minimax") or "minimax"

    w = normalize_video_dim_safe(width)
    h = normalize_video_dim_safe(height)
    f_len = normalize_video_frames(frames)
    safe_steps = max(8, min(40, int(steps)))
    seed = random.randint(1, 2**32 - 1)

    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_file, "type": clip_type}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": v_vae_file}},
    }

    want_audio = bool(audio_enabled and a_vae_file)
    if want_audio:
        wf["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": a_vae_file}}

    h3_keys = _node_input_keys(h3_node_info)
    h3_req_keys = set((h3_node_info.get("input", {}).get("required") or {}).keys())
    h3_inputs = {"width": w, "height": h, "length": f_len}

    if "clip" in h3_keys:
        h3_inputs["clip"] = ["2", 0]
    if "vae" in h3_keys:
        h3_inputs["vae"] = ["3", 0]
    if "audio_vae" in h3_keys and want_audio:
        h3_inputs["audio_vae"] = ["4", 0]

    if "prompt" in h3_keys:
        h3_inputs["prompt"] = prompt
    elif "positive" in h3_keys:
        wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}}
        h3_inputs["positive"] = ["5", 0]

    if "negative" in h3_req_keys:
        wf["5n"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}}
        h3_inputs["negative"] = ["5n", 0]

    if uploaded_start_image:
        wf["6"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_start_image}}
        for img_key in ("first_frame", "start_image", "image"):
            if img_key in h3_keys:
                h3_inputs[img_key] = ["6", 0]
                break

    if "batch_size" in h3_keys:
        h3_inputs["batch_size"] = 1

    wf["7"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": h3_inputs}

    h3_outputs = h3_node_info.get("output") or []
    cond_count = sum(1 for t in h3_outputs if str(t).upper() == "CONDITIONING")
    pos_idx = _find_output_index(h3_node_info, "CONDITIONING", 0, occurrence=0)
    neg_idx = _find_output_index(h3_node_info, "CONDITIONING", 1, occurrence=1) if cond_count >= 2 else None
    latent_idx = _find_output_index(h3_node_info, "LATENT", 1, occurrence=0)

    has_advanced = all(
        _fetch_node_info(base_url, n)
        for n in ("RandomNoise", "BasicGuider", "KSamplerSelect", "BasicScheduler", "SamplerCustomAdvanced")
    )
    sampler_name = _pick_sampler_name(base_url, ["res_multistep", "euler"], "euler")

    if has_advanced:
        wf["70"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
        wf["71"] = {
            "class_type": "BasicGuider",
            "inputs": {"model": ["1", 0], "conditioning": ["7", pos_idx]},
        }
        wf["72"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler_name}}
        wf["73"] = {
            "class_type": "BasicScheduler",
            "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": safe_steps, "denoise": 1.0},
        }
        wf["8"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["70", 0],
                "guider": ["71", 0],
                "sampler": ["72", 0],
                "sigmas": ["73", 0],
                "latent_image": ["7", latent_idx],
            },
        }
        sampled_ref = ["8", 0]
    else:
        if neg_idx is not None:
            neg_ref = ["7", neg_idx]
        else:
            wf["70"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["7", pos_idx]}}
            neg_ref = ["70", 0]
        wf["8"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": safe_steps,
                "cfg": 1.0,
                "sampler_name": sampler_name,
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["7", pos_idx],
                "negative": neg_ref,
                "latent_image": ["7", latent_idx],
            },
        }
        sampled_ref = ["8", 0]

    sep_node_name = ""
    sep_node_info = None
    for cand in ("LTXVSeparateAVLatent", "SeparateAVLatent"):
        info = _fetch_node_info(base_url, cand)
        if info:
            sep_node_name = cand
            sep_node_info = info
            break

    if sep_node_name and sep_node_info:
        sep_keys = _node_input_keys(sep_node_info)
        sep_in_key = "av_latent" if "av_latent" in sep_keys else (next(iter(sep_keys)) if sep_keys else "av_latent")
        wf["85"] = {"class_type": sep_node_name, "inputs": {sep_in_key: sampled_ref}}
        video_latent_ref = ["85", _find_output_index(sep_node_info, "LATENT", 0, occurrence=0)]
        audio_latent_ref = ["85", _find_output_index(sep_node_info, "LATENT", 1, occurrence=1)]
    else:
        video_latent_ref = sampled_ref
        audio_latent_ref = sampled_ref

    wf["9"] = {"class_type": "VAEDecode", "inputs": {"samples": video_latent_ref, "vae": ["3", 0]}}

    create_info = _fetch_node_info(base_url, "CreateVideo")
    create_keys = _node_input_keys(create_info)
    img_in_key = "images" if ("images" in create_keys or not create_keys) else ("frames" if "frames" in create_keys else "images")
    create_inputs = {img_in_key: ["9", 0], "fps": float(fps)}

    audio_dec_info = _fetch_node_info(base_url, "VAEDecodeAudio") if want_audio else None
    if want_audio and audio_dec_info:
        adec_keys = _node_input_keys(audio_dec_info)
        adec_inputs = {"samples": audio_latent_ref}
        if "audio_vae" in adec_keys:
            adec_inputs["audio_vae"] = ["4", 0]
        else:
            adec_inputs["vae"] = ["4", 0]
        wf["10"] = {"class_type": "VAEDecodeAudio", "inputs": adec_inputs}
        if "audio" in create_keys or not create_keys:
            create_inputs["audio"] = ["10", 0]

    wf["11"] = {"class_type": "CreateVideo", "inputs": create_inputs}

    save_info = _fetch_node_info(base_url, "SaveVideo")
    save_keys = _node_input_keys(save_info)
    save_inputs = {"video": ["11", 0], "filename_prefix": "LCS_video"}
    if "format" in save_keys or not save_keys:
        save_inputs["format"] = "auto"
    if "codec" in save_keys or not save_keys:
        save_inputs["codec"] = "auto"
    wf["12"] = {"class_type": "SaveVideo", "inputs": save_inputs}

    return wf, ""


def generate_video(
    base_url: str,
    model_name: str,
    prompt: str,
    width: int,
    height: int,
    frames: int,
    tmp_dir: str,
    fps: int = 24,
    steps: int = 20,
    timeout_sec: int = 1800,
    start_image_data_url: str = "",
    start_image_path: str = "",
    audio_enabled: bool = True,
    vram_gb: float = 0.0,
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    if _is_cancelled(cancel_event):
        return _cancelled_result()

    os.makedirs(tmp_dir, exist_ok=True)
    local = scan_local_models()
    model_info = local["diffusion_models"].get(model_name) or local["checkpoints"].get(model_name)

    missing = get_missing_parts(model_info) if model_info else []
    if missing:
        diag = diagnose_error("missing required parts", model_info, None, vram_gb)
        return {"ok": False, "error": diag["cause"], "diagnosis": diag}

    w_t = normalize_video_dim_safe(width)
    h_t = normalize_video_dim_safe(height)
    f_t = normalize_video_frames(frames)

    uploaded_start = ""
    if start_image_path and os.path.isfile(start_image_path):
        if on_progress:
            on_progress(18, "開始フレームをComfyUIへ送信中…")
        uploaded_start = _upload_image_file_to_comfy(base_url, start_image_path)
    elif start_image_data_url:
        if on_progress:
            on_progress(18, "開始フレームをComfyUIへ送信中…")
        img = Image.open(io.BytesIO(_decode_data_url(start_image_data_url))).convert("RGB")
        # 比率が異なる場合でも引き伸ばさず、端ぼかしフィットで安全にサイズ合わせする
        if needs_aspect_outpaint(w_t, h_t, image_data_url=start_image_data_url):
            img = _build_outpaint_canvas_and_mask(img, w_t, h_t)["canvas"]
        elif img.size != (w_t, h_t):
            img = img.resize((w_t, h_t), Image.LANCZOS)
        uploaded_start = _upload_png_to_comfy(base_url, img, prefix="lcs_vid_i2v")

    wf, wf_err = build_minimax_h3_workflow(
        base_url=base_url,
        model_name=model_name,
        prompt=prompt,
        width=w_t,
        height=h_t,
        frames=f_t,
        fps=fps,
        steps=steps,
        uploaded_start_image=uploaded_start,
        audio_enabled=audio_enabled,
    )
    if not wf:
        diag = diagnose_error(wf_err, model_info, None, vram_gb)
        return {"ok": False, "error": wf_err, "diagnosis": diag}

    client_id = str(uuid.uuid4())
    safe_timeout = max(300, min(7200, int(timeout_sec)))
    deadline = time.time() + safe_timeout
    ws = websocket.create_connection(_to_ws_url(base_url, client_id), timeout=15)
    ws.settimeout(1.0)
    with _active_ws_lock:
        _active_ws_list.append(ws)

    prompt_id = ""
    try:
        res = requests.post(
            f"{base_url.rstrip('/')}/prompt",
            json={"prompt": wf, "client_id": client_id},
            timeout=20,
        )
        if res.status_code >= 400:
            diag = diagnose_error(f"HTTP {res.status_code}: {res.text}", model_info, None, vram_gb)
            return {"ok": False, "error": diag["cause"], "diagnosis": diag}
        data = res.json()
        if data.get("node_errors"):
            diag = diagnose_error(json.dumps(data["node_errors"], ensure_ascii=False), model_info, None, vram_gb)
            return {"ok": False, "error": diag["cause"], "diagnosis": diag}

        prompt_id = data["prompt_id"]
        labels = {
            "1": "MiniMax H3 本体読み込み中…",
            "2": "Qwen3-VL 32B 読み込み中…",
            "3": "映像VAE 読み込み中…",
            "4": "音声VAE 読み込み中…",
            "6": "開始フレームを読み込み中…",
            "7": "プロンプトと開始フレームを動画用データへ変換中…",
            "70": "ノイズシードを準備中…",
            "71": "ガイダンスを準備中…",
            "72": "サンプラーを設定中…",
            "73": "スケジュールを計算中…",
            "8": f"動画・音声を生成中 ({w_t}×{h_t} / {f_t}f)…",
            "85": "映像データと音声データを分離中…",
            "9": "映像フレームをデコード中…",
            "10": "音声トラックをデコード中…",
            "11": "MP4 へ統合中…",
            "12": "MP4 書き出し中…",
        }

        while time.time() < deadline:
            if _is_cancelled(cancel_event):
                return _cancelled_result()
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            except Exception:
                break
            if not isinstance(raw, str):
                continue
            msg = json.loads(raw)
            mtype = msg.get("type")
            mdata = msg.get("data", {})

            if mtype == "execution_interrupted" and (mdata.get("prompt_id") == prompt_id or _is_cancelled(cancel_event)):
                return _cancelled_result()
            elif mtype == "executing" and mdata.get("prompt_id") == prompt_id:
                node = mdata.get("node")
                if node is None:
                    break
                if on_progress:
                    n_str = str(node)
                    pct = 92 if n_str in ("85", "9", "10", "11", "12") else 25
                    on_progress(pct, labels.get(n_str, f"動画ノード {n_str} 実行中…"))
            elif mtype == "progress" and (mdata.get("prompt_id") == prompt_id or not mdata.get("prompt_id")):
                val = int(mdata.get("value", 0))
                mx = max(1, int(mdata.get("max", 1)))
                pct = min(92, int(25 + (val / float(mx)) * 66))
                if on_progress:
                    on_progress(pct, f"動画生成ステップ {val} / {mx} ({int(val * 100 / mx)}%)")
            elif mtype == "execution_error" and mdata.get("prompt_id") == prompt_id:
                raw_err = f"{mdata.get('node_type', '')}: {mdata.get('exception_message', '')}"
                diag = diagnose_error(raw_err, model_info, None, vram_gb)
                return {"ok": False, "error": diag["cause"], "diagnosis": diag}
    finally:
        with _active_ws_lock:
            if ws in _active_ws_list:
                _active_ws_list.remove(ws)
        try:
            ws.close()
        except Exception:
            pass

    entry = {}
    while time.time() < deadline:
        if _is_cancelled(cancel_event):
            return _cancelled_result()
        try:
            hist = requests.get(f"{base_url.rstrip('/')}/history/{prompt_id}", timeout=10).json()
            entry = hist.get(prompt_id, {})
            if entry:
                break
        except Exception:
            pass
        time.sleep(2.0)

    if not entry:
        return {
            "ok": False,
            "error": f"動画生成がタイムアウト（{int(safe_timeout / 60)}分）しました。設定からタイムアウト時間を延ばすか、解像度・尺を下げてお試しください。",
        }

    if entry.get("status", {}).get("status_str") == "error":
        diag = diagnose_error(_extract_raw_error(entry), model_info, None, vram_gb)
        return {"ok": False, "error": diag["cause"], "diagnosis": diag}

    vid_item = _find_video_output(entry)
    if not vid_item:
        return {"ok": False, "error": "ComfyUI から動画ファイル (.mp4) が返されませんでした。"}

    params = {
        "filename": vid_item["filename"],
        "subfolder": vid_item.get("subfolder", ""),
        "type": vid_item.get("type", "output"),
    }
    if on_progress:
        on_progress(96, "動画ファイルを一時保存中…")
    video_bytes = requests.get(f"{base_url.rstrip('/')}/view", params=params, timeout=120).content
    local_mp4 = os.path.join(tmp_dir, f"lcs_vid_{int(time.time())}_{random.randint(100, 999)}.mp4")
    with open(local_mp4, "wb") as f:
        f.write(video_bytes)

    free_memory(base_url)

    query_str = urlencode(params)
    if on_progress:
        on_progress(100, "動画生成完了")
    return {
        "ok": True,
        "video_path": local_mp4,
        "view_url": f"{base_url.rstrip('/')}/view?{query_str}",
        "filename": vid_item["filename"],
        "width": w_t,
        "height": h_t,
        "frames": f_t,
        "fps": fps,
        "mode": "i2v" if uploaded_start else "t2v",
    }


def _calc_postprocess_dims(
    src_w: int,
    src_h: int,
    res_mode: str,
    scale: int,
    target_width: int,
    target_height: int,
) -> tuple[int, int]:
    """元動画のアスペクト比を保ちつつ目標解像度（偶数）を計算する。リサイズ不要なら (0, 0) を返す。"""
    def _even(v: int) -> int:
        v = max(256, min(4096, int(round(v))))
        return v - (v % 2)

    mode = (res_mode or "scale").strip().lower()
    if mode == "keep" or (mode == "scale" and int(scale) <= 1):
        return 0, 0

    if mode == "custom":
        cw = int(target_width or 0)
        ch = int(target_height or 0)
        if cw > 0 and ch > 0:
            return _even(cw), _even(ch)
        if cw > 0 and src_w > 0 and src_h > 0:
            return _even(cw), _even(cw * src_h / float(src_w))
        if ch > 0 and src_w > 0 and src_h > 0:
            return _even(ch * src_w / float(src_h)), _even(ch)
        return 0, 0

    long_presets = {"720p": 1280, "1080p": 1920, "1440p": 2560, "2160p": 3840}
    if mode in long_presets and src_w > 0 and src_h > 0:
        long_target = long_presets[mode]
        if src_w >= src_h:
            ow = long_target
            oh = long_target * src_h / float(src_w)
        else:
            oh = long_target
            ow = long_target * src_w / float(src_h)
        return _even(ow), _even(oh)

    if int(scale) >= 2 and src_w > 0 and src_h > 0:
        s = int(scale)
        return _even(src_w * s), _even(src_h * s)

    return 0, 0


def postprocess_video_ffmpeg(
    input_mp4: str,
    output_mp4: str,
    scale: int = 2,
    target_fps: int = 0,
    style: str = "anime",
    res_mode: str = "scale",
    target_width: int = 0,
    target_height: int = 0,
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """
    動画の解像度アップスケール＆フレーム補間（ffmpeg版・自動導入対応）。
    元の音声トラックを維持したまま H.264/AAC で書き出す。
    """
    from video_utils import ensure_ffmpeg, get_video_info

    if _is_cancelled(cancel_event):
        return _cancelled_result()

    if not input_mp4 or not os.path.isfile(input_mp4):
        return {"ok": False, "error": f"入力動画が見つかりません: {input_mp4}"}

    if on_progress:
        on_progress(10, "ffmpeg を確認・準備中…")
    ffmpeg, ff_err = ensure_ffmpeg()
    if not ffmpeg:
        return {"ok": False, "error": ff_err or "ffmpeg の準備に失敗しました。"}

    vinfo = get_video_info(input_mp4)
    src_w = int(vinfo.get("width") or 0)
    src_h = int(vinfo.get("height") or 0)
    out_w, out_h = _calc_postprocess_dims(src_w, src_h, res_mode, scale, target_width, target_height)

    filters = []
    if out_w > 0 and out_h > 0:
        unsharp = "unsharp=5:5:0.5:5:5:0.0" if style == "anime" else "unsharp=5:5:0.35:5:5:0.0"
        filters.append(f"scale={out_w}:{out_h}:flags=lanczos,{unsharp}")
    elif res_mode == "scale" and int(scale) >= 2:
        s = int(scale)
        unsharp = "unsharp=5:5:0.5:5:5:0.0" if style == "anime" else "unsharp=5:5:0.35:5:5:0.0"
        filters.append(f"scale=iw*{s}:ih*{s}:flags=lanczos,{unsharp}")

    if int(target_fps) > 0:
        filters.append(f"minterpolate=fps={int(target_fps)}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")

    if not filters:
        return {"ok": False, "error": "解像度変更またはフレーム補間のいずれかを有効にしてください。"}

    os.makedirs(os.path.dirname(os.path.abspath(output_mp4)), exist_ok=True)
    desc_parts = []
    if out_w > 0 and out_h > 0:
        desc_parts.append(f"{out_w}×{out_h}")
    elif int(scale) >= 2 and res_mode == "scale":
        desc_parts.append(f"{scale}倍")
    if int(target_fps) > 0:
        desc_parts.append(f"{int(target_fps)}fps補間")
    if on_progress:
        on_progress(20, f"変換実行中（{' / '.join(desc_parts) or '高画質化'}）…")

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        input_mp4,
        "-vf",
        ",".join(filters),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        output_mp4,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=0x08000000 if os.name == "nt" else 0,
    )
    deadline = time.time() + 1800
    while proc.poll() is None:
        if _is_cancelled(cancel_event):
            try:
                proc.terminate()
            except Exception:
                pass
            return _cancelled_result()
        if time.time() > deadline:
            try:
                proc.terminate()
            except Exception:
                pass
            return {"ok": False, "error": "高画質化・補間処理がタイムアウトしました。"}
        time.sleep(0.5)

    _, stderr_text = proc.communicate()
    if proc.returncode == 0 and os.path.isfile(output_mp4) and os.path.getsize(output_mp4) > 0:
        if on_progress:
            on_progress(100, "高画質化・補間完了")
        return {"ok": True, "video_path": os.path.abspath(output_mp4)}
    return {"ok": False, "error": f"後処理に失敗しました: {(stderr_text or '')[-300:]}"}
