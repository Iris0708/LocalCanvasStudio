import json
import os
import shutil
import struct

from config import (
    MODELS_DIR,
    DIFFUSION_MODELS_DIR,
    LORAS_DIR,
    TEXT_ENCODERS_DIR,
    VAE_DIR,
    ensure_dirs,
)

FOLDER_MAP = {
    "models": MODELS_DIR,
    "diffusion_models": DIFFUSION_MODELS_DIR,
    "loras": LORAS_DIR,
    "text_encoders": TEXT_ENCODERS_DIR,
    "vae": VAE_DIR,
}

FOLDER_LABEL_JA = {
    "models": "モデルフォルダ (Checkpoint)",
    "diffusion_models": "分離型本体フォルダ (diffusion_models)",
    "loras": "LoRAフォルダ (loras)",
    "text_encoders": "頭脳フォルダ (text_encoders)",
    "vae": "現像フォルダ (vae)",
}

EDIT_FAMILIES = ("KONTEXT", "QWEN_EDIT")
VIDEO_FAMILIES = ("MINIMAX_H3",)

# 各系統で必要な公式追加パーツ（共有パーツは既存ファイルがあれば重複DLしない）
REQUIRED_PARTS_CATALOG = {
    "ANIMA": [
        {
            "folder": "text_encoders",
            "filename": "qwen_3_06b_base.safetensors",
            "match_keywords": ["qwen_3_06b", "qwen3_06b", "qwen3-0.6b"],
            "label": "Anima用 頭脳パーツ (Qwen3 0.6B / 約1.2GB)",
            "url": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors",
        },
        {
            "folder": "vae",
            "filename": "qwen_image_vae.safetensors",
            "match_keywords": ["qwen_image_vae"],
            "label": "Anima / Qwen共通 現像パーツ (Qwen Image VAE / 約254MB)",
            "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors",
        },
    ],
    "KREA2": [
        {
            "folder": "text_encoders",
            "filename": "qwen3vl_4b_fp8_scaled.safetensors",
            "match_keywords": ["qwen3vl", "qwen3_vl"],
            "label": "Krea 2用 頭脳パーツ (Qwen3-VL 4B FP8 / 約5.2GB)",
            "url": "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
        },
        {
            "folder": "vae",
            "filename": "qwen_image_vae.safetensors",
            "match_keywords": ["qwen_image_vae"],
            "label": "Krea 2 / Qwen共通 現像パーツ (Qwen Image VAE / 約254MB)",
            "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors",
        },
    ],
    "FLUX": [
        {
            "folder": "text_encoders",
            "filename": "t5xxl_fp8_e4m3fn.safetensors",
            "match_keywords": ["t5xxl"],
            "label": "FLUX用 頭脳パーツ1 (T5-XXL FP8 / 約4.9GB)",
            "url": "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors",
        },
        {
            "folder": "text_encoders",
            "filename": "clip_l.safetensors",
            "match_keywords": ["clip_l"],
            "label": "FLUX用 頭脳パーツ2 (CLIP-L / 約246MB)",
            "url": "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors",
        },
        {
            "folder": "vae",
            "filename": "ae.safetensors",
            "match_keywords": ["ae.safetensors", "flux_vae"],
            "label": "FLUX共通 現像パーツ (ae.safetensors / 約335MB)",
            "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors",
        },
    ],
    "KONTEXT": [
        {
            "folder": "text_encoders",
            "filename": "t5xxl_fp8_e4m3fn.safetensors",
            "match_keywords": ["t5xxl"],
            "label": "FLUX Kontext用 頭脳パーツ1 (T5-XXL FP8 / 約4.9GB)",
            "url": "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors",
        },
        {
            "folder": "text_encoders",
            "filename": "clip_l.safetensors",
            "match_keywords": ["clip_l"],
            "label": "FLUX Kontext用 頭脳パーツ2 (CLIP-L / 約246MB)",
            "url": "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors",
        },
        {
            "folder": "vae",
            "filename": "ae.safetensors",
            "match_keywords": ["ae.safetensors", "flux_vae"],
            "label": "FLUX Kontext共通 現像パーツ (ae.safetensors / 約335MB)",
            "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors",
        },
    ],
    "ZIMAGE": [
        {
            "folder": "text_encoders",
            "filename": "qwen_3_4b.safetensors",
            "match_keywords": ["qwen_3_4b", "qwen3_4b", "qwen3-4b"],
            "label": "Z-Image用 頭脳パーツ (Qwen3 4B / 約7.5GB)",
            "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors",
        },
        {
            "folder": "vae",
            "filename": "ae.safetensors",
            "match_keywords": ["ae.safetensors", "flux_vae"],
            "label": "Z-Image / FLUX共通 現像パーツ (ae.safetensors / 約335MB)",
            "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors",
        },
    ],
    "QWEN": [
        {
            "folder": "text_encoders",
            "filename": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "match_keywords": ["qwen_2.5_vl", "qwen2.5_vl", "qwen25_vl"],
            "label": "Qwen-Image用 頭脳パーツ (Qwen2.5-VL 7B FP8 / 約9.4GB)",
            "url": "https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        },
        {
            "folder": "vae",
            "filename": "qwen_image_vae.safetensors",
            "match_keywords": ["qwen_image_vae"],
            "label": "Qwen-Image 現像パーツ (Qwen Image VAE / 約254MB)",
            "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors",
        },
    ],
    "QWEN_EDIT": [
        {
            "folder": "text_encoders",
            "filename": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "match_keywords": ["qwen_2.5_vl", "qwen2.5_vl", "qwen25_vl"],
            "label": "Qwen-Image-Edit用 頭脳パーツ (Qwen2.5-VL 7B FP8 / 約9.4GB)",
            "url": "https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        },
        {
            "folder": "vae",
            "filename": "qwen_image_vae.safetensors",
            "match_keywords": ["qwen_image_vae"],
            "label": "Qwen-Image-Edit 現像パーツ (Qwen Image VAE / 約254MB)",
            "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors",
        },
    ],
    "LUMINA2": [
        {
            "folder": "text_encoders",
            "filename": "gemma_2_2b_fp16.safetensors",
            "match_keywords": ["gemma_2_2b", "gemma2_2b"],
            "label": "Lumina 2用 頭脳パーツ (Gemma 2 2B / 約5.2GB)",
            "url": "https://huggingface.co/Comfy-Org/Lumina-Image-2/resolve/main/split_files/text_encoders/gemma_2_2b_fp16.safetensors",
        },
        {
            "folder": "vae",
            "filename": "ae.safetensors",
            "match_keywords": ["ae.safetensors", "flux_vae"],
            "label": "Lumina 2 / FLUX共通 現像パーツ (ae.safetensors / 約335MB)",
            "url": "https://huggingface.co/Comfy-Org/Lumina-Image-2/resolve/main/split_files/vae/ae.safetensors",
        },
    ],
    "SD3": [
        {
            "folder": "text_encoders",
            "filename": "clip_l.safetensors",
            "match_keywords": ["clip_l"],
            "label": "SD3.5用 頭脳パーツ1 (CLIP-L / 約246MB)",
            "url": "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors",
        },
        {
            "folder": "text_encoders",
            "filename": "clip_g.safetensors",
            "match_keywords": ["clip_g"],
            "label": "SD3.5用 頭脳パーツ2 (CLIP-G / 約1.4GB)",
            "url": "https://huggingface.co/Comfy-Org/stable-diffusion-3.5/resolve/main/text_encoders/clip_g.safetensors",
        },
        {
            "folder": "text_encoders",
            "filename": "t5xxl_fp8_e4m3fn.safetensors",
            "match_keywords": ["t5xxl"],
            "label": "SD3.5用 頭脳パーツ3 (T5-XXL FP8 / 約4.9GB)",
            "url": "https://huggingface.co/Comfy-Org/stable-diffusion-3.5/resolve/main/text_encoders/t5xxl_fp8_e4m3fn.safetensors",
        },
    ],
    "MINIMAX_H3": [
        {
            "folder": "text_encoders",
            "filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "match_keywords": ["qwen3vl_32b_minimax", "minimax_h3_nvfp4"],
            "label": "MiniMax H3用 頭脳パーツ (Qwen3-VL 32B NVFP4 / 約15.7GB)",
            "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/split_files/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        },
        {
            "folder": "vae",
            "filename": "minimax_h3_video_vae_int8_convrot.safetensors",
            "match_keywords": ["minimax_h3_video_vae"],
            "label": "MiniMax H3用 映像VAE (INT8 / 約2.8GB)",
            "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/split_files/vae/minimax_h3_video_vae_int8_convrot.safetensors",
        },
        {
            "folder": "vae",
            "filename": "minimax_h3_audio_vae_fp32.safetensors",
            "match_keywords": ["minimax_h3_audio_vae"],
            "label": "MiniMax H3用 音声VAE (FP32 / 約605MB)",
            "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/split_files/vae/minimax_h3_audio_vae_fp32.safetensors",
        },
    ],
}

FAMILY_LABEL_JA = {
    "SD1.5": "SD 1.5系",
    "SDXL": "SDXL / Illustrious / Pony系",
    "ANIMA": "Anima系",
    "KREA2": "Krea 2系",
    "FLUX": "FLUX系",
    "KONTEXT": "FLUX.1 Kontext（編集特化）",
    "ZIMAGE": "Z-Image系",
    "QWEN": "Qwen-Image系",
    "QWEN_EDIT": "Qwen-Image-Edit（編集特化）",
    "LUMINA2": "Lumina 2系",
    "SD3": "SD 3 / 3.5系",
    "MINIMAX_H3": "MiniMax H3（動画生成）",
    "AUTO": "汎用・その他",
    "UNKNOWN": "世代不明",
}


def is_edit_family(family: str) -> bool:
    return family in EDIT_FAMILIES


def is_video_family(family: str) -> bool:
    return family in VIDEO_FAMILIES


def _read_safetensors_header(filepath: str) -> tuple[list[str], dict, str]:
    try:
        file_size = os.path.getsize(filepath)
        if file_size < 16:
            return [], {}, "ファイルサイズが小さすぎます（ダウンロード未完了または破損の可能性）"
        with open(filepath, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            if header_len <= 0 or header_len > 100 * 1024 * 1024:
                return [], {}, "safetensorsのヘッダー形式が不正です（ファイル破損の可能性）"
            raw = f.read(header_len)
        header = json.loads(raw.decode("utf-8"))
        meta = header.get("__metadata__", {})
        if not isinstance(meta, dict):
            meta = {}
        keys = [k for k in header.keys() if k != "__metadata__"]
        return keys, meta, ""
    except Exception as e:
        return [], {}, f"ヘッダー読み取り失敗: {e}"


def inspect_safetensors(filepath: str) -> dict:
    filename = os.path.basename(filepath)
    low = filename.lower()
    size_mb = round(os.path.getsize(filepath) / (1024 * 1024), 1) if os.path.exists(filepath) else 0.0
    keys, meta, read_err = _read_safetensors_header(filepath)
    meta_str = json.dumps(meta, ensure_ascii=False).lower()

    if read_err:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "broken",
            "kind_ja": "読み取り不可 / 破損ファイル",
            "family": "UNKNOWN",
            "family_ja": "不明",
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": None,
            "has_clip": False,
            "has_vae": False,
            "description": f"ファイルを解析できませんでした（{read_err}）。ダウンロードが途中で切れていないか確認してください。",
        }

    lora_hits = sum(
        1 for k in keys
        if ("lora_up" in k or "lora_down" in k or "lora_unet" in k or "lora_te" in k
            or ".lora_a." in k.lower() or ".lora_b." in k.lower()
            or "hada_w1" in k or "lokr_w1" in k)
    )
    has_sd_unet = any(k.startswith("model.diffusion_model.") for k in keys)
    has_anima_keys = any("llm_adapter" in k for k in keys) or (
        any("adaln_modulation" in k for k in keys) and any("x_embedder" in k for k in keys)
    )
    has_flux_blocks = any("double_blocks." in k or "single_blocks." in k for k in keys)
    has_sd3_blocks = any("joint_blocks." in k for k in keys)
    has_zimage_keys = any("noise_refiner" in k for k in keys) and any("cap_embedder" in k for k in keys)
    has_lumina_keys = any("cap_embedder" in k for k in keys) and any("layers." in k for k in keys) and not has_zimage_keys
    has_qwen_img_keys = any("img_in." in k for k in keys) and any("txt_in." in k for k in keys) and any("transformer_blocks." in k for k in keys)
    has_transformer_blocks = any("transformer_blocks." in k or "blocks." in k for k in keys)

    has_clip_sdxl = any(k.startswith("conditioner.embedders.") for k in keys)
    has_clip_sd15 = any(k.startswith("cond_stage_model.") for k in keys)
    has_clip_generic = has_clip_sdxl or has_clip_sd15 or any("text_encoders." in k for k in keys)
    has_vae_embedded = any(k.startswith("first_stage_model.") for k in keys)
    has_vae_standalone = (
        any(k.startswith("encoder.down.") or k.startswith("encoder.conv_in") for k in keys)
        and any(k.startswith("decoder.up.") or k.startswith("decoder.conv_in") for k in keys)
    )
    has_te_standalone = (
        any(
            k.startswith("text_model.encoder.")
            or k.startswith("encoder.block.")
            or k.startswith("model.layers.")
            or k.startswith("transformer.h.")
            for k in keys
        )
        and not has_sd_unet
        and not has_flux_blocks
        and not has_sd3_blocks
        and not has_transformer_blocks
        and not has_anima_keys
    )
    has_controlnet = any(k.startswith("control_model.") or k.startswith("input_hint_block.") for k in keys)

    # 0. MiniMax H3 パーツ / 本体判定（ファイル名ベースで優先判定）
    if "minimax_h3" in low or "h3_fl2va" in low:
        if "video_vae" in low or "audio_vae" in low:
            kind_label = "映像VAE (MiniMax H3)" if "video_vae" in low else "音声VAE (MiniMax H3)"
            return {
                "filename": filename,
                "path": filepath,
                "size_mb": size_mb,
                "kind": "vae",
                "kind_ja": kind_label,
                "family": "MINIMAX_H3",
                "family_ja": FAMILY_LABEL_JA["MINIMAX_H3"],
                "is_edit_model": False,
                "is_video_model": False,
                "target_folder": "vae",
                "has_clip": False,
                "has_vae": True,
                "description": f"MiniMax H3 用の{kind_label}（{size_mb} MB）です。動画生成時に自動で読み込まれます。",
            }
        if "qwen3vl" in low or "text_encoder" in low or "nvfp4" in low or has_te_standalone:
            return {
                "filename": filename,
                "path": filepath,
                "size_mb": size_mb,
                "kind": "text_encoder",
                "kind_ja": "頭脳パーツ (MiniMax H3 / Qwen3-VL)",
                "family": "MINIMAX_H3",
                "family_ja": FAMILY_LABEL_JA["MINIMAX_H3"],
                "is_edit_model": False,
                "is_video_model": False,
                "target_folder": "text_encoders",
                "has_clip": True,
                "has_vae": False,
                "description": f"MiniMax H3 用のプロンプト解析パーツ（{size_mb} MB）です。動画生成時に自動で読み込まれます。",
            }
        if lora_hits >= 5 or "lora" in low:
            return {
                "filename": filename,
                "path": filepath,
                "size_mb": size_mb,
                "kind": "lora",
                "kind_ja": "追加パーツ (MiniMax H3 LoRA)",
                "family": "MINIMAX_H3",
                "family_ja": FAMILY_LABEL_JA["MINIMAX_H3"],
                "is_edit_model": False,
                "is_video_model": False,
                "target_folder": "loras",
                "has_clip": False,
                "has_vae": False,
                "description": f"MiniMax H3 向けの追加パーツ（LoRA / {size_mb} MB）です。",
            }
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "🎬 動画生成モデル（MiniMax H3）",
            "family": "MINIMAX_H3",
            "family_ja": FAMILY_LABEL_JA["MINIMAX_H3"],
            "is_edit_model": False,
            "is_video_model": True,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"映像・音声同時生成に対応した MiniMax H3 本体（{size_mb} MB）です。「🎬 動画を作成」モードで使用します。",
        }

    # 1. LoRA 判定
    if lora_hits >= 5 or "ss_network_module" in meta:
        if any("llm_adapter" in k for k in keys) or "anima" in low or "anima" in meta_str:
            fam = "ANIMA"
        elif "kontext" in low or "kontext" in meta_str:
            fam = "KONTEXT"
        elif any("double_blocks" in k for k in keys) or "flux" in low:
            fam = "FLUX"
        elif "krea" in low:
            fam = "KREA2"
        elif "z_image" in low or "z-image" in low or "zimage" in low:
            fam = "ZIMAGE"
        elif "qwen" in low and "edit" in low:
            fam = "QWEN_EDIT"
        elif "qwen" in low:
            fam = "QWEN"
        elif "lumina" in low:
            fam = "LUMINA2"
        elif "sd3" in low:
            fam = "SD3"
        elif any("lora_te2" in k for k in keys) or any(w in low or w in meta_str for w in ("illustrious", "pony", "sdxl", "noob", "xl")):
            fam = "SDXL"
        elif any("lora_te_" in k for k in keys) or "sd15" in low or "v1-5" in low:
            fam = "SD1.5"
        else:
            fam = "UNKNOWN"
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "lora",
            "kind_ja": "追加パーツ (LoRA)",
            "family": fam,
            "family_ja": FAMILY_LABEL_JA.get(fam, fam),
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "loras",
            "has_clip": False,
            "has_vae": False,
            "description": f"{FAMILY_LABEL_JA.get(fam, fam)} 向けの画風・キャラ追加パーツ（LoRA / {size_mb} MB）です。同じ世代の本体モデルと組み合わせて使います。",
        }

    # 2. ControlNet 判定
    if has_controlnet and not has_clip_generic:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "controlnet",
            "kind_ja": "構図固定パーツ (ControlNet)",
            "family": "UNKNOWN",
            "family_ja": "補助パーツ",
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": None,
            "has_clip": False,
            "has_vae": False,
            "description": f"ポーズや線画の構図を固定する ControlNet パーツ（{size_mb} MB）です。現在のLCSでは単体生成には使えません。",
        }

    # 3. VAE 単体判定
    if has_vae_standalone and not has_sd_unet and not has_flux_blocks and not has_sd3_blocks and not has_transformer_blocks and not has_anima_keys:
        fam = "QWEN" if "qwen" in low else ("FLUX" if "ae" == low.replace(".safetensors", "") else "AUTO")
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "vae",
            "kind_ja": "現像パーツ (VAE)",
            "family": fam,
            "family_ja": "現像フィルター",
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "vae",
            "has_clip": False,
            "has_vae": True,
            "description": f"画像の色味や仕上げを行う VAE パーツ（{size_mb} MB）です。パーツ分離型の本体モデルから自動で読み込まれます。",
        }

    # 4. Text Encoder / CLIP 単体判定
    if has_te_standalone:
        if "qwen_3_06b" in low or "qwen3_06b" in low:
            fam = "ANIMA"
        elif "qwen3vl" in low or "qwen3_vl" in low:
            fam = "KREA2"
        elif "qwen_3_4b" in low or "qwen3_4b" in low:
            fam = "ZIMAGE"
        elif "qwen_2.5" in low or "qwen2.5" in low:
            fam = "QWEN"
        elif "gemma_2_2b" in low:
            fam = "LUMINA2"
        elif "t5" in low or "clip_l" in low or "clip_g" in low:
            fam = "FLUX"
        else:
            fam = "AUTO"
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "text_encoder",
            "kind_ja": "頭脳パーツ (CLIP / Text Encoder)",
            "family": fam,
            "family_ja": "プロンプト解析パーツ",
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "text_encoders",
            "has_clip": True,
            "has_vae": False,
            "description": f"文章（プロンプト）を理解するための頭脳パーツ（{size_mb} MB）です。パーツ分離型の本体モデルから自動で読み込まれます。",
        }

    # 5. 編集特化モデル: FLUX.1 Kontext（通常のFLUXより先に判定）
    if "kontext" in low or "kontext" in meta_str:
        if has_clip_generic and has_vae_embedded:
            return {
                "filename": filename,
                "path": filepath,
                "size_mb": size_mb,
                "kind": "checkpoint",
                "kind_ja": "✨ 編集特化モデル（全部入り / FLUX Kontext）",
                "family": "KONTEXT",
                "family_ja": FAMILY_LABEL_JA["KONTEXT"],
                "is_edit_model": True,
                "is_video_model": False,
                "target_folder": "models",
                "has_clip": True,
                "has_vae": True,
                "description": f"対話だけで髪・服・背景を自然に書き換えられる編集特化モデル（{size_mb} MB）です。マスク塗り不要で編集できます。",
            }
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "✨ 編集特化モデル（分離型 / FLUX Kontext）",
            "family": "KONTEXT",
            "family_ja": FAMILY_LABEL_JA["KONTEXT"],
            "is_edit_model": True,
            "is_video_model": False,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"対話だけで髪・服・背景を自然に書き換えられる FLUX.1 Kontext 本体（{size_mb} MB）です。マスク塗り不要で編集できます。",
        }

    # 6. 編集特化モデル: Qwen-Image-Edit（通常のQwen-Imageより先に判定）
    if (
        (has_qwen_img_keys or "qwen" in low or "qwen" in meta_str)
        and ("edit" in low or "qwen-image-edit" in meta_str or "qwen_image_edit" in meta_str)
        and not has_clip_generic
    ):
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "✨ 編集特化モデル（分離型 / Qwen-Image-Edit）",
            "family": "QWEN_EDIT",
            "family_ja": FAMILY_LABEL_JA["QWEN_EDIT"],
            "is_edit_model": True,
            "is_video_model": False,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"対話だけで要素を正確に書き換えられる Qwen-Image-Edit 本体（{size_mb} MB）です。マスク塗り不要で編集できます。",
        }

    # 7. Anima 系判定
    if (
        has_anima_keys
        or any(w in low or w in meta_str for w in ("anima", "novaanime", "nova_anime"))
    ) and not has_clip_generic:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "本体モデル（パーツ分離型 / Anima系）",
            "family": "ANIMA",
            "family_ja": FAMILY_LABEL_JA["ANIMA"],
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"Anima 系のアニメ・イラスト特化モデル本体（{size_mb} MB）です。Qwen3 0.6B と Qwen Image VAE を自動配線して動かします。",
        }

    # 8. Krea 2 判定
    if "krea" in low or "krea-2" in meta_str or "krea2" in meta_str:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "本体モデル（パーツ分離型 / Krea 2）",
            "family": "KREA2",
            "family_ja": FAMILY_LABEL_JA["KREA2"],
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"Krea 2 の画像生成本体（{size_mb} MB）です。頭脳（Qwen3-VL）と現像（VAE）を自動配線して動かします。",
        }

    # 9. Z-Image 判定
    if (has_zimage_keys or any(w in low or w in meta_str for w in ("z_image", "z-image", "zimage"))) and not has_clip_generic:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "本体モデル（パーツ分離型 / Z-Image系）",
            "family": "ZIMAGE",
            "family_ja": FAMILY_LABEL_JA["ZIMAGE"],
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"Z-Image 系の画像生成本体（{size_mb} MB）です。Qwen3 4B と ae.safetensors を自動配線して動かします。",
        }

    # 10. Lumina 2 判定
    if (has_lumina_keys or "lumina" in low or "lumina" in meta_str) and not has_clip_generic:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "本体モデル（パーツ分離型 / Lumina 2系）",
            "family": "LUMINA2",
            "family_ja": FAMILY_LABEL_JA["LUMINA2"],
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"Lumina 2 系の画像生成本体（{size_mb} MB）です。Gemma 2 2B と ae.safetensors を自動配線して動かします。",
        }

    # 11. Qwen-Image 判定
    if (has_qwen_img_keys or any(w in low or w in meta_str for w in ("qwen_image", "qwen-image", "qwenimage"))) and not has_clip_generic:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "本体モデル（パーツ分離型 / Qwen-Image系）",
            "family": "QWEN",
            "family_ja": FAMILY_LABEL_JA["QWEN"],
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"Qwen-Image 系の画像生成本体（{size_mb} MB）です。Qwen2.5-VL 7B と Qwen Image VAE を自動配線して動かします。",
        }

    # 12. FLUX 判定（全部入り vs 分離型）
    if has_flux_blocks or "flux" in low:
        if has_clip_generic and has_vae_embedded:
            return {
                "filename": filename,
                "path": filepath,
                "size_mb": size_mb,
                "kind": "checkpoint",
                "kind_ja": "本体モデル（全部入り / FLUX）",
                "family": "FLUX",
                "family_ja": FAMILY_LABEL_JA["FLUX"],
                "is_edit_model": False,
                "is_video_model": False,
                "target_folder": "models",
                "has_clip": True,
                "has_vae": True,
                "description": f"頭脳とVAEも内蔵された FLUX 全部入りモデル（{size_mb} MB）です。そのまま生成できます。",
            }
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "本体モデル（パーツ分離型 / FLUX）",
            "family": "FLUX",
            "family_ja": FAMILY_LABEL_JA["FLUX"],
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"FLUX の画像生成本体（{size_mb} MB）です。T5 / CLIP-L と ae.safetensors を自動配線して動かします。",
        }

    # 13. SD 3 / 3.5 判定
    if has_sd3_blocks or "sd3" in low:
        if has_clip_generic and has_vae_embedded:
            return {
                "filename": filename,
                "path": filepath,
                "size_mb": size_mb,
                "kind": "checkpoint",
                "kind_ja": "本体モデル（全部入り / SD3.5）",
                "family": "SD3",
                "family_ja": FAMILY_LABEL_JA["SD3"],
                "is_edit_model": False,
                "is_video_model": False,
                "target_folder": "models",
                "has_clip": True,
                "has_vae": True,
                "description": f"全部入りの SD 3 / 3.5 モデル（{size_mb} MB）です。そのまま生成できます。",
            }
        if has_vae_embedded:
            return {
                "filename": filename,
                "path": filepath,
                "size_mb": size_mb,
                "kind": "checkpoint_no_clip",
                "kind_ja": "本体モデル（CLIP別売り / SD3.5）",
                "family": "SD3",
                "family_ja": FAMILY_LABEL_JA["SD3"],
                "is_edit_model": False,
                "is_video_model": False,
                "target_folder": "models",
                "has_clip": False,
                "has_vae": True,
                "description": f"VAE内蔵・CLIP別売り型の SD 3 / 3.5 モデル（{size_mb} MB）です。CLIP-L / CLIP-G / T5 を自動配線して動かします。",
            }
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "本体モデル（パーツ分離型 / SD3.5）",
            "family": "SD3",
            "family_ja": FAMILY_LABEL_JA["SD3"],
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"SD 3 / 3.5 の本体モデル（{size_mb} MB）です。",
        }

    # 14. 通常の全部入り Checkpoint (SDXL / Illustrious / Pony / NoobAI / SD1.5)
    if has_sd_unet and has_clip_generic:
        fam = "SDXL" if has_clip_sdxl else "SD1.5"
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "checkpoint",
            "kind_ja": f"本体モデル（全部入り / {fam}）",
            "family": fam,
            "family_ja": FAMILY_LABEL_JA[fam],
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "models",
            "has_clip": True,
            "has_vae": has_vae_embedded,
            "description": f"{FAMILY_LABEL_JA[fam]} の全部入り本体モデル（{size_mb} MB）です。追加パーツなしでそのまま画像生成できます。",
        }

    # 15. 未分類の分離型モデル
    if has_sd_unet or has_transformer_blocks:
        sample_keys = ", ".join(keys[:4])
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "本体モデル（パーツ分離型・未登録形式）",
            "family": "AUTO",
            "family_ja": "未登録の分離型モデル",
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": has_vae_embedded,
            "description": f"CLIPが含まれていない分離型モデル（{size_mb} MB）ですが、形式を自動特定できませんでした（先頭キー例: {sample_keys}）。",
        }

    # 16. Embedding 等
    if size_mb < 10:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "embedding",
            "kind_ja": "呪文ショートカット (Embedding)",
            "family": "UNKNOWN",
            "family_ja": "補助ファイル",
            "is_edit_model": False,
            "is_video_model": False,
            "target_folder": None,
            "has_clip": False,
            "has_vae": False,
            "description": f"ごく軽量な補助ファイル（{size_mb} MB）です。絵を描く本体モデルではないため単体では生成できません。",
        }

    return {
        "filename": filename,
        "path": filepath,
        "size_mb": size_mb,
        "kind": "unknown",
        "kind_ja": "未判別ファイル",
        "family": "UNKNOWN",
        "family_ja": "不明",
        "is_edit_model": False,
        "is_video_model": False,
        "target_folder": None,
        "has_clip": has_clip_generic,
        "has_vae": has_vae_embedded,
        "description": f"形式を自動判別できなかったファイル（{size_mb} MB）です。配布ページの Base Model や対応手順を確認してください。",
    }


def auto_sort_all() -> list[dict]:
    ensure_dirs()
    moved_logs = []

    for current_key, folder_path in FOLDER_MAP.items():
        if not os.path.isdir(folder_path):
            continue
        for fname in list(os.listdir(folder_path)):
            if not fname.lower().endswith(".safetensors"):
                continue
            src_path = os.path.join(folder_path, fname)
            if not os.path.isfile(src_path):
                continue
            info = inspect_safetensors(src_path)
            target_key = info.get("target_folder")
            if not target_key or target_key == current_key:
                continue

            dst_dir = FOLDER_MAP[target_key]
            os.makedirs(dst_dir, exist_ok=True)
            dst_path = os.path.join(dst_dir, fname)
            if os.path.exists(dst_path):
                continue

            try:
                shutil.move(src_path, dst_path)
                moved_logs.append({
                    "filename": fname,
                    "from": FOLDER_LABEL_JA.get(current_key, current_key),
                    "to": FOLDER_LABEL_JA.get(target_key, target_key),
                    "kind_ja": info["kind_ja"],
                    "family_ja": info["family_ja"],
                    "description": info["description"],
                })
            except Exception:
                pass

    return moved_logs


def import_and_sort_files(filepaths: list[str]) -> list[dict]:
    ensure_dirs()
    results = []
    for src in filepaths:
        if not src or not os.path.isfile(src):
            continue
        info = inspect_safetensors(src)
        target_key = info.get("target_folder") or "models"
        dst_dir = FOLDER_MAP[target_key]
        os.makedirs(dst_dir, exist_ok=True)
        dst_path = os.path.join(dst_dir, os.path.basename(src))
        if os.path.abspath(src) != os.path.abspath(dst_path):
            shutil.copy2(src, dst_path)
        results.append({
            "filename": os.path.basename(src),
            "to": FOLDER_LABEL_JA.get(target_key, target_key),
            "kind_ja": info["kind_ja"],
            "family_ja": info["family_ja"],
            "description": info["description"],
            "missing_parts": get_missing_parts(info),
        })
    return results


def _find_matching_file(folder_key: str, keywords: list[str], exact_name: str) -> str:
    folder_path = FOLDER_MAP.get(folder_key, "")
    if not os.path.isdir(folder_path):
        return ""
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(".safetensors")]
    for f in files:
        if f.lower() == exact_name.lower():
            return f
    for f in files:
        fl = f.lower()
        if any(kw.lower() in fl for kw in keywords):
            return f
    return ""


def get_missing_parts(info: dict) -> list[dict]:
    if not info or info.get("kind") not in ("diffusion_model", "checkpoint_no_clip"):
        return []
    family = info.get("family", "")
    catalog = REQUIRED_PARTS_CATALOG.get(family, [])
    missing = []
    for part in catalog:
        if part["folder"] == "vae" and info.get("has_vae") and family != "MINIMAX_H3":
            continue
        found = _find_matching_file(part["folder"], part["match_keywords"], part["filename"])
        if not found:
            missing.append(dict(part))
    return missing


def resolve_installed_parts(family: str) -> dict:
    resolved = {}
    for part in REQUIRED_PARTS_CATALOG.get(family, []):
        found = _find_matching_file(part["folder"], part["match_keywords"], part["filename"])
        if found:
            resolved[part["filename"]] = found
    return resolved


def scan_local_models() -> dict:
    ensure_dirs()
    out = {"checkpoints": {}, "diffusion_models": {}, "loras": {}, "text_encoders": {}, "vae": {}}
    mapping = [
        ("checkpoints", MODELS_DIR),
        ("diffusion_models", DIFFUSION_MODELS_DIR),
        ("loras", LORAS_DIR),
        ("text_encoders", TEXT_ENCODERS_DIR),
        ("vae", VAE_DIR),
    ]
    for key, folder in mapping:
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(".safetensors"):
                continue
            fpath = os.path.join(folder, fname)
            if os.path.isfile(fpath):
                info = inspect_safetensors(fpath)
                info["missing_parts"] = get_missing_parts(info)
                out[key][fname] = info
    return out


def check_lora_compatibility(model_info: dict | None, lora_info: dict | None) -> str:
    if not model_info or not lora_info:
        return ""
    mf = model_info.get("family", "UNKNOWN")
    lf = lora_info.get("family", "UNKNOWN")
    if mf in ("UNKNOWN", "AUTO") or lf in ("UNKNOWN", "AUTO"):
        return ""
    # Kontext ⇄ FLUX、Qwen-Edit ⇄ Qwen は互換あり
    compat_pairs = {("KONTEXT", "FLUX"), ("FLUX", "KONTEXT"), ("QWEN_EDIT", "QWEN"), ("QWEN", "QWEN_EDIT")}
    if mf != lf and (mf, lf) not in compat_pairs:
        return (
            f"世代が合いません：本体は【{FAMILY_LABEL_JA.get(mf, mf)}】ですが、"
            f"選んだLoRAは【{FAMILY_LABEL_JA.get(lf, lf)}】向けです。"
            f"LoRAを「なし」にするか、同じ世代の本体と組み合わせてください。"
        )
    return ""


def diagnose_error(
    raw_error: str,
    model_info: dict | None = None,
    lora_info: dict | None = None,
    vram_gb: float = 0.0,
) -> dict:
    raw = raw_error or ""
    low = raw.lower()

    if model_info:
        what_text = (
            f"本体: {model_info.get('filename', '')}（{model_info.get('kind_ja', '不明')} / "
            f"{model_info.get('family_ja', '不明')} / {model_info.get('size_mb', 0)} MB）"
        )
    else:
        what_text = "本体モデルが選択されていないか、ファイルを特定できませんでした。"
    if lora_info:
        what_text += (
            f"\nLoRA: {lora_info.get('filename', '')}（{lora_info.get('family_ja', '不明')}向け / "
            f"{lora_info.get('size_mb', 0)} MB）"
        )

    missing_parts = get_missing_parts(model_info) if model_info else []
    cause = "画像生成エンジン（ComfyUI）側で処理エラーが発生しました。"
    missing = "下の「技術エラー原文を見る」を確認してください。"
    action = "まずは LoRA を「なし」にし、サイズを 1024×1024 以下にして再試行してください。"

    if missing_parts:
        cause = f"選んだモデル（{model_info['family_ja']}）はパーツ分離型で、動かすのに必要な頭脳（Text Encoder）や現像（VAE）がまだ入っていません。"
        missing = "\n".join([f"・{p['label']}" for p in missing_parts])
        action = "下の「不足パーツを自動ダウンロード」ボタンを押して取得し、終わったらもう一度送信してください。"

    elif "自動配線" in raw or "未対応" in raw:
        cause = raw
        missing = "このモデル形式に対応した Text Encoder（頭脳）・VAE・専用ワークフロー配線が未登録です。"
        action = "現在のLCSは SD1.5 / SDXL / Illustrious / Pony / Anima / Krea 2 / FLUX / FLUX Kontext / Z-Image / Qwen-Image / Qwen-Image-Edit / Lumina 2 / SD3.5 / MiniMax H3 に自動対応しています。"

    elif "out of memory" in low or "cuda error: out of memory" in low or "allocation on device" in low:
        cause = "グラフィックボードのメモリ（VRAM）が足りなくなって停止しました。"
        if model_info and model_info.get("family") == "MINIMAX_H3":
            missing = f"このPCのVRAMは {vram_gb}GB ですが、MiniMax H3 の動画生成は解像度・フレーム数によって VRAM を大きく消費します。"
            action = "① 解像度を 864×480 以下・尺を 5秒（124フレーム）以下にする ② 他の重いアプリを閉じる ③ システムRAM / ページファイルに余裕があるか確認して再試行してください。"
        elif model_info and model_info.get("family") in ("KREA2", "QWEN", "QWEN_EDIT", "KONTEXT") and vram_gb and vram_gb <= 18:
            missing = f"このPCのVRAMは {vram_gb}GB ですが、{model_info['family_ja']} は本体＋頭脳で 16〜20GB 近く消費するため容量オーバーしやすいです。"
            action = "① 画像サイズを 1024×1024 以下に下げる ② FP8 量子化版を使う ③ それでも厳しければ Anima 系（約5GB）や SDXL / Illustrious / Pony 系（約6.5GB）を使うと快適です。"
        else:
            missing = f"現在のVRAM容量（約 {vram_gb}GB）に対して、モデル＋画像サイズが大きすぎます。"
            action = "① 設定のメモリ運用モードを「バトンタッチ方式」にする ② 解像度を 1024×1024 以下に下げる ③ 他の重いアプリを閉じて再試行してください。"

    elif "minimaxh3" in low or "createvideo" in low or "savevideo" in low or "vaedecodeaudio" in low:
        cause = "裏で動いている ComfyUI が、MiniMax H3 動画生成用の最新ノードに対応していません。"
        missing = "最新版の ComfyUI 本体（MiniMax H3 ネイティブ対応版）が必要です。"
        action = "左上のランプ →「ComfyUIを自動導入」で最新版へ更新してから、もう一度お試しください。"

    elif "could not detect model type" in low:
        cause = "「本体モデル」として読み込もうとしたファイルが、本体ではない形式でした。"
        missing = "絵を描くための本体モデル（Checkpoint または対応する分離型本体）が足りません。"
        action = "「再読込」を押して自動仕分けを実行し、本体モデルを選択してください。"

    elif "clip input is invalid" in low or "does not contain a valid clip" in low:
        cause = "このモデルファイルの中に文章を理解する部品（CLIP / Text Encoder）が含まれていません。"
        missing = "対応する頭脳パーツ（Text Encoder）と現像パーツ（VAE）、または全部入り本体モデル（Checkpoint）が不足しています。"
        action = "「再読込」→「エンジン再起動」を試してください。"

    elif ("mat1 and mat2" in low or "size mismatch" in low or "shape" in low) and lora_info:
        cause = "本体モデルと選んだ LoRA の世代（規格）が合っていないため、計算エラーになりました。"
        missing = f"本体（{model_info.get('family_ja', '不明') if model_info else '不明'}）と同じ世代に対応した LoRA が必要です。"
        action = "下の LoRA を「LoRA: なし」に戻して生成できるか試してください。"

    elif "value not in list" in low and ("ckpt_name" in low or "unet_name" in low or "clip_name" in low or "vae_name" in low or "lora_name" in low):
        cause = "新しく追加・ダウンロード・仕分けしたファイルを、裏側の ComfyUI がまだ認識できていません。"
        missing = "ComfyUI のモデル一覧の再読み込み（再起動）が必要です。"
        action = "左上のランプ →「エンジン再起動」を押して数秒待ってから、もう一度送信してください。"

    elif "referencelatent" in low or "textencodeqwenimageedit" in low or ("cliploader" in low and ("not in list" in low or "対応していません" in raw)):
        cause = "裏で動いている ComfyUI が、この編集特化モデル（Kontext / Qwen-Image-Edit）用の最新ノードにまだ対応していません。"
        missing = "最新版の ComfyUI 本体が必要です。"
        action = "左上のランプ →「ComfyUIを自動導入」で最新版へ更新してから、もう一度お試しください。"

    elif "int8" in low or "convrot" in low or "quant" in low or "triton" in low:
        cause = "このモデルの特殊な軽量化形式（INT8 / 量子化形式）が、現在の環境の PyTorch / CUDA では動かせませんでした。"
        missing = "通常の FP16 / BF16 / FP8 形式のモデルファイルが必要です。"
        action = "同じモデルでも「FP8」や「FP16（通常版）」と書かれたファイルをご使用ください。"

    return {
        "what": what_text,
        "cause": cause,
        "missing": missing,
        "action": action,
        "raw": raw,
        "missing_parts": missing_parts,
    }
