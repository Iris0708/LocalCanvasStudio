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

# パーツ分離型モデルに必要な公式パーツ定義（認証不要で取得可能なComfy-Org配布元）
REQUIRED_PARTS_CATALOG = {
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
            "label": "Krea 2用 現像パーツ (Qwen Image VAE / 約254MB)",
            "url": "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors",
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
            "label": "FLUX用 現像パーツ (ae.safetensors / 約335MB)",
            "url": "https://huggingface.co/Comfy-Org/HiDream/resolve/main/split_files/vae/ae.safetensors",
        },
    ],
}

FAMILY_LABEL_JA = {
    "SD1.5": "SD 1.5系",
    "SDXL": "SDXL / Illustrious / Pony系",
    "FLUX": "FLUX系",
    "KREA2": "Krea 2系",
    "QWEN": "Qwen Image系",
    "AUTO": "汎用・その他",
    "UNKNOWN": "世代不明",
}


def _read_safetensors_header(filepath: str) -> tuple[list[str], dict, str]:
    """safetensorsの先頭JSONヘッダーだけを高速読み取りする（本体は読まない）"""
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
            "target_folder": None,
            "has_clip": False,
            "has_vae": False,
            "description": f"ファイルを解析できませんでした（{read_err}）。ダウンロードが途中で切れていないか確認してください。",
        }

    # 主要キーの存在チェック
    lora_hits = sum(
        1 for k in keys
        if ("lora_up" in k or "lora_down" in k or "lora_unet" in k or "lora_te" in k
            or ".lora_a." in k.lower() or ".lora_b." in k.lower()
            or "hada_w1" in k or "lokr_w1" in k)
    )
    has_sd_unet = any(k.startswith("model.diffusion_model.") for k in keys)
    has_flux_blocks = any("double_blocks." in k or "single_blocks." in k for k in keys)
    has_transformer_blocks = any("transformer_blocks." in k for k in keys)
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
        and not has_transformer_blocks
    )
    has_controlnet = any(k.startswith("control_model.") or k.startswith("input_hint_block.") for k in keys)

    # 1. LoRA 判定
    if lora_hits >= 5 or "ss_network_module" in meta:
        if any("lora_te2" in k for k in keys) or any(w in low or w in meta_str for w in ("illustrious", "pony", "sdxl", "noob", "anima", "xl")):
            fam = "SDXL"
        elif any("double_blocks" in k for k in keys) or "flux" in low:
            fam = "FLUX"
        elif "krea" in low:
            fam = "KREA2"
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
            "target_folder": "loras",
            "has_clip": False,
            "has_vae": False,
            "description": f"{FAMILY_LABEL_JA.get(fam, fam)} 向けの画風・キャラ追加パーツ（LoRA / {size_mb} MB）です。単体では描けず、同じ世代の本体モデルと組み合わせて使います。",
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
            "target_folder": None,
            "has_clip": False,
            "has_vae": False,
            "description": f"ポーズや線画の構図を固定する ControlNet パーツ（{size_mb} MB）です。現在のLCSでは単体生成には使えません。",
        }

    # 3. VAE 単体判定
    if has_vae_standalone and not has_sd_unet and not has_flux_blocks and not has_transformer_blocks:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "vae",
            "kind_ja": "現像パーツ (VAE)",
            "family": "KREA2" if "qwen" in low else ("FLUX" if "ae" == low.replace(".safetensors", "") else "AUTO"),
            "family_ja": "現像フィルター",
            "target_folder": "vae",
            "has_clip": False,
            "has_vae": True,
            "description": f"画像の色味や仕上げを行う VAE パーツ（{size_mb} MB）です。パーツ分離型の本体モデルから自動で読み込まれます。",
        }

    # 4. Text Encoder / CLIP 単体判定
    if has_te_standalone:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "text_encoder",
            "kind_ja": "頭脳パーツ (CLIP / Text Encoder)",
            "family": "KREA2" if "qwen" in low else ("FLUX" if ("t5" in low or "clip_l" in low) else "AUTO"),
            "family_ja": "プロンプト解析パーツ",
            "target_folder": "text_encoders",
            "has_clip": True,
            "has_vae": False,
            "description": f"文章（プロンプト）を理解するための頭脳パーツ（{size_mb} MB）です。パーツ分離型の本体モデルから自動で読み込まれます。",
        }

    # 5. Krea 2 判定（名前またはメタデータ）
    if "krea" in low or "krea-2" in meta_str or "krea2" in meta_str:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "本体モデル（パーツ分離型 / Krea 2）",
            "family": "KREA2",
            "family_ja": FAMILY_LABEL_JA["KREA2"],
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"Krea 2 の画像生成本体（{size_mb} MB）です。頭脳（Qwen3-VL）と現像（VAE）が別売りなので、不足パーツを自動導入して動かします。",
        }

    # 6. FLUX 判定（全部入り vs 分離型）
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
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"FLUX の画像生成本体（{size_mb} MB）です。頭脳（T5 / CLIP-L）と現像（ae.safetensors）が別売りなので、不足パーツを自動導入して動かします。",
        }

    # 7. 通常の全部入り Checkpoint (SDXL / Illustrious / Pony / SD1.5)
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
            "target_folder": "models",
            "has_clip": True,
            "has_vae": has_vae_embedded,
            "description": f"{FAMILY_LABEL_JA[fam]} の全部入り本体モデル（{size_mb} MB）です。追加パーツなしでそのまま画像生成できます。",
        }

    # 8. CLIP抜きの UNET / Diffusion Model 単体
    if has_sd_unet or has_transformer_blocks:
        fam = "QWEN" if "qwen" in low else "AUTO"
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "diffusion_model",
            "kind_ja": "本体モデル（パーツ分離型・CLIPなし）",
            "family": fam,
            "family_ja": FAMILY_LABEL_JA.get(fam, fam),
            "target_folder": "diffusion_models",
            "has_clip": False,
            "has_vae": False,
            "description": f"CLIP（文章理解パーツ）が含まれていない分離型モデル（{size_mb} MB）です。専用の Text Encoder と VAE が別途必要です。",
        }

    # 9. 軽量な Embedding 等
    if size_mb < 10:
        return {
            "filename": filename,
            "path": filepath,
            "size_mb": size_mb,
            "kind": "embedding",
            "kind_ja": "呪文ショートカット (Embedding)",
            "family": "UNKNOWN",
            "family_ja": "補助ファイル",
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
        "target_folder": None,
        "has_clip": has_clip_generic,
        "has_vae": has_vae_embedded,
        "description": f"形式を自動判別できなかったファイル（{size_mb} MB）です。配布ページの Base Model や対応手順を確認してください。",
    }


def auto_sort_all() -> list[dict]:
    """全モデルフォルダを巡回し、誤った場所にある .safetensors を正しいフォルダへ自動仕分けする"""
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
    """ユーザーが選択した .safetensors を解析して正しいフォルダへ自動配置する"""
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
    """パーツ分離型モデルについて、不足している CLIP / VAE をリストアップする"""
    if not info or info.get("kind") != "diffusion_model":
        return []
    family = info.get("family", "")
    catalog = REQUIRED_PARTS_CATALOG.get(family, [])
    missing = []
    for part in catalog:
        found = _find_matching_file(part["folder"], part["match_keywords"], part["filename"])
        if not found:
            missing.append(dict(part))
    return missing


def resolve_installed_parts(family: str) -> dict:
    """導入済みの追加パーツのファイル名を解決して返す"""
    resolved = {}
    for part in REQUIRED_PARTS_CATALOG.get(family, []):
        found = _find_matching_file(part["folder"], part["match_keywords"], part["filename"])
        if found:
            resolved[part["filename"]] = found
    return resolved


def scan_local_models() -> dict:
    """ローカルの各フォルダにあるモデル情報をまとめて返す"""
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
    """本体とLoRAの世代が違う場合に日本語の警告文を返す（問題なければ空文字）"""
    if not model_info or not lora_info:
        return ""
    mf = model_info.get("family", "UNKNOWN")
    lf = lora_info.get("family", "UNKNOWN")
    if mf in ("UNKNOWN", "AUTO") or lf in ("UNKNOWN", "AUTO"):
        return ""
    if mf != lf:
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
    """エラー内容を解析し、「いま入れたもの／原因／足りないもの／対策」を日本語で返す"""
    low = (raw_error or "").lower()

    # 1. いま選んだものの正体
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
    missing = "下の技術詳細を確認してください。"
    action = "まずは LoRA を「なし」にし、サイズを 1024×1024 以下にして再試行してください。"

    # パターン別診断
    if missing_parts:
        cause = f"選んだモデル（{model_info['family_ja']}）はパーツ分離型で、動かすのに必要な頭脳（CLIP）や現像（VAE）がまだ入っていません。"
        missing = "\n".join([f"・{p['label']}" for p in missing_parts])
        action = "下の「不足パーツを自動ダウンロード」ボタンを押して取得し、終わったらもう一度送信してください。"

    elif "out of memory" in low or "cuda error: out of memory" in low or "allocation on device" in low:
        cause = "グラフィックボードのメモリ（VRAM）が足りなくなって停止しました。"
        if model_info and model_info.get("family") == "KREA2" and vram_gb and vram_gb <= 18:
            missing = f"このPCのVRAMは {vram_gb}GB ですが、Krea 2 の INT8 / BF16 版は本体＋頭脳で 20GB 前後を使うため容量オーバーしやすいです。"
            action = "① 画像サイズを 1024×1024 以下に下げる ② それでも厳しければ SDXL / Illustrious 系の全部入りモデル（約6.5GB）を使うと快適です。"
        else:
            missing = f"現在のVRAM容量（約 {vram_gb}GB）に対して、モデル＋画像サイズが大きすぎます。"
            action = "① 設定のメモリ運用モードを「バトンタッチ方式」にする ② 解像度を 1024×1024 や 768×768 に下げる ③ 他のゲームや重いアプリを閉じて再試行してください。"

    elif "could not detect model type" in low:
        cause = "「本体モデル」として読み込もうとしたファイルが、本体（Checkpoint）ではない形式でした。"
        missing = "絵を描くための本体モデル（Checkpoint：2GB〜6.5GB、または対応する分離型本体）が足りません。"
        action = "「再読込」を押して自動仕分けを実行し、本体モデルを1つ追加してください。"

    elif "clip input is invalid" in low or "does not contain a valid clip" in low:
        cause = "このモデルファイルの中に文章を理解する部品（CLIP / Text Encoder）が含まれていません。"
        missing = "対応する頭脳パーツ（Text Encoder）と現像パーツ（VAE）、または全部入り本体モデル（Checkpoint）が不足しています。"
        action = "「再読込」を押して自動仕分け → 「エンジン再起動」を試してください。それでも出ない形式の場合は、SDXL / Illustrious 系の全部入り Checkpoint をお試しください。"

    elif ("mat1 and mat2" in low or "size mismatch" in low or "shape" in low) and lora_info:
        cause = "本体モデルと選んだ LoRA の世代（規格）が合っていないため、計算エラーになりました。"
        missing = f"本体（{model_info.get('family_ja', '不明') if model_info else '不明'}）と同じ世代に対応した LoRA が必要です。"
        action = "下の LoRA を「LoRA: なし」に戻して生成できるか試してください。"

    elif "value not in list" in low and ("ckpt_name" in low or "unet_name" in low or "clip_name" in low or "vae_name" in low or "lora_name" in low):
        cause = "新しく追加・仕分けしたフォルダやモデルを、裏側の ComfyUI がまだ認識できていません。"
        missing = "ComfyUI のモデル一覧の再読み込み（再起動）が必要です。"
        action = "左上のランプ →「エンジン再起動」を押して数秒待ってから、もう一度送信してください。"

    elif "krea2" in low and ("not in list" in low or "not supported" in low or "cliploader" in low):
        cause = "裏で動いている ComfyUI が、この最新モデル形式（Krea 2）の読み込みオプションにまだ対応していないか、形式が異なります。"
        missing = "Krea 2 に対応した最新版の ComfyUI または対応カスタムノードが必要です。"
        action = "セットアップ画面から ComfyUI を最新版へ入れ直すか、まずは SDXL / Illustrious / FLUX 系のモデルをお試しください。"

    elif "int8" in low or "convrot" in low or "quant" in low or "triton" in low:
        cause = "このモデルの特殊な軽量化形式（INT8 / 量子化形式）が、現在の Windows 環境の PyTorch / CUDA では動かせませんでした。"
        missing = "通常の FP16 / FP8 形式のモデルファイル、または専用ランタイムが必要です。"
        action = "同じモデルでも「FP8」や「FP16（通常版）」と書かれたファイル、または SDXL / Illustrious 系の通常 Checkpoint を使用してください。"

    return {
        "what": what_text,
        "cause": cause,
        "missing": missing,
        "action": action,
        "raw": raw_error,
        "missing_parts": missing_parts,
    }
