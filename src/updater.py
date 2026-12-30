import datetime
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import zipfile
import requests

from config import (
    OUTPUTS_DIR,
    DIFFUSION_MODELS_DIR,
    TEXT_ENCODERS_DIR,
    VAE_DIR,
    ensure_dirs,
)

# ===== リリースごとにここを更新してください =====
APP_VERSION = "1.6.3"
DEFAULT_GITHUB_REPO = "Iris0708/LocalCanvasStudio"

# アプリ内蔵のパッチノート（最新を上に記載）
BUILTIN_PATCH_NOTES = [
    {
        "version": "1.6.3",
        "date": "2026-12-30",
        "title": "I2V自動アスペクト比補完・ffmpeg自動導入・連結リスト編集・高画質化詳細・履歴無制限化・429修正",
        "items": [
            "I2V 動画生成時、元画像と動画のアスペクト比が異なる場合に、元絵を引き伸ばさず足りない余白だけを AI で自動補完（アウトペインティング）してから動画化する機能を追加しました。",
            "「➕ 続きを5秒生成」「動画連結」「高画質化・補間」に必要な ffmpeg をローカル探索＋初回自動ダウンロード対応にし、環境未設定エラーを解消しました。",
            "チャット履歴の保存件数を無制限に変更し、LLMへ渡す参照件数だけを自動で最適化する仕組みにしたことで、長編の動画連結や脚本相談でも会話が消えなくなりました。",
            "動画の連結リストに「📋 リストを確認・編集」ダイアログを追加し、入っている動画のプレビュー確認・順番入れ替え・個別削除ができるようになりました。",
            "動画の「✨ 高画質化・補間」で解像度（1倍 / 2倍 / 720p / フルHD / WQHD / 4K / カスタム）とフレームレート（元FPS / 30 / 48 / 60fps）を細かく設定できるようになりました。",
            "ComfyUI・LCS 本体の更新確認で発生していた GitHub API 制限（429 エラー）を回避し、同期/修復時の結果表示を分かりやすく改善しました。",
        ],
    },
    {
        "version": "1.6.2",
        "date": "2026-12-30",
        "title": "MiniMax H3 自動適応配線・ソフト内でのComfyUI／モデル更新確認＆アップデート",
        "items": [
            "MiniMax H3 動画生成のノード入出力ポート（MiniMaxH3ImageToVideo / LTXVSeparateAVLatent / 音声VAE）を実行時に自動判定する仕組みへ刷新し、配線エラー（IndexError）を解消しました。",
            "セットアップ画面とアップデート画面から、ComfyUI 本体の更新確認とワンクリック自動更新を行えるようになりました（手動でのフォルダ操作やバッチ実行は不要です）。",
            "各モデルパック（FLUX Kontext / Qwen-Image-Edit / MiniMax H3）の更新確認とワンクリック更新に対応しました。",
            "チャット相談の返答からワンクリックで動画作成へ進める「🎬 この流れで動画を作る」ボタンを追加しました。",
        ],
    },
    {
        "version": "1.6.1",
        "date": "2026-12-30",
        "title": "モデルパック404自動回避・パッチノート履歴の別ウィンドウ化",
        "items": [
            "ワンクリックモデルパックのダウンロード時に404エラーが発生した場合、Hugging Face APIから実際のリポジトリ・ファイルパスを自動探索して取得する機能を追加しました。",
            "パッチノート画面のレイアウトを改善し、メイン画面は最新バージョンのみ表示＋更新・閉じるボタンを常時固定しました。",
            "過去のアップデート履歴を「📜 過去の履歴を見る」から別ウィンドウでスクロール閲覧できるようにしました。",
        ],
    },
    {
        "version": "1.6.0",
        "date": "2026-12-30",
        "title": "MiniMax H3 動画生成モード（T2V/I2V）・5秒リレー延長＆連結・高画質化＆補間",
        "items": [
            "MiniMax H3（INT8軽量版）のワンクリック導入パックと「🎬 動画を作成」モード（T2V / I2V・音声同時生成）を追加しました。",
            "カスタム解像度（32の倍数自動補正）と、動画待機タイムアウト時間（5〜120分）の設定に対応しました。",
            "5秒区切りの末尾フレーム自動抽出による「➕ 続きを5秒生成」と、複数クリップを1本にまとめる動画連結機能を追加しました。",
            "生成後の動画を解像度2倍・48fps/60fpsフレーム補間できる「✨ 高画質化・補間」機能を追加しました。",
            "アプリ内自動アップデートを PowerShell 方式へ刷新し、日本語フォルダ環境での安定性を向上しました。",
        ],
    },
    {
        "version": "1.5.1",
        "date": "2026-12-29",
        "title": "画像添付ボタン・操作系の不具合修正",
        "items": [
            "メイン画面の「📎 画像添付」ボタンが反応しない不具合を修正しました。",
            "Ctrl+V 画像貼り付け、部分塗りエディタ、LoRA・LLM・思考レベル切替などの操作系を復旧しました。",
        ],
    },
    {
        "version": "1.5.0",
        "date": "2026-12-28",
        "title": "空間融合モード・編集特化モデルワンクリック導入・キャラ認識強化・自動更新",
        "items": [
            "リアル写真へ二次元キャラを影・寄りかかり・映り込みごと馴染ませる「✨ 空間融合モード」を追加しました（キャラ未選択でイチから生成／登録キャラの2枚参照／仮配置からの空間融合のすべてに対応）。",
            "編集特化モデル（FLUX.1 Kontext / Qwen-Image-Edit 2511）をソフト内からワンクリック導入・自由切替できるようになりました。",
            "選択中キャラクターを画面上（キャラバー）に常時表示し、通常チャットでもLLMがキャラの特徴を把握できるようになりました。",
            "AI背景切り抜きに「🎨 イラスト用 / 📷 実写・写真用」の切替を追加し、導入済み表示のズレを修正しました。",
            "2枚合成に「劣化ゼロの色味・影自動補正合成」と、通常モデル向けの「単色生成→自動切り抜き合成」を追加しました。",
            "生成画像は自動保存せず、「💾 保存」を押した画像だけ保存する方式に変更しました。",
            "GitHub Releases 連携のアプリ内ワンクリックアップデートとパッチノート表示を追加しました。",
        ],
    },
    {
        "version": "1.4.0",
        "date": "2026-12-28",
        "title": "マイキャラ図鑑・2枚合成・AI切り抜きワンクリック導入・途中停止ボタン",
        "items": [
            "処理中に右下ボタンから応答・画像生成を中断できる「■ 停止」ボタンを追加しました。",
            "キャラクターの特徴保存・透過切り抜きができる「👤 キャラ図鑑」と「🖼️ 2枚合成」を追加しました。",
            "高解像度（FHD / WQHD / 4K・最大4096×4096）と2段階仕上げ（Hires.fix）に対応しました。",
        ],
    },
]

# ===== 編集特化モデル ワンクリック導入カタログ =====
EDIT_MODEL_PACKS = {
    "kontext": {
        "id": "kontext",
        "name": "FLUX.1 Kontext (FP8)",
        "family": "KONTEXT",
        "model_filename": "flux1-dev-kontext_fp8_scaled.safetensors",
        "badge": "バランス型・約17GB",
        "description": "16GB VRAMで扱いやすい編集特化モデル。写真へイチからアニメキャラを自然に追加したり、仮配置したキャラに影・寄りかかり・映り込みを足す空間融合が得意です。",
        "files": [
            {
                "label": "FLUX.1 Kontext 本体 (FP8 / 約11.9GB)",
                "filename": "flux1-dev-kontext_fp8_scaled.safetensors",
                "folder": "diffusion_models",
                "url": "https://huggingface.co/Comfy-Org/Flux-1-Kontext-Dev/resolve/main/split_files/diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors",
                "min_bytes": 5_000_000_000,
                "hf_repos": ["Comfy-Org/Flux-1-Kontext-Dev", "Comfy-Org/flux1-kontext-dev_ComfyUI"],
                "hf_search": ["Flux-1-Kontext-Dev", "flux1-dev-kontext"],
                "match_keywords": ["kontext", "fp8"],
            },
            {
                "label": "頭脳パーツ T5-XXL (FP8 / 約4.9GB)",
                "filename": "t5xxl_fp8_e4m3fn.safetensors",
                "folder": "text_encoders",
                "url": "https://huggingface.co/Comfy-Org/stable-diffusion-3.5/resolve/main/text_encoders/t5xxl_fp8_e4m3fn.safetensors",
                "min_bytes": 2_000_000_000,
                "hf_repos": ["comfyanonymous/flux_text_encoders", "Comfy-Org/stable-diffusion-3.5"],
                "hf_search": ["flux_text_encoders"],
                "match_keywords": ["t5xxl", "fp8"],
            },
            {
                "label": "頭脳パーツ CLIP-L (約246MB)",
                "filename": "clip_l.safetensors",
                "folder": "text_encoders",
                "url": "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors",
                "min_bytes": 100_000_000,
                "hf_repos": ["comfyanonymous/flux_text_encoders"],
                "hf_search": ["flux_text_encoders"],
                "match_keywords": ["clip_l"],
            },
            {
                "label": "現像パーツ FLUX VAE (約335MB)",
                "filename": "ae.safetensors",
                "folder": "vae",
                "url": "https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors",
                "min_bytes": 100_000_000,
                "hf_repos": ["Comfy-Org/Lumina_Image_2.0_Repackaged", "Comfy-Org/z_image_turbo"],
                "hf_search": ["Lumina_Image_2.0_Repackaged"],
                "match_keywords": ["ae.safetensors"],
            },
        ],
    },
    "qwen_edit": {
        "id": "qwen_edit",
        "name": "Qwen-Image-Edit 2511 (FP8)",
        "family": "QWEN_EDIT",
        "model_filename": "qwen_image_edit_2511_fp8mixed.safetensors",
        "badge": "2枚同時参照・本命・約30GB",
        "description": "背景写真と登録キャラ画像の2枚をそのまま同時にAIへ見せて融合できる最上位の編集特化モデル。別ポーズ・寄りかかり・水面反射の再現力が高いです（VAEはAnimaと共用）。",
        "files": [
            {
                "label": "Qwen-Image-Edit 2511 本体 (FP8 / 約20.5GB)",
                "filename": "qwen_image_edit_2511_fp8mixed.safetensors",
                "folder": "diffusion_models",
                "url": "https://huggingface.co/Comfy-Org/Qwen-Image-Edit/resolve/main/split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors",
                "min_bytes": 8_000_000_000,
                "hf_repos": ["Comfy-Org/Qwen-Image-Edit", "Comfy-Org/Qwen-Image-Edit_ComfyUI"],
                "hf_search": ["Qwen-Image-Edit"],
                "match_keywords": ["qwen_image_edit", "2511", "fp8"],
            },
            {
                "label": "頭脳パーツ Qwen 2.5 VL 7B (FP8 / 約9.4GB)",
                "filename": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "folder": "text_encoders",
                "url": "https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "min_bytes": 4_000_000_000,
                "hf_repos": ["Comfy-Org/Qwen-Image", "Comfy-Org/Qwen-Image_ComfyUI"],
                "hf_search": ["Qwen-Image"],
                "match_keywords": ["qwen_2.5_vl", "fp8"],
            },
            {
                "label": "現像パーツ Qwen Image VAE (約254MB・Anima共用)",
                "filename": "qwen_image_vae.safetensors",
                "folder": "vae",
                "url": "https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/vae/qwen_image_vae.safetensors",
                "min_bytes": 100_000_000,
                "hf_repos": ["Comfy-Org/Qwen-Image", "Comfy-Org/Qwen-Image_ComfyUI"],
                "hf_search": ["Qwen-Image"],
                "match_keywords": ["qwen_image_vae"],
            },
        ],
    },
}

# ===== 動画生成モデル ワンクリック導入カタログ =====
VIDEO_MODEL_PACKS = {
    "minimax_h3": {
        "id": "minimax_h3",
        "name": "MiniMax H3 (INT8軽量版)",
        "family": "MINIMAX_H3",
        "model_filename": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "badge": "音声同時生成・約42.5GB",
        "description": "T2V / I2V・ステレオ音声・リップシンクに対応した動画生成モデル。まずは5秒(124フレーム)・864×480で動かすのがおすすめです。",
        "files": [
            {
                "label": "MiniMax H3 本体 (INT8 pruned)",
                "filename": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "folder": "diffusion_models",
                "url": "https://huggingface.co/Comfy-Org/MiniMax-H3_ComfyUI/resolve/main/split_files/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "min_bytes": 10_000_000_000,
                "hf_repos": [
                    "Comfy-Org/MiniMax-H3_ComfyUI",
                    "Comfy-Org/MiniMax-H3",
                    "Comfy-Org/MiniMax_H3_ComfyUI",
                    "Comfy-Org/minimax_h3",
                    "MiniMaxAI/MiniMax-H3",
                ],
                "hf_search": ["MiniMax-H3", "minimax_h3", "MiniMax H3"],
                "match_keywords": ["minimax", "h3", "int8"],
            },
            {
                "label": "頭脳パーツ Qwen3-VL 32B (NVFP4 / 約15.7GB)",
                "filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "folder": "text_encoders",
                "url": "https://huggingface.co/Comfy-Org/MiniMax-H3_ComfyUI/resolve/main/split_files/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "min_bytes": 8_000_000_000,
                "hf_repos": [
                    "Comfy-Org/MiniMax-H3_ComfyUI",
                    "Comfy-Org/MiniMax-H3",
                    "Comfy-Org/MiniMax_H3_ComfyUI",
                    "Comfy-Org/minimax_h3",
                    "MiniMaxAI/MiniMax-H3",
                ],
                "hf_search": ["MiniMax-H3", "qwen3vl_32b_minimax", "MiniMax H3"],
                "match_keywords": ["qwen3vl", "minimax"],
            },
            {
                "label": "映像VAE (INT8 / 約2.8GB)",
                "filename": "minimax_h3_video_vae_int8_convrot.safetensors",
                "folder": "vae",
                "url": "https://huggingface.co/Comfy-Org/MiniMax-H3_ComfyUI/resolve/main/split_files/vae/minimax_h3_video_vae_int8_convrot.safetensors",
                "min_bytes": 1_000_000_000,
                "hf_repos": [
                    "Comfy-Org/MiniMax-H3_ComfyUI",
                    "Comfy-Org/MiniMax-H3",
                    "Comfy-Org/MiniMax_H3_ComfyUI",
                    "Comfy-Org/minimax_h3",
                    "MiniMaxAI/MiniMax-H3",
                ],
                "hf_search": ["MiniMax-H3", "minimax_h3_video_vae", "MiniMax H3"],
                "match_keywords": ["minimax", "video_vae"],
            },
            {
                "label": "音声VAE (FP32 / 約605MB)",
                "filename": "minimax_h3_audio_vae_fp32.safetensors",
                "folder": "vae",
                "url": "https://huggingface.co/Comfy-Org/MiniMax-H3_ComfyUI/resolve/main/split_files/vae/minimax_h3_audio_vae_fp32.safetensors",
                "min_bytes": 200_000_000,
                "hf_repos": [
                    "Comfy-Org/MiniMax-H3_ComfyUI",
                    "Comfy-Org/MiniMax-H3",
                    "Comfy-Org/MiniMax_H3_ComfyUI",
                    "Comfy-Org/minimax_h3",
                    "MiniMaxAI/MiniMax-H3",
                ],
                "hf_search": ["MiniMax-H3", "minimax_h3_audio_vae", "MiniMax H3"],
                "match_keywords": ["minimax", "audio_vae"],
            },
        ],
    },
}

EDIT_MODEL_PACKS.update(VIDEO_MODEL_PACKS)

DATA_ROOT = os.path.dirname(OUTPUTS_DIR)
UPDATES_DIR = os.path.join(DATA_ROOT, "updates")
COMFY_ENGINE_DIR = os.path.join(DATA_ROOT, "engines", "comfyui")
LAST_RELEASE_NOTE_PATH = os.path.join(UPDATES_DIR, "last_release_notes.json")
PACK_META_PATH = os.path.join(UPDATES_DIR, "pack_versions.json")

_update_lock = threading.Lock()
_update_state: dict = {
    "checking": False,
    "busy": False,
    "progress": 0,
    "message": "待機中",
    "error": "",
    "has_update": False,
    "current_version": APP_VERSION,
    "latest_version": APP_VERSION,
    "release_name": "",
    "release_notes": "",
    "published_at": "",
    "html_url": "",
    "download_url": "",
    "asset_name": "",
    "asset_size_mb": 0.0,
    "downloaded_path": "",
    "ready_to_apply": False,
    "can_self_update": bool(getattr(sys, "frozen", False) and sys.platform == "win32"),
}

_comfy_upd_lock = threading.Lock()
_comfy_upd_state: dict = {
    "installed": False,
    "checking": False,
    "busy": False,
    "progress": 0,
    "has_update": False,
    "local_commit": "",
    "latest_commit": "",
    "latest_date": "",
    "latest_message": "",
    "message": "未確認（「更新を確認」でチェックできます）",
    "error": "",
    "done": False,
}

_pack_lock = threading.Lock()
_pack_cancel_event = threading.Event()
_pack_dl_state: dict = {
    "busy": False,
    "checking": False,
    "pack_id": "",
    "progress": 0,
    "message": "待機中",
    "error": "",
    "done": False,
    "completed_model": "",
}
_pack_update_cache: dict = {}


def ensure_updates_dir() -> None:
    ensure_dirs()
    os.makedirs(UPDATES_DIR, exist_ok=True)


def _set_state(**kwargs) -> None:
    with _update_lock:
        _update_state.update(kwargs)


def _set_comfy_state(**kwargs) -> None:
    with _comfy_upd_lock:
        _comfy_upd_state.update(kwargs)


def _set_pack_state(**kwargs) -> None:
    with _pack_lock:
        _pack_dl_state.update(kwargs)


def _load_pack_meta() -> dict:
    if not os.path.isfile(PACK_META_PATH):
        return {}
    try:
        with open(PACK_META_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_pack_meta(meta: dict) -> None:
    ensure_updates_dir()
    try:
        with open(PACK_META_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _folder_to_dir(folder: str) -> str:
    return {
        "diffusion_models": DIFFUSION_MODELS_DIR,
        "text_encoders": TEXT_ENCODERS_DIR,
        "vae": VAE_DIR,
    }.get(folder, DIFFUSION_MODELS_DIR)


def _is_pack_file_installed(file_spec: dict) -> bool:
    target_dir = _folder_to_dir(file_spec["folder"])
    fpath = os.path.join(target_dir, file_spec["filename"])
    if not os.path.isfile(fpath):
        return False
    try:
        return os.path.getsize(fpath) >= int(file_spec.get("min_bytes", 1_000_000))
    except Exception:
        return False


def get_edit_packs_status() -> dict:
    """編集特化モデル・動画モデルパックの導入状況・更新有無・ダウンロード進捗を返す"""
    ensure_dirs()
    packs = []
    for pid in ("kontext", "qwen_edit", "minimax_h3"):
        spec = EDIT_MODEL_PACKS[pid]
        missing = []
        installed_cnt = 0
        for fspec in spec["files"]:
            if _is_pack_file_installed(fspec):
                installed_cnt += 1
            else:
                missing.append(fspec["label"])
        upd_info = _pack_update_cache.get(pid) or {}
        packs.append({
            "id": spec["id"],
            "name": spec["name"],
            "family": spec["family"],
            "model_filename": spec["model_filename"],
            "badge": spec["badge"],
            "description": spec["description"],
            "installed": len(missing) == 0,
            "installed_files": installed_cnt,
            "total_files": len(spec["files"]),
            "missing_labels": missing,
            "update_checked": bool(upd_info.get("checked", False)),
            "has_update": bool(upd_info.get("has_update", False)) and len(missing) == 0,
            "update_note": str(upd_info.get("note", "")),
            "checked_at": str(upd_info.get("checked_at", "")),
        })
    with _pack_lock:
        dl = dict(_pack_dl_state)
    return {
        "packs": packs,
        "download": dl,
    }


def cancel_edit_pack_download() -> dict:
    _pack_cancel_event.set()
    with _pack_lock:
        if _pack_dl_state.get("busy"):
            _pack_dl_state["message"] = "ダウンロードを停止しています…"
    return {"ok": True}


def _hf_find_file_in_repo(repo_id: str, filename: str, keywords: list[str], headers: dict) -> str:
    """Hugging Face の単一リポジトリ内から一致する safetensors のダウンロードURLを探す"""
    if not repo_id:
        return ""
    try:
        api_url = f"https://huggingface.co/api/models/{repo_id}"
        res = requests.get(api_url, headers=headers, timeout=10)
        if res.status_code != 200:
            return ""
        data = res.json()
        siblings = data.get("siblings") or []
        target_low = filename.lower()
        kw_list = [k.lower() for k in (keywords or []) if k]

        for s in siblings:
            rf = str(s.get("rfilename") or "")
            if os.path.basename(rf).lower() == target_low:
                quoted = urllib.parse.quote(rf, safe="/")
                return f"https://huggingface.co/{repo_id}/resolve/main/{quoted}"

        if kw_list:
            for s in siblings:
                rf = str(s.get("rfilename") or "")
                low_rf = rf.lower()
                if not low_rf.endswith(".safetensors"):
                    continue
                if all(k in low_rf for k in kw_list):
                    quoted = urllib.parse.quote(rf, safe="/")
                    return f"https://huggingface.co/{repo_id}/resolve/main/{quoted}"
    except Exception:
        pass
    return ""


def _resolve_hf_url_fallback(fspec: dict, headers: dict) -> str:
    """固定URLが404だった場合に Hugging Face API から正しいリポジトリ・パスを自動探索する"""
    filename = fspec.get("filename", "")
    keywords = fspec.get("match_keywords") or []
    checked: set[str] = set()

    for repo in fspec.get("hf_repos") or []:
        if _pack_cancel_event.is_set():
            return ""
        if repo in checked:
            continue
        checked.add(repo)
        found = _hf_find_file_in_repo(repo, filename, keywords, headers)
        if found:
            return found

    queries = list(fspec.get("hf_search") or [])
    stem = os.path.splitext(filename)[0]
    if stem and stem not in queries:
        queries.append(stem)

    discovered_repos: list[str] = []
    for q in queries:
        if _pack_cancel_event.is_set():
            return ""
        try:
            s_url = f"https://huggingface.co/api/models?search={urllib.parse.quote(q)}&limit=20"
            r = requests.get(s_url, headers=headers, timeout=10)
            if r.status_code != 200:
                continue
            items = r.json()
            if not isinstance(items, list):
                continue
            for it in items:
                rid = str(it.get("id") or "").strip()
                if rid and rid not in checked and rid not in discovered_repos:
                    discovered_repos.append(rid)
        except Exception:
            continue

    discovered_repos.sort(
        key=lambda rid: (
            0 if rid.lower().startswith("comfy-org/") else (1 if "minimax" in rid.lower() else 2),
            len(rid),
        )
    )
    for rid in discovered_repos[:12]:
        if _pack_cancel_event.is_set():
            return ""
        checked.add(rid)
        found = _hf_find_file_in_repo(rid, filename, keywords, headers)
        if found:
            return found

    return ""


def _probe_remote_file_meta(fspec: dict, headers: dict, saved_url: str = "") -> dict:
    """Hugging Face 上のファイルサイズと ETag を軽量 HEAD リクエストで調べる"""
    candidates = []
    if saved_url:
        candidates.append(saved_url)
    if fspec.get("url") and fspec["url"] not in candidates:
        candidates.append(fspec["url"])

    for url in candidates:
        try:
            r = requests.head(url, headers=headers, allow_redirects=True, timeout=10)
            if r.status_code == 200:
                return {
                    "ok": True,
                    "url": url,
                    "size": int(r.headers.get("Content-Length") or 0),
                    "etag": str(r.headers.get("X-Linked-Etag") or r.headers.get("ETag") or "").strip('"'),
                }
        except Exception:
            pass

    alt = _resolve_hf_url_fallback(fspec, headers)
    if alt:
        try:
            r = requests.head(alt, headers=headers, allow_redirects=True, timeout=10)
            if r.status_code == 200:
                return {
                    "ok": True,
                    "url": alt,
                    "size": int(r.headers.get("Content-Length") or 0),
                    "etag": str(r.headers.get("X-Linked-Etag") or r.headers.get("ETag") or "").strip('"'),
                }
        except Exception:
            pass

    return {"ok": False, "url": "", "size": 0, "etag": ""}
    def check_model_packs_updates() -> dict:
    """導入済みモデルパックの更新有無を Hugging Face 上の最新ファイルと比較確認する"""
    with _pack_lock:
        if _pack_dl_state.get("busy"):
            return {"ok": False, "error": "モデルをダウンロード中です。完了後に確認してください。", **get_edit_packs_status()}

    _set_pack_state(checking=True, error="", message="各モデルパックの更新を確認中…")
    headers = {"User-Agent": f"LocalCanvasStudio/{APP_VERSION}"}
    meta = _load_pack_meta()
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    try:
        any_update = False
        for pid in ("kontext", "qwen_edit", "minimax_h3"):
            spec = EDIT_MODEL_PACKS[pid]
            all_installed = all(_is_pack_file_installed(f) for f in spec["files"])
            if not all_installed:
                _pack_update_cache[pid] = {
                    "checked": True,
                    "has_update": False,
                    "note": "未導入（ワンクリック導入で最新版を取得できます）",
                    "checked_at": now_str,
                }
                continue

            changed_files = []
            unresolved = 0
            for fspec in spec["files"]:
                fname = fspec["filename"]
                local_path = os.path.join(_folder_to_dir(fspec["folder"]), fname)
                local_size = os.path.getsize(local_path) if os.path.isfile(local_path) else 0
                saved_info = meta.get(fname) or {}
                remote = _probe_remote_file_meta(fspec, headers, saved_info.get("url", ""))
                if not remote.get("ok"):
                    unresolved += 1
                    continue

                remote_size = int(remote.get("size") or 0)
                remote_etag = remote.get("etag") or ""
                saved_etag = str(saved_info.get("etag") or "")

                size_diff = remote_size > 0 and abs(remote_size - local_size) > 1024
                etag_diff = bool(saved_etag and remote_etag and saved_etag != remote_etag)
                if size_diff or etag_diff:
                    changed_files.append(fspec["label"])
                elif remote_etag and not saved_etag:
                    meta[fname] = {
                        "url": remote.get("url") or fspec["url"],
                        "size": local_size,
                        "etag": remote_etag,
                        "updated_at": now_str,
                    }

            if changed_files:
                any_update = True
                _pack_update_cache[pid] = {
                    "checked": True,
                    "has_update": True,
                    "note": f"更新あり（{len(changed_files)}ファイルに新しい版が見つかりました）",
                    "checked_at": now_str,
                }
            elif unresolved == len(spec["files"]):
                _pack_update_cache[pid] = {
                    "checked": True,
                    "has_update": False,
                    "note": "配布元の確認に失敗しました（現在のファイルのまま利用できます）",
                    "checked_at": now_str,
                }
            else:
                _pack_update_cache[pid] = {
                    "checked": True,
                    "has_update": False,
                    "note": "最新です",
                    "checked_at": now_str,
                }

        _save_pack_meta(meta)
        msg = "更新可能なモデルパックが見つかりました！" if any_update else "導入済みのモデルパックはすべて最新です。"
        _set_pack_state(checking=False, message=msg, error="")
        return {"ok": True, "any_update": any_update, **get_edit_packs_status()}
    except Exception as e:
        _set_pack_state(checking=False, error=f"モデル更新確認エラー: {e}", message="確認エラー")
        return {"ok": False, "error": str(e), **get_edit_packs_status()}


def _download_edit_pack_worker(pack_id: str, on_complete=None, force_update: bool = False) -> None:
    spec = EDIT_MODEL_PACKS[pack_id]
    files = spec["files"]
    total_files = len(files)
    headers = {"User-Agent": f"LocalCanvasStudio/{APP_VERSION}"}
    meta = _load_pack_meta()
    tmp_path = ""

    try:
        ensure_dirs()
        for idx, fspec in enumerate(files):
            if _pack_cancel_event.is_set():
                _set_pack_state(busy=False, progress=0, message="ダウンロードを停止しました", error="", done=False)
                return

            target_dir = _folder_to_dir(fspec["folder"])
            os.makedirs(target_dir, exist_ok=True)
            final_path = os.path.join(target_dir, fspec["filename"])
            installed = _is_pack_file_installed(fspec)

            if installed and not force_update:
                pct = int(((idx + 1) / float(total_files)) * 100)
                _set_pack_state(
                    progress=min(99, pct),
                    message=f"({idx + 1}/{total_files}) {fspec['label']} は導入済みのためスキップ",
                )
                continue

            saved_info = meta.get(fspec["filename"]) or {}
            target_url = saved_info.get("url") or fspec["url"]
            if installed and force_update:
                remote = _probe_remote_file_meta(fspec, headers, saved_info.get("url", ""))
                if remote.get("ok"):
                    target_url = remote["url"]
                    local_size = os.path.getsize(final_path)
                    same_size = remote["size"] > 0 and abs(remote["size"] - local_size) <= 1024
                    same_etag = (not saved_info.get("etag")) or (not remote["etag"]) or (saved_info.get("etag") == remote["etag"])
                    if same_size and same_etag:
                        pct = int(((idx + 1) / float(total_files)) * 100)
                        _set_pack_state(
                            progress=min(99, pct),
                            message=f"({idx + 1}/{total_files}) {fspec['label']} は最新のためスキップ",
                        )
                        continue

            tmp_path = final_path + ".part"
            _set_pack_state(
                progress=int((idx / float(total_files)) * 100),
                message=f"({idx + 1}/{total_files}) {fspec['label']} をダウンロード開始…",
            )

            res = requests.get(target_url, headers=headers, stream=True, timeout=(20, 120))
            if res.status_code == 404:
                res.close()
                _set_pack_state(
                    message=f"({idx + 1}/{total_files}) URL変更を検知したため Hugging Face 上の最新パスを自動探索中…",
                )
                alt_url = _resolve_hf_url_fallback(fspec, headers)
                if alt_url:
                    target_url = alt_url
                    _set_pack_state(
                        message=f"({idx + 1}/{total_files}) {fspec['label']} の最新URLを検出、取得開始…",
                    )
                    res = requests.get(target_url, headers=headers, stream=True, timeout=(20, 120))
                else:
                    raise RuntimeError(
                        f"Hugging Face 上で {fspec['filename']} の公開URLが見つかりませんでした (404)。\n"
                        "配布元リポジトリ名が変更されたか、Hugging Face 側でログイン認証が必要になっている可能性があります。\n"
                        "ブラウザで手動ダウンロードした .safetensors を「＋ モデル追加」から選ぶと自動で正しいフォルダへ配置されます。"
                    )

            with res:
                res.raise_for_status()
                total_bytes = int(res.headers.get("Content-Length") or 0)
                etag = str(res.headers.get("X-Linked-Etag") or res.headers.get("ETag") or "").strip('"')
                done_bytes = 0
                last_ui = 0.0
                with open(tmp_path, "wb") as f:
                    for chunk in res.iter_content(chunk_size=1024 * 512):
                        if _pack_cancel_event.is_set():
                            raise InterruptedError("ダウンロードが停止されました。")
                        if not chunk:
                            continue
                        f.write(chunk)
                        done_bytes += len(chunk)
                        now = time.time()
                        if now - last_ui >= 0.35:
                            last_ui = now
                            file_ratio = (done_bytes / float(total_bytes)) if total_bytes > 0 else 0.0
                            overall = int(((idx + file_ratio) / float(total_files)) * 100)
                            done_gb = done_bytes / (1024 ** 3)
                            tot_gb = total_bytes / (1024 ** 3)
                            size_txt = f"{done_gb:.2f} / {tot_gb:.2f} GB" if total_bytes > 0 else f"{done_gb:.2f} GB"
                            _set_pack_state(
                                progress=min(99, max(1, overall)),
                                message=f"({idx + 1}/{total_files}) {fspec['label']} 取得中… {size_txt}",
                            )

            if os.path.getsize(tmp_path) < int(fspec.get("min_bytes", 1_000_000)):
                raise RuntimeError(f"{fspec['filename']} のダウンロードサイズが小さすぎます（途中切断の可能性があります）。")

            if os.path.isfile(final_path):
                try:
                    os.remove(final_path)
                except Exception:
                    pass
            os.replace(tmp_path, final_path)
            tmp_path = ""

            meta[fspec["filename"]] = {
                "url": target_url,
                "size": os.path.getsize(final_path),
                "etag": etag,
                "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            _save_pack_meta(meta)

        _pack_update_cache[pack_id] = {
            "checked": True,
            "has_update": False,
            "note": "最新です",
            "checked_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        action_word = "更新" if force_update else "導入"
        _set_pack_state(
            busy=False,
            progress=100,
            message=f"✅ {spec['name']} の{action_word}が完了しました！（エンジンへ自動反映しています）",
            error="",
            done=True,
            completed_model=spec["model_filename"],
        )
        if on_complete:
            try:
                on_complete(spec["model_filename"])
            except Exception:
                pass
    except InterruptedError:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        _set_pack_state(busy=False, progress=0, message="ダウンロードを停止しました", error="", done=False)
    except Exception as e:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        _set_pack_state(
            busy=False,
            progress=0,
            message="モデルのダウンロードに失敗しました",
            error=f"{e}",
            done=False,
        )


def start_edit_pack_download(pack_id: str, on_complete=None, force_update: bool = False) -> dict:
    pid = (pack_id or "").strip().lower()
    if pid not in EDIT_MODEL_PACKS:
        return {"ok": False, "error": "指定されたモデルパックが見つかりません。"}
    with _pack_lock:
        if _pack_dl_state.get("busy"):
            return {"ok": False, "error": "別のモデルをダウンロード中です。完了または停止してからお試しください。"}
    _pack_cancel_event.clear()
    _set_pack_state(
        busy=True,
        pack_id=pid,
        progress=1,
        message=f"{EDIT_MODEL_PACKS[pid]['name']} の準備中…",
        error="",
        done=False,
        completed_model="",
    )
    t = threading.Thread(target=_download_edit_pack_worker, args=(pid, on_complete, bool(force_update)), daemon=True)
    t.start()
    return {"ok": True, "started": True, "pack_id": pid}


# ===== ComfyUI 本体の更新確認・ワンクリック自動アップデート =====
def _find_comfy_portable_paths() -> tuple[str, str, str, str]:
    """(portable_root, comfy_repo_dir, python_exe, update_py) を返す"""
    candidates = [
        os.path.join(COMFY_ENGINE_DIR, "ComfyUI_windows_portable"),
        COMFY_ENGINE_DIR,
    ]
    for root in candidates:
        repo = os.path.join(root, "ComfyUI")
        py = os.path.join(root, "python_embeded", "python.exe")
        upd = os.path.join(root, "update", "update.py")
        if os.path.isdir(repo) and os.path.isfile(py):
            return root, repo, py, upd
    return "", "", "", ""


def _read_local_git_commit(repo_dir: str) -> str:
    """git.exe を使わずに .git フォルダから現在のコミットハッシュを直接読む"""
    git_dir = os.path.join(repo_dir, ".git")
    head_path = os.path.join(git_dir, "HEAD")
    if not os.path.isfile(head_path):
        return ""
    try:
        with open(head_path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.read().strip()
        if not head.startswith("ref:"):
            return head[:40]
        ref_rel = head.split(":", 1)[1].strip()
        ref_file = os.path.join(git_dir, ref_rel.replace("/", os.sep))
        if os.path.isfile(ref_file):
            with open(ref_file, "r", encoding="utf-8", errors="ignore") as rf:
                return rf.read().strip()[:40]
        packed = os.path.join(git_dir, "packed-refs")
        if os.path.isfile(packed):
            with open(packed, "r", encoding="utf-8", errors="ignore") as pf:
                for line in pf:
                    line = line.strip()
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split(" ", 1)
                    if len(parts) == 2 and parts[1].strip() == ref_rel:
                        return parts[0].strip()[:40]
    except Exception:
        pass
    return ""


def _fetch_comfy_latest_commit_no_api() -> tuple[str, str, str]:
    """
    api.github.com を使わずに ComfyUI 公式の最新コミット (sha, date, title) を取得する。
    429 Too Many Requests を回避するため Git Smart HTTP → Atom フィードの順に試す。
    """
    headers = {"User-Agent": f"git/2.45.0 LocalCanvasStudio/{APP_VERSION}"}
    sha = ""
    date_str = ""
    title_str = ""

    # 1. Git Smart HTTP（最も確実で API レート制限対象外）
    for repo_slug in ("Comfy-Org/ComfyUI", "comfyanonymous/ComfyUI"):
        try:
            url = f"https://github.com/{repo_slug}.git/info/refs?service=git-upload-pack"
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code == 200:
                m = re.search(r"([0-9a-f]{40})\s+refs/heads/master\b", r.text)
                if not m:
                    m = re.search(r"([0-9a-f]{40})\s+HEAD\b", r.text)
                if m:
                    sha = m.group(1)
                    break
        except Exception:
            continue

    # 2. Atom フィード（日付・タイトル補完、および SHA フォールバック）
    try:
        r_atom = requests.get(
            "https://github.com/Comfy-Org/ComfyUI/commits/master.atom",
            headers={"User-Agent": f"LocalCanvasStudio/{APP_VERSION}"},
            timeout=8,
        )
        if r_atom.status_code == 200 and "<entry>" in r_atom.text:
            first_entry = r_atom.text.split("<entry>", 1)[1].split("</entry>", 1)[0]
            if not sha:
                m_sha = re.search(r"/commit/([0-9a-f]{40})", first_entry)
                if m_sha:
                    sha = m_sha.group(1)
            m_dt = re.search(r"<updated>(\d{4}-\d{2}-\d{2})", first_entry)
            if m_dt:
                date_str = m_dt.group(1)
            m_ti = re.search(r"<title[^>]*>(.*?)</title>", first_entry, flags=re.DOTALL)
            if m_ti:
                title_str = re.sub(r"\s+", " ", m_ti.group(1)).strip()[:80]
    except Exception:
        pass

    return sha, date_str, title_str


def get_comfy_update_state() -> dict:
    _, repo, _, _ = _find_comfy_portable_paths()
    local_sha = _read_local_git_commit(repo) if repo else ""
    with _comfy_upd_lock:
        st = dict(_comfy_upd_state)
    st["installed"] = bool(repo)
    if local_sha:
        st["local_commit"] = local_sha[:8]
    return st


def check_comfy_update() -> dict:
    """ローカルの ComfyUI と GitHub 公式最新版の差分を確認する（429 回避対応）"""
    _, repo, _, _ = _find_comfy_portable_paths()
    if not repo:
        _set_comfy_state(
            installed=False,
            checking=False,
            progress=0,
            has_update=False,
            message="ComfyUI がまだ導入されていません。「ComfyUIを自動導入」から導入してください。",
            error="",
        )
        return {"ok": False, "error": "ComfyUI が未導入です。", **get_comfy_update_state()}

    _set_comfy_state(installed=True, checking=True, progress=0, error="", message="ComfyUI の最新版を確認中…")
    local_sha = _read_local_git_commit(repo)

    try:
        latest_sha, latest_date, latest_msg = _fetch_comfy_latest_commit_no_api()

        # 万一上記で取れなかった場合のみ REST API をフォールバック
        if not latest_sha:
            headers = {
                "Accept": "application/vnd.github+json",
                "User-Agent": f"LocalCanvasStudio/{APP_VERSION}",
            }
            res = requests.get("https://api.github.com/repos/Comfy-Org/ComfyUI/commits/master", headers=headers, timeout=10)
            res.raise_for_status()
            data = res.json()
            latest_sha = str(data.get("sha") or "").strip()
            commit_info = data.get("commit") or {}
            latest_date = str((commit_info.get("committer") or {}).get("date") or "")[:10]
            latest_msg = str(commit_info.get("message") or "").splitlines()[0][:80]

        if not latest_sha:
            raise RuntimeError("GitHub から最新コミット情報を取得できませんでした。")

        has_upd = bool(not local_sha or not latest_sha.startswith(local_sha[:8]))
        date_part = f" / {latest_date}" if latest_date else ""
        if has_upd:
            msg = f"新しい ComfyUI が公開されています（現在: {local_sha[:8] or '不明'} → 最新: {latest_sha[:8]}{date_part}）"
        else:
            msg = f"ComfyUI は最新です（{local_sha[:8]}{date_part}）"

        _set_comfy_state(
            installed=True,
            checking=False,
            progress=0,
            has_update=has_upd,
            local_commit=local_sha[:8],
            latest_commit=latest_sha[:8],
            latest_date=latest_date,
            latest_message=latest_msg,
            message=msg,
            error="",
            done=False,
        )
        return {"ok": True, **get_comfy_update_state()}
    except Exception as e:
        _set_comfy_state(
            checking=False,
            progress=0,
            error=f"ComfyUI の更新確認に失敗しました: {e}",
            message="更新確認エラー",
        )
        return {"ok": False, "error": str(e), **get_comfy_update_state()}


def _run_comfy_update_worker(on_before_update=None, on_after_update=None) -> None:
    root, repo, py_exe, upd_py = _find_comfy_portable_paths()
    if not repo or not py_exe:
        _set_comfy_state(busy=False, progress=0, error="ComfyUI のインストール先が見つかりません。", message="更新失敗")
        return

    before_sha = _read_local_git_commit(repo)
    try:
        _set_comfy_state(busy=True, progress=10, message="更新のため裏側の ComfyUI を一時停止しています…", error="", done=False)
        if on_before_update:
            try:
                on_before_update()
            except Exception:
                pass
        time.sleep(1.2)

        if os.path.isfile(upd_py):
            cmd = [py_exe, upd_py, os.path.normpath(repo)]
            cwd = os.path.dirname(upd_py)
        else:
            cmd = ["git", "-C", repo, "pull", "--ff-only"]
            cwd = repo

        _set_comfy_state(progress=25, message="ComfyUI 本体（最新ノード含む）を取得・適用中…")
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=0x08000000 if os.name == "nt" else 0,
        )

        logs: list[str] = []
        pct = 30
        if proc.stdout is not None:
            for line in proc.stdout:
                clean = line.strip()
                if not clean:
                    continue
                logs.append(clean)
                if len(logs) > 40:
                    logs.pop(0)
                pct = min(82, pct + 3)
                _set_comfy_state(progress=pct, message=f"ComfyUI 更新中: {clean[:72]}")

        ret = proc.wait(timeout=300)
        if ret != 0:
            tail = "\n".join(logs[-6:]) if logs else f"終了コード {ret}"
            raise RuntimeError(f"ComfyUI の自動更新に失敗しました。\n{tail}")

        new_sha = _read_local_git_commit(repo)
        _set_comfy_state(progress=88, message="ComfyUI を再起動しています（数秒お待ちください）…", local_commit=new_sha[:8])
        if on_after_update:
            try:
                on_after_update()
            except Exception:
                pass
        time.sleep(2.0)

        if before_sha and new_sha and before_sha[:8] != new_sha[:8]:
            done_msg = f"✅ ComfyUI を最新版へ更新しました（{before_sha[:8]} → {new_sha[:8]}）！"
        else:
            done_msg = f"✅ ComfyUI はすでに最新です（{new_sha[:8] or '最新'} / 同期確認済み）"

        _set_comfy_state(
            busy=False,
            progress=100,
            has_update=False,
            local_commit=new_sha[:8],
            latest_commit=new_sha[:8],
            message=done_msg,
            error="",
            done=True,
        )
    except Exception as e:
        if on_after_update:
            try:
                on_after_update()
            except Exception:
                pass
        _set_comfy_state(
            busy=False,
            progress=0,
            message="ComfyUI の更新に失敗しました",
            error=str(e),
            done=False,
        )


def start_comfy_update(on_before_update=None, on_after_update=None) -> dict:
    _, repo, _, _ = _find_comfy_portable_paths()
    if not repo:
        return {"ok": False, "error": "ComfyUI が未導入のため更新できません。先に「ComfyUIを自動導入」を押してください。"}
    with _comfy_upd_lock:
        if _comfy_upd_state.get("busy"):
            return {"ok": True, "already_running": True}
    _set_comfy_state(busy=True, progress=5, message="ComfyUI のアップデートを開始しています…", error="", done=False)
    threading.Thread(target=_run_comfy_update_worker, args=(on_before_update, on_after_update), daemon=True).start()
    return {"ok": True, "started": True}


# ===== アプリ本体の自動アップデート（GitHub Releases） =====
def get_update_state() -> dict:
    with _update_lock:
        st = dict(_update_state)
    st["current_version"] = APP_VERSION
    st["can_self_update"] = bool(getattr(sys, "frozen", False) and sys.platform == "win32")
    return st


def normalize_repo(repo_str: str) -> str:
    s = (repo_str or "").strip()
    if not s:
        return DEFAULT_GITHUB_REPO.strip()
    m = re.search(r"github\.com/([^/\s]+/[^/\s#?]+)", s, flags=re.IGNORECASE)
    if m:
        s = m.group(1)
    s = s.strip("/")
    if s.endswith(".git"):
        s = s[:-4]
    return s


def parse_version_tuple(ver: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", str(ver or ""))
    if not nums:
        return (0,)
    return tuple(int(n) for n in nums[:4])


def is_newer_version(latest: str, current: str = APP_VERSION) -> bool:
    a = parse_version_tuple(latest)
    b = parse_version_tuple(current)
    max_len = max(len(a), len(b))
    a_pad = a + (0,) * (max_len - len(a))
    b_pad = b + (0,) * (max_len - len(b))
    return a_pad > b_pad


def _pick_release_asset(assets: list[dict]) -> dict | None:
    if not assets:
        return None
    exes = [a for a in assets if str(a.get("name", "")).lower().endswith(".exe")]
    for a in exes:
        if "lcs" in str(a.get("name", "")).lower():
            return a
    if exes:
        return exes[0]

    zips = [a for a in assets if str(a.get("name", "")).lower().endswith(".zip")]
    for a in zips:
        low = str(a.get("name", "")).lower()
        if "lcs" in low or "win" in low:
            return a
    if zips:
        return zips[0]
    return None


def _check_release_via_html_fallback(repo: str) -> dict | None:
    """api.github.com が 403/429 で制限されたとき、通常の releases/latest リダイレクトから最新版を確認する"""
    headers = {"User-Agent": f"LocalCanvasStudio/{APP_VERSION}"}
    try:
        r = requests.get(f"https://github.com/{repo}/releases/latest", headers=headers, allow_redirects=True, timeout=10)
        if r.status_code != 200:
            return None
        m = re.search(r"/releases/tag/([^/?#]+)", r.url)
        if not m:
            return None
        tag = urllib.parse.unquote(m.group(1)).strip()
        latest_ver = tag.lstrip("vV").strip() or APP_VERSION

        dl_url = ""
        asset_name = ""
        asset_size_mb = 0.0
        for cand in ("LCS.exe", f"LCS-v{latest_ver}.exe", f"LCS_{latest_ver}.exe", "LCS.zip"):
            probe = f"https://github.com/{repo}/releases/download/{tag}/{cand}"
            try:
                hr = requests.head(probe, headers=headers, allow_redirects=True, timeout=8)
                if hr.status_code == 200:
                    dl_url = probe
                    asset_name = cand
                    asset_size_mb = round(int(hr.headers.get("Content-Length") or 0) / (1024 * 1024), 1)
                    break
            except Exception:
                continue

        return {
            "latest_ver": latest_ver,
            "rel_name": tag,
            "rel_body": "",
            "html_url": r.url,
            "published_at": "",
            "dl_url": dl_url,
            "asset_name": asset_name,
            "asset_size_mb": asset_size_mb,
        }
    except Exception:
        return None


def check_for_update(repo_str: str = "") -> dict:
    repo = normalize_repo(repo_str)
    if not repo or "/" not in repo:
        _set_state(
            checking=False,
            progress=0,
            error="",
            has_update=False,
            message="アップデート元（GitHubリポジトリ）が未設定です。設定画面で「ユーザー名/リポジトリ名」を指定してください。",
        )
        return {"ok": False, "not_configured": True, "error": "GitHubリポジトリが未設定です。", **get_update_state()}

    _set_state(checking=True, progress=0, error="", message="最新バージョンを確認中…")
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"LocalCanvasStudio/{APP_VERSION}",
    }

    try:
        res = requests.get(api_url, headers=headers, timeout=8)
        if res.status_code in (403, 429):
            fb = _check_release_via_html_fallback(repo)
            if fb:
                latest_ver = fb["latest_ver"]
                has_upd = is_newer_version(latest_ver, APP_VERSION)
                msg = (
                    f"新しいバージョン v{latest_ver} が公開されています！"
                    if has_upd
                    else f"現在のバージョン（v{APP_VERSION}）は最新です。"
                )
                _set_state(
                    checking=False,
                    error="",
                    has_update=has_upd,
                    latest_version=latest_ver,
                    release_name=fb["rel_name"],
                    release_notes=fb["rel_body"],
                    published_at=fb["published_at"],
                    html_url=fb["html_url"],
                    download_url=fb["dl_url"],
                    asset_name=fb["asset_name"],
                    asset_size_mb=fb["asset_size_mb"],
                    message=msg,
                )
                return {"ok": True, **get_update_state()}

        if res.status_code == 404:
            _set_state(
                checking=False,
                has_update=False,
                error="公開リリースが見つかりません（GitHubのReleasesで公開済みか、リポジトリがPublicか確認してください）。",
                message="リリース未公開",
            )
            return {"ok": False, "error": "公開リリースが見つかりません。", **get_update_state()}
        res.raise_for_status()
        data = res.json()

        tag = str(data.get("tag_name") or "").strip()
        latest_ver = tag.lstrip("vV").strip() or APP_VERSION
        rel_name = str(data.get("name") or tag or f"v{latest_ver}").strip()
        rel_body = str(data.get("body") or "").strip()
        html_url = str(data.get("html_url") or f"https://github.com/{repo}/releases").strip()
        published_at = str(data.get("published_at") or "")[:10]

        asset = _pick_release_asset(data.get("assets") or [])
        dl_url = str(asset.get("browser_download_url") or "") if asset else ""
        asset_name = str(asset.get("name") or "") if asset else ""
        asset_size_mb = round(float(asset.get("size", 0)) / (1024 * 1024), 1) if asset else 0.0

        has_upd = is_newer_version(latest_ver, APP_VERSION)
        msg = (
            f"新しいバージョン v{latest_ver} が公開されています！"
            if has_upd
            else f"現在のバージョン（v{APP_VERSION}）は最新です。"
        )
        _set_state(
            checking=False,
            error="",
            has_update=has_upd,
            latest_version=latest_ver,
            release_name=rel_name,
            release_notes=rel_body,
            published_at=published_at,
            html_url=html_url,
            download_url=dl_url,
            asset_name=asset_name,
            asset_size_mb=asset_size_mb,
            message=msg,
        )
        return {"ok": True, **get_update_state()}
    except Exception as e:
        _set_state(
            checking=False,
            error=f"更新確認に失敗しました: {e}",
            message="更新確認エラー",
        )
        return {"ok": False, "error": str(e), **get_update_state()}


def _save_last_release_note(version: str, title: str, body: str, published_at: str) -> None:
    ensure_updates_dir()
    try:
        with open(LAST_RELEASE_NOTE_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {"version": version, "title": title, "body": body, "date": published_at},
                f,
                ensure_ascii=False,
                indent=2,
            )
    except Exception:
        pass


def _load_last_release_note() -> dict | None:
    if not os.path.isfile(LAST_RELEASE_NOTE_PATH):
        return None
    try:
        with open(LAST_RELEASE_NOTE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _download_update_worker(dl_url: str, asset_name: str, latest_ver: str, rel_name: str, rel_body: str, pub_at: str) -> None:
    ensure_updates_dir()
    try:
        _set_state(
            busy=True,
            progress=3,
            message=f"v{latest_ver} ({asset_name}) をダウンロード中…",
            error="",
            ready_to_apply=False,
            downloaded_path="",
        )
        headers = {"User-Agent": f"LocalCanvasStudio/{APP_VERSION}"}
        with requests.get(dl_url, headers=headers, stream=True, timeout=(15, 120)) as res:
            res.raise_for_status()
            total = int(res.headers.get("Content-Length") or 0)
            tmp_download = os.path.join(UPDATES_DIR, f"download_{asset_name}")
            done = 0
            with open(tmp_download, "wb") as f:
                for chunk in res.iter_content(chunk_size=1024 * 128):
                    if not chunk:
                        continue
                    f.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = min(90, max(5, int(done * 88 / total)))
                        done_mb = done / (1024 * 1024)
                        tot_mb = total / (1024 * 1024)
                        _set_state(
                            progress=pct,
                            message=f"ダウンロード中… {done_mb:.1f} / {tot_mb:.1f} MB ({pct}%)",
                        )

        final_exe_path = os.path.join(UPDATES_DIR, "LCS_new.exe")
        if asset_name.lower().endswith(".zip"):
            _set_state(progress=93, message="ZIPアーカイブから実行ファイルを取り出し中…")
            with zipfile.ZipFile(tmp_download, "r") as zf:
                exe_members = [m for m in zf.namelist() if m.lower().endswith(".exe")]
                target_member = next((m for m in exe_members if "lcs" in os.path.basename(m).lower()), None)
                if not target_member and exe_members:
                    target_member = exe_members[0]
                if not target_member:
                    raise RuntimeError("ZIPファイル内に .exe が見つかりませんでした。")
                with zf.open(target_member) as src_f, open(final_exe_path, "wb") as dst_f:
                    while True:
                        buf = src_f.read(1024 * 256)
                        if not buf:
                            break
                        dst_f.write(buf)
            try:
                os.remove(tmp_download)
            except Exception:
                pass
        else:
            if os.path.isfile(final_exe_path):
                try:
                    os.remove(final_exe_path)
                except Exception:
                    pass
            os.replace(tmp_download, final_exe_path)

        if os.path.getsize(final_exe_path) < 1024 * 1024:
            raise RuntimeError("ダウンロードしたファイルサイズが小さすぎます（破損の可能性があります）。")

        _save_last_release_note(latest_ver, rel_name, rel_body, pub_at)
        _set_state(
            busy=False,
            progress=100,
            message=f"v{latest_ver} の準備が完了しました！「再起動してアップデート適用」を押してください。",
            error="",
            downloaded_path=final_exe_path,
            ready_to_apply=True,
        )
    except Exception as e:
        _set_state(
            busy=False,
            progress=0,
            message="ダウンロードに失敗しました",
            error=str(e),
            ready_to_apply=False,
        )


def start_update_download() -> dict:
    st = get_update_state()
    if st.get("busy"):
        return {"ok": True, "already_running": True}
    dl_url = st.get("download_url", "")
    asset_name = st.get("asset_name", "")
    if not dl_url or not asset_name:
        return {
            "ok": False,
            "error": "ダウンロード対象の実行ファイル（.exe / .zip）がリリースに見つかりません。",
        }
    t = threading.Thread(
        target=_download_update_worker,
        args=(
            dl_url,
            asset_name,
            st.get("latest_version", ""),
            st.get("release_name", ""),
            st.get("release_notes", ""),
            st.get("published_at", ""),
        ),
        daemon=True,
    )
    t.start()
    return {"ok": True, "started": True}


def launch_self_update_and_exit(on_before_exit=None) -> dict:
    """
    ダウンロード済みの LCS_new.exe で現在の LCS.exe を安全に置換し、自動再起動する。
    lcs_data フォルダ（モデル・キャラ・設定・エンジン）は一切触らない。
    """
    if not (getattr(sys, "frozen", False) and sys.platform == "win32"):
        return {
            "ok": False,
            "error": "自動適用はビルド済みの Windows 実行ファイル（LCS.exe）からのみ実行できます。",
        }

    st = get_update_state()
    new_exe = st.get("downloaded_path", "")
    if not new_exe or not os.path.isfile(new_exe):
        return {"ok": False, "error": "ダウンロード済みの更新ファイルが見つかりません。"}

    ensure_updates_dir()
    current_exe = os.path.abspath(sys.executable)
    pid = os.getpid()
    job_path = os.path.join(UPDATES_DIR, "update_job.json")
    ps1_path = os.path.join(UPDATES_DIR, "apply_update.ps1")
    log_path = os.path.join(UPDATES_DIR, "update.log")

    job_data = {
        "pid": pid,
        "target_exe": current_exe,
        "new_exe": os.path.abspath(new_exe),
        "log_path": os.path.abspath(log_path),
    }

    ps_script = r'''param([string]$JobPath)
$ErrorActionPreference = "Continue"

$script:LogPath = ""
function Write-Log([string]$msg) {
    if (-not $script:LogPath) { return }
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    try { Add-Content -LiteralPath $script:LogPath -Value "[$ts] $msg" -Encoding UTF8 } catch {}
}

try {
    if (-not (Test-Path -LiteralPath $JobPath)) { exit 1 }
    $job = Get-Content -LiteralPath $JobPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $script:LogPath = [string]$job.log_path
    $targetExe = [string]$job.target_exe
    $newExe = [string]$job.new_exe
    $oldPid = [int]$job.pid

    Write-Log "=== LCS Update Start ==="
    Write-Log "PID=$oldPid Target=$targetExe New=$newExe"

    if ($oldPid -gt 0) {
        $p = Get-Process -Id $oldPid -ErrorAction SilentlyContinue
        if ($p) {
            try { Wait-Process -Id $oldPid -Timeout 12 -ErrorAction Stop } catch {}
        }
    }

    $deadline = (Get-Date).AddSeconds(10)
    while ((Get-Date) -lt $deadline) {
        $same = @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
            try { $_.Path -and [string]::Equals($_.Path, $targetExe, [System.StringComparison]::OrdinalIgnoreCase) } catch { $false }
        })
        if ($same.Count -eq 0) { break }
        Start-Sleep -Milliseconds 300
    }

    $stuck = @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        try { $_.Path -and [string]::Equals($_.Path, $targetExe, [System.StringComparison]::OrdinalIgnoreCase) } catch { $false }
    })
    foreach ($proc in $stuck) {
        Write-Log "Stopping lingering PID=$($proc.Id)"
        try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
    }
    Start-Sleep -Milliseconds 400

    if (-not (Test-Path -LiteralPath $newExe)) {
        throw "New executable not found: $newExe"
    }

    $targetDir = Split-Path -Parent $targetExe
    $backupExe = "$targetExe.bak"
    $stageExe = "$targetExe.new"
    Copy-Item -LiteralPath $newExe -Destination $stageExe -Force

    $replaced = $false
    $lastErr = ""
    for ($i = 1; $i -le 30; $i++) {
        try {
            if (Test-Path -LiteralPath $targetExe) {
                if (Test-Path -LiteralPath $backupExe) {
                    Remove-Item -LiteralPath $backupExe -Force -ErrorAction SilentlyContinue
                }
                Move-Item -LiteralPath $targetExe -Destination $backupExe -Force -ErrorAction Stop
            }
            Move-Item -LiteralPath $stageExe -Destination $targetExe -Force -ErrorAction Stop
            $replaced = $true
            break
        } catch {
            $lastErr = $_.Exception.Message
            Write-Log "Retry $i/30 failed: $lastErr"
            if ((-not (Test-Path -LiteralPath $targetExe)) -and (Test-Path -LiteralPath $backupExe)) {
                try { Move-Item -LiteralPath $backupExe -Destination $targetExe -Force -ErrorAction SilentlyContinue } catch {}
            }
            Start-Sleep -Milliseconds 500
        }
    }

    if (-not $replaced) {
        if (Test-Path -LiteralPath $stageExe) { Remove-Item -LiteralPath $stageExe -Force -ErrorAction SilentlyContinue }
        throw "Replace failed after 30 retries: $lastErr"
    }

    if (Test-Path -LiteralPath $backupExe) {
        Remove-Item -LiteralPath $backupExe -Force -ErrorAction SilentlyContinue
    }

    foreach ($v in @("_MEIPASS2", "_PYI_APPLICATION_HOME_DIR", "_PYI_ARCHIVE_FILE", "_PYI_PARENT_PROCESS_LEVEL", "_PYI_SPLASH_IPC", "PYTHONHOME", "PYTHONPATH")) {
        [Environment]::SetEnvironmentVariable($v, $null, "Process")
    }
    try { Unblock-File -LiteralPath $targetExe -ErrorAction SilentlyContinue } catch {}

    Write-Log "Launching updated LCS.exe..."
    Start-Process -FilePath $targetExe -WorkingDirectory $targetDir
    Write-Log "=== LCS Update Complete ==="

    try { Remove-Item -LiteralPath $newExe -Force -ErrorAction SilentlyContinue } catch {}
    try { Remove-Item -LiteralPath $JobPath -Force -ErrorAction SilentlyContinue } catch {}
    try { Remove-Item -LiteralPath $PSCommandPath -Force -ErrorAction SilentlyContinue } catch {}
    exit 0
} catch {
    Write-Log "ERROR: $($_.Exception.Message)"
    exit 1
}
'''

    try:
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump(job_data, f, ensure_ascii=False, indent=2)
        with open(ps1_path, "w", encoding="utf-8") as f:
            f.write(ps_script)

        clean_env = os.environ.copy()
        for k in (
            "_MEIPASS2",
            "_PYI_APPLICATION_HOME_DIR",
            "_PYI_ARCHIVE_FILE",
            "_PYI_PARENT_PROCESS_LEVEL",
            "_PYI_SPLASH_IPC",
            "PYTHONHOME",
            "PYTHONPATH",
        ):
            clean_env.pop(k, None)

        ps_exe = os.path.join(
            os.environ.get("SystemRoot", r"C:\Windows"),
            "System32",
            "WindowsPowerShell",
            "v1.0",
            "powershell.exe",
        )
        if not os.path.exists(ps_exe):
            ps_exe = "powershell.exe"

        subprocess.Popen(
            [
                ps_exe,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-WindowStyle",
                "Hidden",
                "-File",
                ps1_path,
                "-JobPath",
                job_path,
            ],
            cwd=UPDATES_DIR,
            env=clean_env,
            creationflags=0x08000000,  # CREATE_NO_WINDOW
            close_fds=True,
        )
    except Exception as e:
        return {"ok": False, "error": f"アップデーターの起動に失敗しました: {e}"}

    def _finish_and_exit():
        time.sleep(0.35)
        if on_before_exit:
            t = threading.Thread(target=on_before_exit, daemon=True)
            t.start()
            t.join(timeout=5.0)
        os._exit(0)

    threading.Thread(target=_finish_and_exit, daemon=True).start()
    return {"ok": True, "restarting": True}


def get_patch_notes_info(last_seen_version: str = "") -> dict:
    saved_note = _load_last_release_note()
    notes = [dict(n) for n in BUILTIN_PATCH_NOTES]

    if saved_note and saved_note.get("body"):
        sv = str(saved_note.get("version") or "").lstrip("vV")
        if parse_version_tuple(sv) == parse_version_tuple(APP_VERSION):
            if notes and parse_version_tuple(notes[0].get("version", "")) == parse_version_tuple(APP_VERSION):
                notes[0]["github_body"] = saved_note.get("body", "")
            else:
                notes.insert(
                    0,
                    {
                        "version": APP_VERSION,
                        "date": saved_note.get("date", ""),
                        "title": saved_note.get("title", f"v{APP_VERSION} アップデート"),
                        "items": [],
                        "github_body": saved_note.get("body", ""),
                    },
                )

    prev = (last_seen_version or "").strip()
    just_updated = bool(prev) and is_newer_version(APP_VERSION, prev)
    return {
        "current_version": APP_VERSION,
        "last_seen_version": prev,
        "just_updated": just_updated,
        "notes": notes,
    }
