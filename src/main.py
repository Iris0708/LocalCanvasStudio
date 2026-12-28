import base64
import datetime
import io
import mimetypes
import os
import sys
import threading
import webbrowser
import webview

from config import (
    load_config,
    save_config,
    ensure_dirs,
    MODELS_DIR,
    DIFFUSION_MODELS_DIR,
    LORAS_DIR,
    TEXT_ENCODERS_DIR,
    VAE_DIR,
    OUTPUTS_DIR,
)
from ollama_client import (
    RequestCancelled,
    abort_active_requests,
    check_ollama,
    delete_model,
    pick_default_model,
    parse_size_from_text,
    chat_with_llm,
    make_prompt,
    detect_edit_regions_via_vision,
    extract_character_profile,
)
from comfy_client import (
    check_comfy,
    generate_image,
    free_memory,
    detect_family,
    build_mask_from_boxes,
    interrupt_comfy,
)
from model_inspector import (
    auto_sort_all,
    import_and_sort_files,
    scan_local_models,
    get_missing_parts,
    is_edit_family,
)
from character_manager import (
    CHARACTERS_DIR,
    ensure_characters_dir,
    auto_cutout_character,
    get_cutout_engine_status,
    start_install_rembg,
    list_characters,
    get_character_by_id,
    save_character,
    update_character_meta,
    delete_character,
    compose_character_on_background,
)
from engine_manager import (
    ENGINES_DIR,
    COMFY_DIR,
    is_ollama_installed,
    is_comfy_installed,
    start_ollama,
    start_comfy,
    stop_all,
    restart_all,
    download_and_install_ollama,
    download_and_install_comfy,
    download_parts,
    pull_llm_model,
    get_setup_state,
)
from updater import (
    APP_VERSION,
    DEFAULT_GITHUB_REPO,
    normalize_repo,
    get_update_state,
    check_for_update,
    start_update_download,
    launch_self_update_and_exit,
    get_patch_notes_info,
    get_edit_packs_status,
    start_edit_pack_download,
    cancel_edit_pack_download,
)

MAX_HISTORY = 20

gen_state = {
    "busy": False,
    "llm_pct": 0,
    "llm_msg": "待機中",
    "img_pct": 0,
    "img_msg": "待機中",
}

chat_history: list[dict] = []
_main_window = None

_cancel_lock = threading.Lock()
_active_cancel_events: list[threading.Event] = []


def _register_cancel_token() -> threading.Event:
    ev = threading.Event()
    with _cancel_lock:
        _active_cancel_events.append(ev)
    return ev


def _unregister_cancel_token(ev: threading.Event) -> None:
    with _cancel_lock:
        if ev in _active_cancel_events:
            _active_cancel_events.remove(ev)


def _trigger_cancel_all(comfy_url: str = "") -> None:
    with _cancel_lock:
        targets = list(_active_cancel_events)
    for ev in targets:
        ev.set()

    if gen_state.get("busy"):
        gen_state["llm_msg"] = "停止中…"
        gen_state["img_msg"] = "停止中…"

    abort_active_requests()
    if comfy_url:
        threading.Thread(target=interrupt_comfy, args=(comfy_url,), daemon=True).start()


def _on_window_closed() -> None:
    try:
        cfg = load_config()
        _trigger_cancel_all(cfg.get("comfy_url", ""))
    except Exception:
        pass
    stop_all()


def resource_path(relative_path: str) -> str:
    base_path = getattr(
        sys, "_MEIPASS", os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    )
    return os.path.join(base_path, relative_path)


class LCSApi:
    def get_config(self) -> dict:
        cfg = load_config()
        if not cfg.get("github_repo"):
            cfg["github_repo"] = DEFAULT_GITHUB_REPO
        return cfg

    def update_config(self, new_cfg: dict) -> dict:
        cfg = load_config()
        cfg.update(new_cfg or {})
        save_config(cfg)
        return {"ok": True, "config": cfg}

    def get_gen_state(self) -> dict:
        return dict(gen_state)

    def cancel_generation(self) -> dict:
        cfg = load_config()
        _trigger_cancel_all(cfg.get("comfy_url", ""))
        return {"ok": True, "cancelled": True}

    def reset_chat(self) -> dict:
        chat_history.clear()
        return {"ok": True, "history_count": 0}

    def auto_sort_models(self) -> dict:
        moved = auto_sort_all()
        return {"ok": True, "moved": moved}

    def delete_llm(self, model_name: str) -> dict:
        if gen_state["busy"]:
            return {"ok": False, "error": "応答・生成中はモデルを削除できません。完了してからお試しください。"}
        cfg = load_config()
        target = (model_name or "").strip()
        res = delete_model(cfg["ollama_url"], target)
        if res.get("ok") and cfg.get("ollama_model") == target:
            cfg["ollama_model"] = ""
            save_config(cfg)
        return res

    # ===== アプリ更新・パッチノート・編集特化モデルパック API =====
    def get_app_info(self) -> dict:
        cfg = load_config()
        last_seen = str(cfg.get("last_seen_version") or "").strip()
        if not last_seen:
            # 新規インストール初回は現在バージョンを既読として記録し、誤ポップアップを防ぐ
            cfg["last_seen_version"] = APP_VERSION
            save_config(cfg)
            last_seen = APP_VERSION

        repo = normalize_repo(cfg.get("github_repo", ""))
        return {
            "ok": True,
            "app_version": APP_VERSION,
            "github_repo": repo,
            "patch_notes": get_patch_notes_info(last_seen),
            "update": get_update_state(),
            "edit_packs": get_edit_packs_status(),
        }

    def mark_patch_notes_seen(self) -> dict:
        cfg = load_config()
        cfg["last_seen_version"] = APP_VERSION
        save_config(cfg)
        return {"ok": True, "last_seen_version": APP_VERSION}

    def check_app_update(self, repo_str: str = "") -> dict:
        cfg = load_config()
        target_repo = (repo_str or "").strip() or cfg.get("github_repo", "")
        return check_for_update(target_repo)

    def start_app_update_download(self) -> dict:
        return start_update_download()

    def apply_app_update(self) -> dict:
        return launch_self_update_and_exit(on_before_exit=_on_window_closed)

    def open_url(self, url: str) -> dict:
        target = (url or "").strip()
        if target.startswith(("http://", "https://")):
            webbrowser.open(target)
            return {"ok": True}
        return {"ok": False, "error": "不正なURLです。"}

    def get_edit_packs(self) -> dict:
        return {"ok": True, **get_edit_packs_status()}

    def start_edit_pack_install(self, pack_id: str) -> dict:
        cfg = load_config()

        def _after_dl(_model_filename: str) -> None:
            try:
                auto_sort_all()
                restart_all(cfg["ollama_url"], cfg["comfy_url"])
            except Exception:
                pass

        return start_edit_pack_download(pack_id, on_complete=_after_dl)

    def cancel_edit_pack_install(self) -> dict:
        return cancel_edit_pack_download()

    # ===== 画像の手動保存 API =====
    def save_image(self, image_data_url: str, filename_hint: str = "") -> dict:
        if not image_data_url:
            return {"ok": False, "error": "保存する画像データがありません。"}
        try:
            raw_b64 = image_data_url.split(",", 1)[-1] if "," in image_data_url else image_data_url
            img_bytes = base64.b64decode(raw_b64)

            os.makedirs(OUTPUTS_DIR, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            prefix = "lcs"
            if filename_hint:
                safe_hint = "".join(c for c in filename_hint if c.isalnum() or c in ("-", "_"))[:24]
                if safe_hint:
                    prefix = f"lcs_{safe_hint}"

            fname = f"{prefix}_{stamp}.png"
            save_path = os.path.join(OUTPUTS_DIR, fname)
            seq = 2
            while os.path.exists(save_path):
                fname = f"{prefix}_{stamp}_{seq}.png"
                save_path = os.path.join(OUTPUTS_DIR, fname)
                seq += 1

            with open(save_path, "wb") as f:
                f.write(img_bytes)

            return {
                "ok": True,
                "saved_path": save_path,
                "filename": fname,
            }
        except Exception as e:
            return {"ok": False, "error": f"画像の保存に失敗しました: {e}"}

    # ===== AI背景切り抜き ワンクリック導入 API =====
    def get_cutout_status(self) -> dict:
        return {"ok": True, **get_cutout_engine_status()}

    def start_cutout_install(self) -> dict:
        return start_install_rembg()

    # ===== マイキャラ図鑑 / 2枚合成 API =====
    def get_characters(self) -> dict:
        ensure_characters_dir()
        return {
            "ok": True,
            "characters": list_characters(include_images=True),
            "characters_dir": CHARACTERS_DIR,
            "cutout": get_cutout_engine_status(),
        }

    def get_character_detail(self, char_id: str) -> dict:
        item = get_character_by_id((char_id or "").strip(), include_full_image=True)
        if not item:
            return {"ok": False, "error": "指定されたキャラクターが見つかりませんでした。"}
        return {"ok": True, "character": item}

    def analyze_character(
        self,
        image_data_url: str,
        hint_name: str = "",
        cutout_tolerance: int = 38,
        cutout_mode: str = "anime",
    ) -> dict:
        if not image_data_url:
            return {"ok": False, "error": "解析する画像がありません。"}
        cfg = load_config()
        ollama_info = check_ollama(cfg["ollama_url"])
        if not ollama_info["ok"]:
            return {"ok": False, "error": "Ollama に接続できません。"}
        llm = pick_default_model(ollama_info["models"], cfg.get("ollama_model", ""))
        if not llm:
            return {"ok": False, "error": "対話用LLMがありません。"}

        cancel_ev = _register_cancel_token()
        try:
            profile = extract_character_profile(
                cfg["ollama_url"],
                llm,
                image_data_url,
                hint_name=hint_name,
                cancel_event=cancel_ev,
            )
            if cancel_ev.is_set():
                return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}

            cut_img = auto_cutout_character(
                image_data_url,
                tolerance=int(cutout_tolerance),
                subject_box=profile.get("subject_box"),
                cutout_mode=cutout_mode,
            )
            buf = io.BytesIO()
            cut_img.save(buf, format="PNG")
            cutout_data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            return {
                "ok": True,
                "name": profile.get("name", "マイキャラ"),
                "prompt_tags": profile.get("prompt_tags", ""),
                "summary_ja": profile.get("summary_ja", ""),
                "subject_box": profile.get("subject_box"),
                "cutout_data_url": cutout_data_url,
                "cutout": get_cutout_engine_status(),
            }
        except RequestCancelled:
            return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}
        except Exception as e:
            return {"ok": False, "error": str(e)}
        finally:
            _unregister_cancel_token(cancel_ev)

    def preview_character_cutout(
        self,
        image_data_url: str,
        tolerance: int = 38,
        subject_box: list | None = None,
        cutout_mode: str = "anime",
    ) -> dict:
        if not image_data_url:
            return {"ok": False, "error": "切り抜く画像がありません。"}
        try:
            box = subject_box if isinstance(subject_box, list) and len(subject_box) >= 4 else None
            cut_img = auto_cutout_character(
                image_data_url,
                tolerance=int(tolerance),
                subject_box=box,
                cutout_mode=cutout_mode,
            )
            buf = io.BytesIO()
            cut_img.save(buf, format="PNG")
            cutout_data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            return {
                "ok": True,
                "cutout_data_url": cutout_data_url,
                "cutout": get_cutout_engine_status(),
            }
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def save_character_item(
        self,
        name: str,
        image_data_url: str,
        prompt_tags: str,
        summary_ja: str = "",
        cutout_tolerance: int = 38,
        char_id: str = "",
        custom_cutout_data_url: str = "",
        cutout_mode: str = "anime",
    ) -> dict:
        if not image_data_url:
            return {"ok": False, "error": "保存する画像がありません。"}
        try:
            use_custom_cutout = bool((custom_cutout_data_url or "").strip())
            rec = save_character(
                name=name,
                image_data_url=image_data_url,
                prompt_tags=prompt_tags,
                summary_ja=summary_ja,
                cutout_tolerance=int(cutout_tolerance),
                char_id=char_id,
                skip_auto_cutout=use_custom_cutout,
                cutout_mode=cutout_mode,
            )
            if use_custom_cutout:
                raw_cut = (
                    custom_cutout_data_url.split(",", 1)[-1]
                    if "," in custom_cutout_data_url
                    else custom_cutout_data_url
                )
                cut_path = os.path.join(CHARACTERS_DIR, rec["cutout_file"])
                try:
                    with open(cut_path, "wb") as f:
                        f.write(base64.b64decode(raw_cut))
                    rec["cutout_data_url"] = custom_cutout_data_url
                except Exception:
                    cut_img = auto_cutout_character(
                        image_data_url,
                        tolerance=int(cutout_tolerance),
                        cutout_mode=cutout_mode,
                    )
                    cut_img.save(cut_path, format="PNG")
                    buf = io.BytesIO()
                    cut_img.save(buf, format="PNG")
                    rec["cutout_data_url"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            return {"ok": True, "character": rec}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def update_character(self, char_id: str, name: str, prompt_tags: str, summary_ja: str = "") -> dict:
        updated = update_character_meta(char_id, name, prompt_tags, summary_ja)
        if not updated:
            return {"ok": False, "error": "更新対象のキャラクターが見つかりませんでした。"}
        return {"ok": True, "character": updated}

    def remove_character(self, char_id: str) -> dict:
        ok = delete_character((char_id or "").strip())
        if not ok:
            return {"ok": False, "error": "削除対象のキャラクターが見つかりませんでした。"}
        return {"ok": True, "deleted": char_id}

    def compose_images(
        self,
        bg_data_url: str,
        char_cutout_data_url: str,
        x_ratio: float = 0.5,
        y_ratio: float = 0.55,
        scale_ratio: float = 0.65,
        flip_h: bool = False,
        add_drop_shadow: bool = True,
        color_match: bool = True,
        light_wrap: bool = True,
    ) -> dict:
        if not bg_data_url or not char_cutout_data_url:
            return {"ok": False, "error": "背景画像とキャラ画像の両方を選択してください。"}
        try:
            res = compose_character_on_background(
                bg_data_url=bg_data_url,
                char_cutout_data_url=char_cutout_data_url,
                x_ratio=float(x_ratio),
                y_ratio=float(y_ratio),
                scale_ratio=float(scale_ratio),
                flip_h=bool(flip_h),
                add_drop_shadow=bool(add_drop_shadow),
                color_match=bool(color_match),
                light_wrap=bool(light_wrap),
            )
            return {"ok": True, **res}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    # ===== AI自動マスク検出 =====
    def detect_mask(self, image_data_url: str, target_part: str = "auto", user_text: str = "") -> dict:
        if not image_data_url:
            return {"ok": False, "error": "対象の画像がありません。"}
        cfg = load_config()
        ollama_info = check_ollama(cfg["ollama_url"])
        if not ollama_info["ok"]:
            return {"ok": False, "error": "Ollama に接続できません。"}
        llm = pick_default_model(ollama_info["models"], cfg.get("ollama_model", ""))
        if not llm:
            return {"ok": False, "error": "対話用LLMがありません。"}

        part_labels = {
            "hair": "髪の毛・ヘアスタイル全体",
            "clothes": "服装・衣装・アクセサリー",
            "face": "顔・表情・目元",
            "background": "背景全体",
            "auto": user_text.strip() or "変更対象の主要パーツ",
        }
        req_text = user_text.strip() or part_labels.get(target_part, target_part)

        cancel_ev = _register_cancel_token()
        try:
            det = detect_edit_regions_via_vision(
                cfg["ollama_url"],
                llm,
                req_text,
                image_data_url,
                target_part=target_part,
                cancel_event=cancel_ev,
            )
            if cancel_ev.is_set():
                return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}

            boxes = det.get("boxes") or []
            mask_url, _ = build_mask_from_boxes(
                image_data_url,
                boxes,
                expand_ratio=0.08,
                allow_full_fallback=False,
            )
            if not mask_url:
                return {"ok": False, "error": "範囲をうまく検出できませんでした。別の部位ボタンか手動ブラシをお試しください。"}
            rec_denoise = max(0.35, min(0.95, float(det.get("denoise", 0.78))))
            return {
                "ok": True,
                "mask_data_url": mask_url,
                "denoise": round(rec_denoise, 2),
                "reason": det.get("reason") or f"「{req_text}」の範囲を自動選択しました",
                "boxes": boxes,
            }
        except RequestCancelled:
            return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}
        except Exception as e:
            return {"ok": False, "error": str(e)}
        finally:
            _unregister_cancel_token(cancel_ev)

    def pick_image_file(self) -> dict:
        if not _main_window:
            return {"ok": False, "error": "ウィンドウが準備できていません。"}
        try:
            dlg_type = getattr(getattr(webview, "FileDialog", None), "OPEN", getattr(webview, "OPEN_DIALOG", 10))
            selected = _main_window.create_file_dialog(
                dlg_type,
                allow_multiple=False,
                file_types=("Image files (*.png;*.jpg;*.jpeg;*.webp;*.bmp)", "All files (*.*)"),
            )
            if not selected:
                return {"ok": True, "cancelled": True}
            path = selected[0]
            mime, _ = mimetypes.guess_type(path)
            mime = mime or "image/png"
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            return {
                "ok": True,
                "cancelled": False,
                "filename": os.path.basename(path),
                "data_url": f"data:{mime};base64,{b64}",
            }
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def add_model_files(self) -> dict:
        if not _main_window:
            return {"ok": False, "error": "ウィンドウが準備できていません。"}
        try:
            dlg_type = getattr(getattr(webview, "FileDialog", None), "OPEN", getattr(webview, "OPEN_DIALOG", 10))
            selected = _main_window.create_file_dialog(
                dlg_type,
                allow_multiple=True,
                file_types=("Model files (*.safetensors)", "All files (*.*)"),
            )
            if not selected:
                return {"ok": True, "imported": []}
            imported = import_and_sort_files(list(selected))
            return {"ok": True, "imported": imported}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def download_missing_parts_for_model(self, model_name: str) -> dict:
        cfg = load_config()
        local = scan_local_models()
        info = local["diffusion_models"].get(model_name) or local["checkpoints"].get(model_name)
        if not info:
            return {"ok": False, "error": "対象モデルが見つかりませんでした。"}
        missing = get_missing_parts(info)
        if not missing:
            return {"ok": True, "message": "必要なパーツはすべて揃っています。"}
        download_parts(missing, cfg["comfy_url"])
        return {"ok": True, "count": len(missing)}

    def get_status(self) -> dict:
        cfg = load_config()
        ollama = check_ollama(cfg["ollama_url"])
        comfy = check_comfy(cfg["comfy_url"])
        selected_llm = pick_default_model(ollama.get("models", []), cfg.get("ollama_model", ""))
        chars = list_characters(include_images=False)
        return {
            "app_version": APP_VERSION,
            "ollama": ollama,
            "comfy": comfy,
            "ollama_installed": is_ollama_installed(),
            "comfy_installed": is_comfy_installed(),
            "selected_llm": selected_llm,
            "configured_llm": cfg.get("ollama_model", ""),
            "history_count": len(chat_history),
            "history_max": MAX_HISTORY,
            "character_count": len(chars),
            "models_dir": MODELS_DIR,
            "loras_dir": LORAS_DIR,
            "outputs_dir": OUTPUTS_DIR,
            "characters_dir": CHARACTERS_DIR,
            "engines_dir": ENGINES_DIR,
            "comfy_dir": COMFY_DIR,
            "setup": get_setup_state(),
            "cutout": get_cutout_engine_status(),
            "edit_packs": get_edit_packs_status(),
            "update": get_update_state(),
        }

    def start_ollama_install(self) -> dict:
        cfg = load_config()
        download_and_install_ollama(cfg["ollama_url"])
        return {"ok": True}

    def start_comfy_install(self) -> dict:
        cfg = load_config()
        download_and_install_comfy(cfg["comfy_url"])
        return {"ok": True}

    def start_llm_pull(self, model_name: str) -> dict:
        cfg = load_config()
        if not model_name.strip():
            return {"ok": False, "error": "モデル名を入力してください。"}
        pull_llm_model(cfg["ollama_url"], model_name.strip())
        return {"ok": True}

    def restart_engines(self) -> dict:
        cfg = load_config()
        restart_all(cfg["ollama_url"], cfg["comfy_url"])
        return {"ok": True}

    def open_folder(self, kind: str = "models") -> dict:
        ensure_dirs()
        ensure_characters_dir()
        target = {
            "models": MODELS_DIR,
            "diffusion_models": DIFFUSION_MODELS_DIR,
            "loras": LORAS_DIR,
            "text_encoders": TEXT_ENCODERS_DIR,
            "vae": VAE_DIR,
            "outputs": OUTPUTS_DIR,
            "characters": CHARACTERS_DIR,
            "engines": ENGINES_DIR,
        }.get(kind, MODELS_DIR)
        os.makedirs(target, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(target)
        return {"ok": True, "path": target}

    def chat(
        self,
        user_text: str,
        think_level: str = "",
        image_data_url: str = "",
        character_id: str = "",
    ) -> dict:
        cfg = load_config()
        ollama_info = check_ollama(cfg["ollama_url"])
        if not ollama_info["ok"]:
            return {"ok": False, "error": "Ollama（ポート 11435）に接続できません。上のランプからセットアップを確認してください。"}

        llm = pick_default_model(ollama_info["models"], cfg.get("ollama_model", ""))
        if not llm:
            return {"ok": False, "error": "対話用LLMがありません。セットアップ画面からダウンロードしてください。"}

        t_level = think_level or cfg.get("think_level", "medium")
        memory_mode = cfg.get("memory_mode", "handoff")
        character_info = (
            get_character_by_id(character_id.strip(), include_full_image=False)
            if (character_id or "").strip()
            else None
        )
        cancel_ev = _register_cancel_token()

        gen_state.update({
            "busy": True,
            "llm_pct": 0,
            "llm_msg": "読み込み中…",
            "img_pct": 0,
            "img_msg": "待機中",
        })

        def on_llm(pct: int, msg: str) -> None:
            if not cancel_ev.is_set():
                gen_state["llm_pct"] = pct
                gen_state["llm_msg"] = msg

        try:
            res = chat_with_llm(
                cfg["ollama_url"],
                llm,
                user_text,
                history=chat_history,
                image_data_url=image_data_url,
                character_info=character_info,
                memory_mode=memory_mode,
                think_level=t_level,
                on_progress=on_llm,
                cancel_event=cancel_ev,
            )
            if cancel_ev.is_set():
                return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}

            prefix_parts = []
            if image_data_url:
                prefix_parts.append("[画像添付あり]")
            if character_info:
                prefix_parts.append(f"[選択キャラ: {character_info.get('name', '')}]")
            prefix = (" ".join(prefix_parts) + " ") if prefix_parts else ""
            chat_history.append({"role": "user", "content": f"{prefix}{user_text}"})
            chat_history.append({"role": "assistant", "content": res["text"]})
            if len(chat_history) > MAX_HISTORY:
                del chat_history[:-MAX_HISTORY]

            return {
                "ok": True,
                "reply": res["text"],
                "thinking": res.get("thinking", ""),
                "llm": llm,
                "think_level": t_level,
                "character_name": character_info.get("name", "") if character_info else "",
                "history_count": len(chat_history),
            }
        except RequestCancelled:
            return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}
        except Exception as e:
            if cancel_ev.is_set():
                return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}
            return {"ok": False, "error": str(e)}
        finally:
            _unregister_cancel_token(cancel_ev)
            gen_state["busy"] = False

    def generate(
        self,
        user_text: str,
        width: int = 0,
        height: int = 0,
        checkpoint: str = "",
        style_mode: str = "",
        lora: str = "",
        lora_strength: float = 0.8,
        think_level: str = "",
        init_image_data_url: str = "",
        mask_data_url: str = "",
        denoise: float = 0.65,
        auto_edit: bool = True,
        hires_fix: bool | None = None,
        character_id: str = "",
        erase_masked_bg: bool = False,
        crop_stitch: bool = True,
        composite_mode: str = "",
        real_anime_fusion: bool = False,
        compose_params: dict | None = None,
    ) -> dict:
        cfg = load_config()
        ollama_info = check_ollama(cfg["ollama_url"])
        if not ollama_info["ok"]:
            return {"ok": False, "error": "Ollama（ポート 11435）に接続できません。上のランプからセットアップを確認してください。"}

        comfy_info = check_comfy(cfg["comfy_url"])
        if not comfy_info["ok"]:
            return {"ok": False, "error": "ComfyUI（ポート 8189）に接続できません。エンジン再起動を試してください。"}

        llm = pick_default_model(ollama_info["models"], cfg.get("ollama_model", ""))
        if not llm:
            return {"ok": False, "error": "対話用LLMがありません。セットアップ画面からダウンロードしてください。"}

        ckpt = (
            checkpoint
            or cfg.get("checkpoint")
            or (comfy_info["models"][0]["name"] if comfy_info["models"] else "")
        )
        if not ckpt:
            return {"ok": False, "error": "本体モデルがありません。「＋ モデル追加」または「モデルフォルダ」に .safetensors を入れてください。"}

        w = int(width) if width else int(cfg.get("default_width", 1024))
        h = int(height) if height else int(cfg.get("default_height", 1024))
        w, h = parse_size_from_text(user_text, w, h)

        style = style_mode or cfg.get("style_mode", "auto")
        memory_mode = cfg.get("memory_mode", "handoff")
        t_level = think_level or cfg.get("think_level", "medium")
        use_lora = (lora or "").strip()
        use_strength = float(lora_strength) if lora_strength is not None else 0.8
        use_denoise = float(denoise) if denoise is not None else 0.65
        use_hires = bool(cfg.get("hires_fix", True) if hires_fix is None else hires_fix)
        use_comp_mode = (composite_mode or "").strip()
        use_fusion = bool(real_anime_fusion)
        use_crop_stitch = bool(crop_stitch)

        need_char_img = bool((character_id or "").strip()) and use_comp_mode == "spatial"
        character_info = (
            get_character_by_id(character_id.strip(), include_full_image=need_char_img)
            if (character_id or "").strip()
            else None
        )

        cancel_ev = _register_cancel_token()
        gen_state.update({
            "busy": True,
            "llm_pct": 0,
            "llm_msg": "待機中…",
            "img_pct": 0,
            "img_msg": "LLMの変換待ち",
        })

        def on_llm(pct: int, msg: str) -> None:
            if not cancel_ev.is_set():
                gen_state["llm_pct"] = pct
                gen_state["llm_msg"] = msg

        def on_img(pct: int, msg: str) -> None:
            if not cancel_ev.is_set():
                gen_state["img_pct"] = pct
                gen_state["img_msg"] = msg

        try:
            local = scan_local_models()
            model_info = local["checkpoints"].get(ckpt) or local["diffusion_models"].get(ckpt)
            if model_info and get_missing_parts(model_info):
                return generate_image(
                    cfg["comfy_url"], ckpt, "", w, h, OUTPUTS_DIR,
                    lora=use_lora, lora_strength=use_strength, vram_gb=comfy_info.get("vram_gb", 0.0),
                    cancel_event=cancel_ev,
                    auto_save=False,
                )

            model_family = model_info.get("family", detect_family(ckpt)) if model_info else detect_family(ckpt)
            edit_specialized = is_edit_family(model_family)

            # ===== 通常モデル向け 2ステップ別ポーズ合成（単色背景生成 → AI切り抜き → 色味＆影合成） =====
            if use_comp_mode == "repose_cutout" and init_image_data_url:
                prompt_res = make_prompt(
                    cfg["ollama_url"],
                    llm,
                    user_text,
                    "anime",
                    memory_mode,
                    model_family=model_family,
                    think_level=t_level,
                    history=chat_history,
                    image_data_url="",
                    has_mask=False,
                    character_info=character_info,
                    composite_mode="repose_cutout",
                    real_anime_fusion=False,
                    on_progress=on_llm,
                    cancel_event=cancel_ev,
                )
                if cancel_ev.is_set():
                    return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}

                eng_prompt = prompt_res["prompt"]
                gen_state["llm_pct"] = 100
                gen_state["llm_msg"] = "完了"

                # キャラ単体を縦長寄り 832x1216（または 1024x1024）で高品質生成
                char_res = generate_image(
                    cfg["comfy_url"],
                    ckpt,
                    eng_prompt,
                    832,
                    1216,
                    OUTPUTS_DIR,
                    lora=use_lora,
                    lora_strength=use_strength,
                    vram_gb=comfy_info.get("vram_gb", 0.0),
                    hires_fix=False,
                    on_progress=lambda p, m: on_img(int(p * 0.80), f"[1/2 キャラ生成] {m}"),
                    cancel_event=cancel_ev,
                    auto_save=False,
                )
                if memory_mode == "handoff" and not cancel_ev.is_set():
                    free_memory(cfg["comfy_url"])
                if cancel_ev.is_set() or char_res.get("cancelled"):
                    return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}
                if not char_res.get("ok"):
                    return char_res

                on_img(85, "[2/2 仕上げ] AI切り抜き中…")
                cp = compose_params or {}
                cut_mode = str(cp.get("cutout_mode") or "anime")
                cut_img = auto_cutout_character(char_res["image_data_url"], tolerance=38, cutout_mode=cut_mode)
                buf = io.BytesIO()
                cut_img.save(buf, format="PNG")
                cut_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

                on_img(94, "[2/2 仕上げ] 背景の色味と影に合わせて合成中…")
                comp = compose_character_on_background(
                    bg_data_url=init_image_data_url,
                    char_cutout_data_url=cut_url,
                    x_ratio=float(cp.get("x_ratio", 0.5)),
                    y_ratio=float(cp.get("y_ratio", 0.58)),
                    scale_ratio=float(cp.get("scale_ratio", 0.65)),
                    flip_h=bool(cp.get("flip_h", False)),
                    add_drop_shadow=bool(cp.get("add_drop_shadow", True)),
                    color_match=bool(cp.get("color_match", True)),
                    light_wrap=bool(cp.get("light_wrap", True)),
                )
                on_img(100, "完了")

                tag = "[別ポーズ2ステップ合成]"
                if character_info:
                    tag += f"[キャラ: {character_info.get('name', '')}]"
                chat_history.append({"role": "user", "content": f"{tag} {user_text}"})
                chat_history.append({"role": "assistant", "content": f"[別ポーズを単色生成し背景へ合成しました] プロンプト: {eng_prompt}"})
                if len(chat_history) > MAX_HISTORY:
                    del chat_history[:-MAX_HISTORY]

                return {
                    "ok": True,
                    "image_data_url": comp["composite_data_url"],
                    "saved_path": "",
                    "saved": False,
                    "width": comp["width"],
                    "height": comp["height"],
                    "used_hires": False,
                    "used_crop_stitch": False,
                    "erased_bg": False,
                    "applied_denoise": 1.0,
                    "edit_mode": "repose_cutout",
                    "english_prompt": eng_prompt,
                    "thinking": prompt_res.get("thinking", ""),
                    "checkpoint": ckpt,
                    "lora": use_lora,
                    "lora_strength": use_strength,
                    "memory_mode": memory_mode,
                    "think_level": t_level,
                    "auto_detect": None,
                    "character_name": character_info.get("name", "") if character_info else "",
                    "composite_mode": use_comp_mode,
                    "real_anime_fusion": False,
                    "history_count": len(chat_history),
                }

            # ===== 通常の生成・編集・空間融合 =====
            effective_mask = mask_data_url or ""
            effective_denoise = use_denoise
            auto_masked = False
            auto_detect_info = None
            ref_char_img_url = ""

            if use_comp_mode in ("spatial", "spatial_placed") and edit_specialized and init_image_data_url:
                # 編集特化モデルの空間融合はマスクなしでネイティブ空間統合させる
                effective_mask = ""
                if use_comp_mode == "spatial" and character_info:
                    ref_char_img_url = character_info.get("cutout_data_url") or character_info.get("image_data_url") or ""

            if (
                init_image_data_url
                and not effective_mask
                and not edit_specialized
                and auto_edit
                and use_comp_mode not in ("blend", "spatial", "spatial_placed")
                and not use_fusion
            ):
                on_llm(6, "AIが画像から変更部位を自動検出中…")
                det = detect_edit_regions_via_vision(
                    cfg["ollama_url"],
                    llm,
                    user_text,
                    init_image_data_url,
                    target_part="auto",
                    cancel_event=cancel_ev,
                    on_progress=on_llm,
                )
                if cancel_ev.is_set():
                    return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}

                if det.get("detected") and det.get("boxes"):
                    auto_mask_url, is_full = build_mask_from_boxes(
                        init_image_data_url,
                        det["boxes"],
                        expand_ratio=0.10,
                        allow_full_fallback=True,
                    )
                    rec_denoise = float(det.get("denoise", use_denoise))
                    if auto_mask_url:
                        effective_mask = auto_mask_url
                        auto_masked = True
                        effective_denoise = round(max(0.45, min(0.95, rec_denoise)), 2)
                    else:
                        effective_denoise = round(max(0.35, min(0.88, rec_denoise)), 2)

                    auto_detect_info = {
                        "reason": det.get("reason") or ("全体を自然に改変" if is_full else "変更部位を自動検出"),
                        "denoise": effective_denoise,
                        "masked": auto_masked,
                        "is_full": is_full,
                    }

            should_erase_bg = (
                bool(erase_masked_bg)
                and use_comp_mode != "blend"
                and bool(effective_mask)
                and (not auto_masked or use_fusion or use_comp_mode == "repose")
            )

            prompt_family = model_family
            if edit_specialized and init_image_data_url and not effective_mask:
                prompt_family = "QWEN_EDIT" if model_family == "QWEN_EDIT" else "KONTEXT"

            prompt_res = make_prompt(
                cfg["ollama_url"],
                llm,
                user_text,
                style,
                memory_mode,
                model_family=prompt_family,
                think_level=t_level,
                history=chat_history,
                image_data_url=init_image_data_url,
                has_mask=bool(effective_mask),
                character_info=character_info,
                composite_mode=use_comp_mode,
                real_anime_fusion=use_fusion,
                has_ref_character_image=bool(ref_char_img_url),
                on_progress=on_llm,
                cancel_event=cancel_ev,
            )
            if cancel_ev.is_set():
                return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}

            eng_prompt = prompt_res["prompt"]
            gen_state["llm_pct"] = 100
            gen_state["llm_msg"] = "完了"

            result = generate_image(
                cfg["comfy_url"],
                ckpt,
                eng_prompt,
                w,
                h,
                OUTPUTS_DIR,
                lora=use_lora,
                lora_strength=use_strength,
                vram_gb=comfy_info.get("vram_gb", 0.0),
                init_image_data_url=init_image_data_url,
                ref_character_image_data_url=ref_char_img_url,
                mask_data_url=effective_mask,
                denoise=effective_denoise,
                auto_masked=auto_masked,
                hires_fix=use_hires,
                erase_masked_bg=should_erase_bg,
                crop_stitch=use_crop_stitch,
                composite_mode=use_comp_mode,
                real_anime_fusion=use_fusion,
                on_progress=on_img,
                cancel_event=cancel_ev,
                auto_save=False,
            )
            if memory_mode == "handoff" and not cancel_ev.is_set():
                free_memory(cfg["comfy_url"])

            if cancel_ev.is_set() or result.get("cancelled"):
                return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}

            if result.get("ok"):
                emode = result.get("edit_mode", "txt2img")
                tag_map = {
                    "spatial_2ref": "[✨ 空間融合・2枚同時参照]",
                    "spatial_fusion": "[✨ 空間融合]",
                    "native_edit": "[ネイティブ編集]",
                    "composite_blend": "[2枚合成・馴染ませ]",
                    "fusion_inpaint": "[リアル×アニメ融合]",
                    "auto_inpaint": "[AI自動部分修正]",
                    "inpaint": "[部分修正]",
                    "img2img": "[画像改変]",
                    "txt2img": "[作画指示]",
                }
                tag = tag_map.get(emode, "[作画指示]")
                if character_info:
                    tag += f"[キャラ: {character_info.get('name', '')}]"
                chat_history.append({"role": "user", "content": f"{tag} {user_text}"})
                chat_history.append({"role": "assistant", "content": f"[画像を生成しました] 使用した英語プロンプト: {eng_prompt}"})
                if len(chat_history) > MAX_HISTORY:
                    del chat_history[:-MAX_HISTORY]

            result["english_prompt"] = eng_prompt
            result["thinking"] = prompt_res.get("thinking", "")
            result["checkpoint"] = ckpt
            result["lora"] = use_lora
            result["lora_strength"] = use_strength
            result["memory_mode"] = memory_mode
            result["think_level"] = t_level
            result["applied_denoise"] = result.get("applied_denoise", effective_denoise)
            result["auto_detect"] = auto_detect_info
            result["character_name"] = character_info.get("name", "") if character_info else ""
            result["composite_mode"] = use_comp_mode
            result["real_anime_fusion"] = use_fusion
            result["history_count"] = len(chat_history)
            return result
        except RequestCancelled:
            return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}
        except Exception as e:
            if cancel_ev.is_set():
                return {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"}
            return {"ok": False, "error": str(e)}
        finally:
            _unregister_cancel_token(cancel_ev)
            gen_state["busy"] = False


def main() -> None:
    global _main_window
    ensure_dirs()
    ensure_characters_dir()
    auto_sort_all()
    cfg = load_config()
    start_ollama(cfg["ollama_url"])
    start_comfy(cfg["comfy_url"])

    api = LCSApi()
    html_path = resource_path(os.path.join("ui", "index.html"))
    file_url = f"file:///{html_path.replace(os.sep, '/')}"

    _main_window = webview.create_window(
        title=f"Local Canvas Studio (LCS v{APP_VERSION})",
        url=file_url,
        js_api=api,
        width=1280,
        height=820,
        min_size=(960, 640),
        background_color="#0f1115",
        text_select=True,
    )
    _main_window.events.closed += _on_window_closed
    webview.start()


if __name__ == "__main__":
    main()
