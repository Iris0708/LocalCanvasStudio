import base64
import datetime
import http.server
import io
import mimetypes
import os
import re
import shutil
import socketserver
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
import webview

from config import (
    load_config,
    save_config,
    ensure_dirs,
    normalize_video_resolution,
    clamp_video_timeout,
    MODELS_DIR,
    DIFFUSION_MODELS_DIR,
    LORAS_DIR,
    TEXT_ENCODERS_DIR,
    VAE_DIR,
    OUTPUTS_DIR,
    TMP_VIDEOS_DIR,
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
    make_video_prompt,
    make_outpaint_prompt,
    unload_llm_model,
    detect_edit_regions_via_vision,
    extract_character_profile,
)
from comfy_client import (
    check_comfy,
    generate_image,
    generate_video,
    postprocess_video_ffmpeg,
    normalize_video_frames,
    needs_aspect_outpaint,
    pick_outpaint_image_model,
    outpaint_frame_to_aspect,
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
    is_video_family,
)
from video_utils import (
    find_ffmpeg,
    get_video_info,
    extract_last_frame,
    concat_videos,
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
    check_model_packs_updates,
    start_edit_pack_download,
    cancel_edit_pack_download,
    get_comfy_update_state,
    check_comfy_update,
    start_comfy_update,
)

gen_state = {
    "busy": False,
    "llm_pct": 0,
    "llm_msg": "待機中",
    "img_pct": 0,
    "img_msg": "待機中",
    "video_job": {
        "job_id": "",
        "status": "idle",       # idle / running / done / error / cancelled
        "task_type": "",        # generate / concat / postprocess
        "result": None,
    },
}

chat_history: list[dict] = []
_main_window = None
_video_server = None
_video_server_port = 0

_cancel_lock = threading.Lock()
_active_cancel_events: list[threading.Event] = []


# ===== ローカル一時動画配信サーバー（<video> Rangeシーク対応） =====
class _RangeVideoHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _resolve_file(self) -> str:
        parsed = urllib.parse.urlparse(self.path)
        if not parsed.path.startswith("/videos/"):
            return ""
        rel = urllib.parse.unquote(parsed.path[len("/videos/"):])
        fname = os.path.basename(rel)
        if not fname:
            return ""
        fpath = os.path.join(TMP_VIDEOS_DIR, fname)
        return fpath if os.path.isfile(fpath) else ""

    def do_HEAD(self):
        fpath = self._resolve_file()
        if not fpath:
            self.send_error(404)
            return
        size = os.path.getsize(fpath)
        ctype = mimetypes.guess_type(fpath)[0] or "video/mp4"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

    def do_GET(self):
        fpath = self._resolve_file()
        if not fpath:
            self.send_error(404)
            return
        size = os.path.getsize(fpath)
        ctype = mimetypes.guess_type(fpath)[0] or "video/mp4"
        range_hdr = self.headers.get("Range")

        start = 0
        end = size - 1
        status = 200
        if range_hdr:
            m = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(size - 1, int(m.group(2)))
                if start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = 206

        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Access-Control-Allow-Origin", "*")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()

        try:
            with open(fpath, "rb") as f:
                f.seek(start)
                remain = length
                while remain > 0:
                    chunk = f.read(min(65536, remain))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remain -= len(chunk)
        except Exception:
            pass


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _start_local_video_server() -> int:
    global _video_server, _video_server_port
    if _video_server is not None and _video_server_port > 0:
        return _video_server_port
    ensure_dirs()
    try:
        srv = _ThreadingHTTPServer(("127.0.0.1", 0), _RangeVideoHandler)
        _video_server = srv
        _video_server_port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return _video_server_port
    except Exception:
        return 0


def _make_video_play_url(local_mp4_path: str, fallback_url: str = "") -> str:
    if _video_server_port > 0 and local_mp4_path and os.path.isfile(local_mp4_path):
        fname = urllib.parse.quote(os.path.basename(local_mp4_path))
        return f"http://127.0.0.1:{_video_server_port}/videos/{fname}?t={int(time.time())}"
    return fallback_url


def _cleanup_old_tmp_videos(max_age_days: int = 3) -> None:
    if not os.path.isdir(TMP_VIDEOS_DIR):
        return
    cutoff = time.time() - (max_age_days * 86400)
    for fname in os.listdir(TMP_VIDEOS_DIR):
        fpath = os.path.join(TMP_VIDEOS_DIR, fname)
        try:
            if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                os.remove(fpath)
        except Exception:
            pass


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
    try:
        if _video_server is not None:
            _video_server.shutdown()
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
        return {"ok": True, "config": load_config()}

    def get_gen_state(self) -> dict:
        st = dict(gen_state)
        st["video_job"] = dict(gen_state.get("video_job") or {})
        return st

    def clear_video_job(self) -> dict:
        if not gen_state.get("busy"):
            gen_state["video_job"] = {
                "job_id": "",
                "status": "idle",
                "task_type": "",
                "result": None,
            }
        return {"ok": True}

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

    # ===== アプリ更新・ComfyUI更新・モデルパック更新確認＆自動適用 API =====
    def get_app_info(self) -> dict:
        cfg = load_config()
        last_seen = str(cfg.get("last_seen_version") or "").strip()
        if not last_seen:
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
            "comfy_update": get_comfy_update_state(),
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

    def get_comfy_update(self) -> dict:
        return {"ok": True, **get_comfy_update_state()}

    def check_comfy_engine_update(self) -> dict:
        return check_comfy_update()

    def start_comfy_engine_update(self) -> dict:
        if gen_state.get("busy"):
            return {"ok": False, "error": "生成処理の実行中は ComfyUI を更新できません。完了または停止してからお試しください。"}
        cfg = load_config()

        def _before() -> None:
            try:
                _trigger_cancel_all(cfg.get("comfy_url", ""))
            except Exception:
                pass
            try:
                stop_all()
            except Exception:
                pass

        def _after() -> None:
            try:
                start_ollama(cfg["ollama_url"])
                start_comfy(cfg["comfy_url"])
            except Exception:
                pass

        return start_comfy_update(on_before_update=_before, on_after_update=_after)

    def check_all_updates(self, repo_str: str = "") -> dict:
        cfg = load_config()
        target_repo = (repo_str or "").strip() or cfg.get("github_repo", "")
        app_res = check_for_update(target_repo)
        comfy_res = check_comfy_update()
        packs_res = check_model_packs_updates()
        return {
            "ok": True,
            "update": app_res,
            "comfy_update": comfy_res,
            "edit_packs": packs_res,
        }

    def open_url(self, url: str) -> dict:
        target = (url or "").strip()
        if target.startswith(("http://", "https://")):
            webbrowser.open(target)
            return {"ok": True}
        return {"ok": False, "error": "不正なURLです。"}

    def get_edit_packs(self) -> dict:
        return {"ok": True, **get_edit_packs_status()}

    def check_edit_packs_update(self) -> dict:
        return check_model_packs_updates()

    def start_edit_pack_install(self, pack_id: str, force_update: bool = False) -> dict:
        cfg = load_config()

        def _after_dl(_model_filename: str) -> None:
            try:
                auto_sort_all()
                restart_all(cfg["ollama_url"], cfg["comfy_url"])
            except Exception:
                pass

        return start_edit_pack_download(pack_id, on_complete=_after_dl, force_update=bool(force_update))

    def cancel_edit_pack_install(self) -> dict:
        return cancel_edit_pack_download()

    # ===== 画像・動画の手動保存 API =====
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

    def save_video(self, video_path: str, filename_hint: str = "") -> dict:
        if not video_path or not os.path.isfile(video_path):
            return {"ok": False, "error": "保存する動画ファイルが見つかりませんでした。"}
        try:
            os.makedirs(OUTPUTS_DIR, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            prefix = "lcs_video"
            if filename_hint:
                safe_hint = "".join(c for c in filename_hint if c.isalnum() or c in ("-", "_"))[:24]
                if safe_hint:
                    prefix = f"lcs_video_{safe_hint}"

            fname = f"{prefix}_{stamp}.mp4"
            save_path = os.path.join(OUTPUTS_DIR, fname)
            seq = 2
            while os.path.exists(save_path):
                fname = f"{prefix}_{stamp}_{seq}.mp4"
                save_path = os.path.join(OUTPUTS_DIR, fname)
                seq += 1

            shutil.copy2(video_path, save_path)
            return {
                "ok": True,
                "saved_path": save_path,
                "filename": fname,
            }
        except Exception as e:
            return {"ok": False, "error": f"動画の保存に失敗しました: {e}"}

    # ===== 動画生成・5秒リレー延長・連結・高画質化/補間 API =====
    def extract_video_last_frame(self, video_path: str) -> dict:
        if not video_path or not os.path.isfile(video_path):
            return {"ok": False, "error": "対象の動画ファイルが見つかりません。"}
        ensure_dirs()
        out_png = os.path.join(TMP_VIDEOS_DIR, f"lcs_lastframe_{int(time.time() * 1000)}.png")
        res = extract_last_frame(video_path, out_png)
        if not res.get("ok"):
            return res
        try:
            with open(out_png, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            return {
                "ok": True,
                "frame_path": out_png,
                "image_data_url": f"data:image/png;base64,{b64}",
            }
        except Exception as e:
            return {"ok": False, "error": f"抽出したフレームの読み込みに失敗しました: {e}"}

    def start_video_generate(
        self,
        user_text: str,
        width: int = 0,
        height: int = 0,
        frames: int = 0,
        fps: int = 24,
        steps: int = 20,
        timeout_sec: int = 0,
        video_model: str = "",
        think_level: str = "",
        audio_enabled: bool = True,
        start_image_data_url: str = "",
        start_image_path: str = "",
        character_id: str = "",
        use_character_as_start: bool = False,
        extend_from_video_path: str = "",
    ) -> dict:
        if gen_state.get("busy"):
            return {"ok": False, "error": "別の生成処理が実行中です。完了または停止してからお試しください。"}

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

        v_model = (video_model or "").strip() or (cfg.get("video_model") or "").strip()
        if not v_model:
            for m in comfy_info.get("models", []):
                if m.get("is_video_model") or is_video_family(m.get("family", "")):
                    v_model = m["name"]
                    break
        if not v_model:
            return {
                "ok": False,
                "error": "MiniMax H3 動画モデルがまだ導入されていません。左上のランプ → セットアップ画面から「MiniMax H3 (INT8軽量版)」を導入してください。",
            }

        req_w = int(width) if width else int(cfg.get("video_width", 864))
        req_h = int(height) if height else int(cfg.get("video_height", 480))
        norm_w, norm_h = normalize_video_resolution(req_w, req_h)
        norm_frames = normalize_video_frames(int(frames) if frames else int(cfg.get("video_frames", 124)))
        use_fps = int(fps) if fps else int(cfg.get("video_fps", 24))
        use_steps = int(steps) if steps else int(cfg.get("video_steps", 20))
        use_timeout = clamp_video_timeout(int(timeout_sec) if timeout_sec else int(cfg.get("video_timeout_sec", 1800)))
        t_level = think_level or cfg.get("think_level", "medium")
        use_audio = bool(audio_enabled)

        job_id = f"vid_{uuid.uuid4().hex[:10]}"
        gen_state.update({
            "busy": True,
            "llm_pct": 0,
            "llm_msg": "動画プロンプト準備中…",
            "img_pct": 0,
            "img_msg": "LLMの変換・VRAM解放待ち",
            "video_job": {
                "job_id": job_id,
                "status": "running",
                "task_type": "generate",
                "result": None,
            },
        })

        def _worker():
            cancel_ev = _register_cancel_token()

            def on_llm(pct: int, msg: str) -> None:
                if not cancel_ev.is_set():
                    gen_state["llm_pct"] = pct
                    gen_state["llm_msg"] = msg

            def on_vid(pct: int, msg: str) -> None:
                if not cancel_ev.is_set():
                    gen_state["img_pct"] = pct
                    gen_state["img_msg"] = msg

            try:
                eff_start_data_url = start_image_data_url or ""
                eff_start_path = start_image_path or ""
                is_extension = False

                if extend_from_video_path and os.path.isfile(extend_from_video_path) and not eff_start_path and not eff_start_data_url:
                    on_llm(3, "前の動画から最終フレームを抽出中…")
                    ext_png = os.path.join(TMP_VIDEOS_DIR, f"lcs_ext_{int(time.time() * 1000)}.png")
                    ext_res = extract_last_frame(extend_from_video_path, ext_png)
                    if not ext_res.get("ok"):
                        raise RuntimeError(ext_res.get("error", "最終フレーム抽出に失敗しました。"))
                    eff_start_path = ext_png
                    is_extension = True
                    try:
                        with open(ext_png, "rb") as f:
                            eff_start_data_url = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
                    except Exception:
                        pass

                char_info = None
                if (character_id or "").strip():
                    char_info = get_character_by_id(
                        character_id.strip(),
                        include_full_image=bool(use_character_as_start and not eff_start_data_url and not eff_start_path),
                    )
                    if char_info and use_character_as_start and not eff_start_data_url and not eff_start_path:
                        eff_start_data_url = char_info.get("image_data_url") or char_info.get("cutout_data_url") or ""

                has_start = bool(eff_start_data_url or (eff_start_path and os.path.isfile(eff_start_path)))
                dur_sec = round(norm_frames / float(max(1, use_fps)), 1)

                # アスペクト比が違う場合は自動で余白補完（アウトペインティング）を行う
                need_outpaint = has_start and needs_aspect_outpaint(
                    norm_w, norm_h, image_data_url=eff_start_data_url, image_path=eff_start_path
                )
                outpaint_model = ""
                outpaint_prompt = ""
                if need_outpaint:
                    outpaint_model, outpaint_fam = pick_outpaint_image_model(
                        comfy_info.get("models", []), cfg.get("checkpoint", "")
                    )
                    if outpaint_model:
                        on_llm(6, "比率差を検知：余白補完用の背景プロンプトを作成中…")
                        outpaint_prompt = make_outpaint_prompt(
                            base_url=cfg["ollama_url"],
                            model=llm,
                            start_image_data_url=eff_start_data_url,
                            target_w=norm_w,
                            target_h=norm_h,
                            user_text=user_text,
                            model_family=outpaint_fam,
                            on_progress=on_llm,
                            cancel_event=cancel_ev,
                        )

                prompt_res = make_video_prompt(
                    base_url=cfg["ollama_url"],
                    model=llm,
                    user_text=user_text,
                    duration_sec=dur_sec,
                    has_start_image=has_start,
                    start_image_data_url=eff_start_data_url,
                    audio_enabled=use_audio,
                    character_info=char_info,
                    think_level=t_level,
                    history=chat_history,
                    on_progress=on_llm,
                    cancel_event=cancel_ev,
                )
                if cancel_ev.is_set():
                    gen_state["video_job"] = {
                        "job_id": job_id,
                        "status": "cancelled",
                        "task_type": "generate",
                        "result": {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"},
                    }
                    return

                eng_prompt = prompt_res["prompt"]
                gen_state["llm_pct"] = 100
                gen_state["llm_msg"] = "完了（VRAM解放済）"

                unload_llm_model(cfg["ollama_url"], llm)
                time.sleep(0.8)

                used_outpaint_ai = False
                if need_outpaint:
                    on_vid(3, f"元絵の比率を維持して余白を補完中 ({norm_w}×{norm_h})…")
                    out_res = outpaint_frame_to_aspect(
                        base_url=cfg["comfy_url"],
                        model_name=outpaint_model,
                        prompt=outpaint_prompt,
                        target_w=norm_w,
                        target_h=norm_h,
                        tmp_dir=TMP_VIDEOS_DIR,
                        image_data_url=eff_start_data_url,
                        image_path=eff_start_path,
                        vram_gb=comfy_info.get("vram_gb", 0.0),
                        on_progress=lambda p, m: on_vid(min(16, max(4, int(4 + p * 0.12))), f"[余白自動補完] {m}"),
                        cancel_event=cancel_ev,
                    )
                    if cancel_ev.is_set() or out_res.get("cancelled"):
                        gen_state["video_job"] = {
                            "job_id": job_id,
                            "status": "cancelled",
                            "task_type": "generate",
                            "result": {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"},
                        }
                        return
                    if out_res.get("ok") and out_res.get("frame_path"):
                        eff_start_path = out_res["frame_path"]
                        eff_start_data_url = out_res.get("image_data_url", eff_start_data_url)
                        used_outpaint_ai = bool(out_res.get("used_ai"))

                res = generate_video(
                    base_url=cfg["comfy_url"],
                    model_name=v_model,
                    prompt=eng_prompt,
                    width=norm_w,
                    height=norm_h,
                    frames=norm_frames,
                    tmp_dir=TMP_VIDEOS_DIR,
                    fps=use_fps,
                    steps=use_steps,
                    timeout_sec=use_timeout,
                    start_image_data_url=eff_start_data_url if not eff_start_path else "",
                    start_image_path=eff_start_path,
                    audio_enabled=use_audio,
                    vram_gb=comfy_info.get("vram_gb", 0.0),
                    on_progress=on_vid,
                    cancel_event=cancel_ev,
                )
                if cancel_ev.is_set() or res.get("cancelled"):
                    gen_state["video_job"] = {
                        "job_id": job_id,
                        "status": "cancelled",
                        "task_type": "generate",
                        "result": {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"},
                    }
                    return

                if not res.get("ok"):
                    gen_state["video_job"] = {
                        "job_id": job_id,
                        "status": "error",
                        "task_type": "generate",
                        "result": res,
                    }
                    return

                local_mp4 = res.get("video_path", "")
                play_url = _make_video_play_url(local_mp4, res.get("view_url", ""))
                vinfo = get_video_info(local_mp4)
                res["play_url"] = play_url
                res["duration"] = vinfo.get("duration") or dur_sec
                res["has_audio"] = vinfo.get("has_audio", use_audio)
                res["english_prompt"] = eng_prompt
                res["thinking"] = prompt_res.get("thinking", "")
                res["video_model"] = v_model
                res["user_text"] = user_text
                res["is_extension"] = is_extension or bool(extend_from_video_path)
                res["outpainted"] = used_outpaint_ai
                res["character_name"] = char_info.get("name", "") if char_info else ""
                res["saved"] = False
                res["saved_path"] = ""

                mode_tag = "[🎬 動画延長・I2V]" if res["is_extension"] else ("[🎬 動画生成・I2V]" if has_start else "[🎬 動画生成・T2V]")
                if char_info:
                    mode_tag += f"[キャラ: {char_info.get('name', '')}]"
                chat_history.append({"role": "user", "content": f"{mode_tag} {user_text}"})
                chat_history.append({"role": "assistant", "content": f"[動画を生成しました ({norm_w}x{norm_h} / {res['duration']}秒)] プロンプト: {eng_prompt}"})
                res["history_count"] = len(chat_history)

                gen_state["video_job"] = {
                    "job_id": job_id,
                    "status": "done",
                    "task_type": "generate",
                    "result": res,
                }
            except RequestCancelled:
                gen_state["video_job"] = {
                    "job_id": job_id,
                    "status": "cancelled",
                    "task_type": "generate",
                    "result": {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"},
                }
            except Exception as e:
                gen_state["video_job"] = {
                    "job_id": job_id,
                    "status": "error",
                    "task_type": "generate",
                    "result": {"ok": False, "error": str(e)},
                }
            finally:
                _unregister_cancel_token(cancel_ev)
                gen_state["busy"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True, "job_id": job_id}
    def start_concat_videos(self, video_paths: list[str]) -> dict:
        if gen_state.get("busy"):
            return {"ok": False, "error": "別の処理が実行中です。完了してからお試しください。"}
        valid = [p for p in (video_paths or []) if p and os.path.isfile(p)]
        if len(valid) < 2:
            return {"ok": False, "error": "連結するには 2 本以上の動画クリップが必要です。"}

        job_id = f"cat_{uuid.uuid4().hex[:10]}"
        gen_state.update({
            "busy": True,
            "llm_pct": 100,
            "llm_msg": "連結準備完了",
            "img_pct": 15,
            "img_msg": f"{len(valid)}本の動画を連結中…",
            "video_job": {
                "job_id": job_id,
                "status": "running",
                "task_type": "concat",
                "result": None,
            },
        })

        def _worker():
            try:
                ensure_dirs()
                out_mp4 = os.path.join(TMP_VIDEOS_DIR, f"lcs_concat_{int(time.time())}.mp4")
                res = concat_videos(valid, out_mp4, allow_reencode=True)
                if not res.get("ok"):
                    gen_state["video_job"] = {
                        "job_id": job_id,
                        "status": "error",
                        "task_type": "concat",
                        "result": res,
                    }
                    return
                vinfo = get_video_info(out_mp4)
                gen_state["img_pct"] = 100
                gen_state["img_msg"] = "動画の連結が完了しました"
                gen_state["video_job"] = {
                    "job_id": job_id,
                    "status": "done",
                    "task_type": "concat",
                    "result": {
                        "ok": True,
                        "video_path": out_mp4,
                        "play_url": _make_video_play_url(out_mp4),
                        "width": vinfo.get("width", 0),
                        "height": vinfo.get("height", 0),
                        "fps": vinfo.get("fps", 24),
                        "duration": vinfo.get("duration", 0),
                        "has_audio": vinfo.get("has_audio", True),
                        "clip_count": len(valid),
                        "concat_mode": res.get("mode", "copy"),
                        "mode": "concat",
                        "saved": False,
                        "saved_path": "",
                    },
                }
            except Exception as e:
                gen_state["video_job"] = {
                    "job_id": job_id,
                    "status": "error",
                    "task_type": "concat",
                    "result": {"ok": False, "error": str(e)},
                }
            finally:
                gen_state["busy"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True, "job_id": job_id}

    def start_postprocess_video(
        self,
        video_path: str,
        scale: int = 2,
        target_fps: int = 0,
        style: str = "anime",
        res_mode: str = "scale",
        target_width: int = 0,
        target_height: int = 0,
    ) -> dict:
        if gen_state.get("busy"):
            return {"ok": False, "error": "別の処理が実行中です。完了してからお試しください。"}
        if not video_path or not os.path.isfile(video_path):
            return {"ok": False, "error": "対象の動画ファイルが見つかりません。"}

        use_mode = (res_mode or "scale").strip().lower()
        use_scale = int(scale) if scale else 1
        use_fps = int(target_fps) if target_fps else 0
        use_style = (style or "anime").strip()
        use_tw = int(target_width) if target_width else 0
        use_th = int(target_height) if target_height else 0

        no_res_change = (use_mode == "keep") or (use_mode == "scale" and use_scale <= 1) or (use_mode == "custom" and use_tw <= 0 and use_th <= 0)
        if no_res_change and use_fps <= 0:
            return {"ok": False, "error": "解像度変更またはフレーム補間のいずれかを有効にしてください。"}

        job_id = f"pp_{uuid.uuid4().hex[:10]}"
        gen_state.update({
            "busy": True,
            "llm_pct": 100,
            "llm_msg": "高画質化・補間モード",
            "img_pct": 10,
            "img_msg": "高画質化・フレーム補間を開始しています…",
            "video_job": {
                "job_id": job_id,
                "status": "running",
                "task_type": "postprocess",
                "result": None,
            },
        })

        def _worker():
            cancel_ev = _register_cancel_token()

            def on_prog(pct: int, msg: str) -> None:
                if not cancel_ev.is_set():
                    gen_state["img_pct"] = pct
                    gen_state["img_msg"] = msg

            try:
                ensure_dirs()
                out_mp4 = os.path.join(TMP_VIDEOS_DIR, f"lcs_up_{int(time.time())}.mp4")
                res = postprocess_video_ffmpeg(
                    input_mp4=video_path,
                    output_mp4=out_mp4,
                    scale=use_scale,
                    target_fps=use_fps,
                    style=use_style,
                    res_mode=use_mode,
                    target_width=use_tw,
                    target_height=use_th,
                    on_progress=on_prog,
                    cancel_event=cancel_ev,
                )
                if cancel_ev.is_set() or res.get("cancelled"):
                    gen_state["video_job"] = {
                        "job_id": job_id,
                        "status": "cancelled",
                        "task_type": "postprocess",
                        "result": {"ok": False, "cancelled": True, "error": "ユーザーにより処理が停止されました。"},
                    }
                    return
                if not res.get("ok"):
                    gen_state["video_job"] = {
                        "job_id": job_id,
                        "status": "error",
                        "task_type": "postprocess",
                        "result": res,
                    }
                    return

                vinfo = get_video_info(out_mp4)
                gen_state["video_job"] = {
                    "job_id": job_id,
                    "status": "done",
                    "task_type": "postprocess",
                    "result": {
                        "ok": True,
                        "video_path": out_mp4,
                        "play_url": _make_video_play_url(out_mp4),
                        "width": vinfo.get("width", 0),
                        "height": vinfo.get("height", 0),
                        "fps": vinfo.get("fps", use_fps or 24),
                        "duration": vinfo.get("duration", 0),
                        "has_audio": vinfo.get("has_audio", True),
                        "scale": use_scale,
                        "target_fps": use_fps,
                        "style": use_style,
                        "res_mode": use_mode,
                        "mode": "postprocess",
                        "saved": False,
                        "saved_path": "",
                    },
                }
            except Exception as e:
                gen_state["video_job"] = {
                    "job_id": job_id,
                    "status": "error",
                    "task_type": "postprocess",
                    "result": {"ok": False, "error": str(e)},
                }
            finally:
                _unregister_cancel_token(cancel_ev)
                gen_state["busy"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True, "job_id": job_id}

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
            "character_count": len(chars),
            "ffmpeg_available": bool(find_ffmpeg(auto_download=False)),
            "video_server_port": _video_server_port,
            "models_dir": MODELS_DIR,
            "loras_dir": LORAS_DIR,
            "outputs_dir": OUTPUTS_DIR,
            "tmp_videos_dir": TMP_VIDEOS_DIR,
            "characters_dir": CHARACTERS_DIR,
            "engines_dir": ENGINES_DIR,
            "comfy_dir": COMFY_DIR,
            "setup": get_setup_state(),
            "cutout": get_cutout_engine_status(),
            "edit_packs": get_edit_packs_status(),
            "comfy_update": get_comfy_update_state(),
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
            "tmp_videos": TMP_VIDEOS_DIR,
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

            # ===== 通常モデル向け 2ステップ別ポーズ合成 =====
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
    _cleanup_old_tmp_videos(max_age_days=3)
    _start_local_video_server()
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
