import base64
import collections
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from config import OUTPUTS_DIR, ensure_dirs

CHARACTERS_DIR = os.path.join(os.path.dirname(OUTPUTS_DIR), "characters")
ENGINES_DIR = os.path.join(os.path.dirname(OUTPUTS_DIR), "engines")
REMBG_MODELS_DIR = os.path.join(ENGINES_DIR, "rembg_models")
META_PATH = os.path.join(CHARACTERS_DIR, "characters.json")

_cached_engine_python: str = ""
_last_engine_scan_at: float = 0.0
_ENGINE_SCAN_INTERVAL = 15.0

_cached_rembg_python: str = ""
_last_rembg_probe_at: float = 0.0
_REMBG_PROBE_INTERVAL = 20.0

_install_lock = threading.Lock()
_rembg_install_state: dict = {
    "busy": False,
    "progress": 0,
    "message": "待機中",
    "error": "",
    "done": False,
}


def ensure_characters_dir() -> None:
    ensure_dirs()
    os.makedirs(CHARACTERS_DIR, exist_ok=True)


def _decode_data_url(data_url: str) -> bytes:
    raw = data_url.split(",", 1)[-1] if "," in data_url else data_url
    return base64.b64decode(raw)


def _pil_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=90)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _load_meta() -> list[dict]:
    ensure_characters_dir()
    if not os.path.isfile(META_PATH):
        return []
    try:
        with open(META_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_meta(items: list[dict]) -> None:
    ensure_characters_dir()
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def _creation_flags() -> int:
    return 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW


def _rembg_env() -> dict:
    os.makedirs(REMBG_MODELS_DIR, exist_ok=True)
    env = os.environ.copy()
    env["U2NET_HOME"] = REMBG_MODELS_DIR
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    return env


def _set_install_state(**kwargs) -> None:
    with _install_lock:
        _rembg_install_state.update(kwargs)


def _find_engine_python_candidates() -> list[str]:
    """lcs_data/engines 内の Python のみを探索（配布環境のポータブル性を維持）"""
    candidates: list[str] = []
    seen = set()

    def add(p: str) -> None:
        if not p:
            return
        norm = os.path.normcase(os.path.abspath(p))
        if norm not in seen and os.path.isfile(p):
            seen.add(norm)
            candidates.append(p)

    if os.path.isdir(ENGINES_DIR):
        preferred: list[str] = []
        others: list[str] = []
        for root, dirs, files in os.walk(ENGINES_DIR):
            rel = os.path.relpath(root, ENGINES_DIR)
            depth = 0 if rel == "." else rel.count(os.sep) + 1
            if depth > 4:
                dirs[:] = []
                continue
            for fn in files:
                if fn.lower() in ("python.exe", "python3"):
                    full = os.path.join(root, fn)
                    low = full.lower()
                    if "python_embeded" in low or os.path.join("venv", "scripts") in low:
                        preferred.append(full)
                    else:
                        others.append(full)
        for p in preferred + others:
            add(p)

    return candidates


def _find_engine_python(force: bool = False) -> str:
    global _cached_engine_python, _last_engine_scan_at

    if not force and _cached_engine_python and os.path.isfile(_cached_engine_python):
        return _cached_engine_python

    now = time.time()
    if not force and (now - _last_engine_scan_at) < _ENGINE_SCAN_INTERVAL:
        return _cached_engine_python
    _last_engine_scan_at = now

    cands = _find_engine_python_candidates()
    _cached_engine_python = cands[0] if cands else ""
    return _cached_engine_python


def _probe_rembg_in_python(py: str) -> bool:
    """find_spec を使い DLL ロードを伴わずに高速確認する"""
    check_code = (
        "import importlib.util\n"
        "ok = bool(importlib.util.find_spec('rembg') and importlib.util.find_spec('onnxruntime'))\n"
        "print('OK' if ok else 'NO')\n"
    )
    try:
        proc = subprocess.run(
            [py, "-c", check_code],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=_creation_flags(),
            env=_rembg_env(),
        )
        return proc.returncode == 0 and "OK" in (proc.stdout or "")
    except Exception:
        return False


def _find_rembg_python(force: bool = False) -> str:
    global _cached_rembg_python, _last_rembg_probe_at

    if not force and _cached_rembg_python and os.path.isfile(_cached_rembg_python):
        return _cached_rembg_python

    now = time.time()
    if not force and (now - _last_rembg_probe_at) < _REMBG_PROBE_INTERVAL:
        return ""
    _last_rembg_probe_at = now

    for py in _find_engine_python_candidates():
        if _probe_rembg_in_python(py):
            _cached_rembg_python = py
            return py
    _cached_rembg_python = ""
    return ""


def _is_anime_model_downloaded() -> bool:
    if not os.path.isdir(REMBG_MODELS_DIR):
        return False
    try:
        for fn in os.listdir(REMBG_MODELS_DIR):
            low = fn.lower()
            if low.endswith(".onnx") and ("anime" in low or "isnet" in low):
                return True
    except Exception:
        pass
    return False


def get_cutout_engine_status() -> dict:
    """UI 表示用の AI 背景切り抜きエンジン状態"""
    eng_py = _find_engine_python()
    rembg_py = _find_rembg_python()
    model_ok = _is_anime_model_downloaded()
    with _install_lock:
        inst = dict(_rembg_install_state)
    return {
        "has_engine_python": bool(eng_py),
        "rembg_ready": bool(rembg_py),
        "model_downloaded": model_ok,
        "ready": bool(rembg_py and model_ok),
        "busy": bool(inst.get("busy")),
        "progress": int(inst.get("progress", 0)),
        "message": str(inst.get("message", "待機中")),
        "error": str(inst.get("error", "")),
        "done": bool(inst.get("done")),
    }


def _install_rembg_worker(py_path: str) -> None:
    global _cached_rembg_python, _last_rembg_probe_at
    env = _rembg_env()
    try:
        # 0. pip の存在確認
        _set_install_state(
            busy=True,
            progress=6,
            message="準備チェック中…",
            error="",
            done=False,
        )
        pip_chk = subprocess.run(
            [py_path, "-m", "pip", "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=_creation_flags(),
            env=env,
        )
        if pip_chk.returncode != 0:
            _set_install_state(
                busy=False,
                progress=0,
                message="導入できませんでした",
                error="ComfyUI内のPythonに pip が見つかりません。「ComfyUIを自動導入」で環境を更新してからもう一度お試しください。",
                done=False,
            )
            return

        # 1. rembg[cpu] インストール（未導入時のみ）
        if not _probe_rembg_in_python(py_path):
            _set_install_state(
                progress=15,
                message="1/2: AI切り抜きエンジン（CPU安全版）を導入中…（初回のみ数分かかります）",
            )
            cmd = [
                py_path,
                "-m",
                "pip",
                "install",
                "--no-input",
                "--no-warn-script-location",
                "rembg[cpu]",
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=_creation_flags(),
                env=env,
            )
            tail_lines: collections.deque[str] = collections.deque(maxlen=20)
            pct = 15
            if proc.stdout is not None:
                for line in proc.stdout:
                    s = line.strip()
                    if not s:
                        continue
                    tail_lines.append(s)
                    low = s.lower()
                    if "collecting " in low and pct < 38:
                        pct += 2
                        _set_install_state(
                            progress=pct,
                            message="1/2: AI切り抜きエンジンの部品を確認中…",
                        )
                    elif "downloading " in low and pct < 56:
                        pct += 3
                        _set_install_state(
                            progress=pct,
                            message="1/2: AI切り抜きエンジンをダウンロード中…",
                        )
                    elif "installing collected packages" in low:
                        pct = max(pct, 60)
                        _set_install_state(
                            progress=pct,
                            message="1/2: 部品を組み込んでいます…（もう少しです）",
                        )
            proc.wait(timeout=600)
            if proc.returncode != 0:
                detail = "\n".join(list(tail_lines)[-5:])
                _set_install_state(
                    busy=False,
                    progress=0,
                    message="インストールに失敗しました",
                    error=f"ネット接続や空き容量を確認してもう一度お試しください。\n({detail})",
                    done=False,
                )
                return

        # 2. アニメ向け切り抜きモデル（isnet-anime）を lcs_data 内に事前取得
        _set_install_state(
            progress=72,
            message="2/2: アニメ用切り抜きモデルを準備中…（初回のみ少し待ちます）",
        )
        dl_code = (
            "from rembg import new_session\n"
            "import onnxruntime\n"
            "new_session('isnet-anime')\n"
            "print('MODEL_OK')\n"
        )
        dl_proc = subprocess.run(
            [py_path, "-c", dl_code],
            capture_output=True,
            text=True,
            timeout=300,
            creationflags=_creation_flags(),
            env=env,
        )

        # キャッシュ更新
        _last_rembg_probe_at = 0.0
        if _probe_rembg_in_python(py_path):
            _cached_rembg_python = py_path
        else:
            _set_install_state(
                busy=False,
                progress=0,
                message="導入確認に失敗しました",
                error="AI切り抜きエンジンの読み込み確認ができませんでした。もう一度お試しください。",
                done=False,
            )
            return

        if dl_proc.returncode != 0 or "MODEL_OK" not in (dl_proc.stdout or ""):
            _set_install_state(
                busy=False,
                progress=100,
                message="本体は導入完了（モデルは初回切り抜き時に自動取得されます）",
                error="",
                done=True,
            )
            return

        _set_install_state(
            busy=False,
            progress=100,
            message="完了！AI高精度切り抜きが使えるようになりました。",
            error="",
            done=True,
        )
    except subprocess.TimeoutExpired:
        _set_install_state(
            busy=False,
            progress=0,
            message="タイムアウトしました",
            error="ダウンロードに時間がかかりすぎました。通信環境を確認してもう一度お試しください。",
            done=False,
        )
    except Exception as e:
        _set_install_state(
            busy=False,
            progress=0,
            message="導入エラーが発生しました",
            error=str(e),
            done=False,
        )


def start_install_rembg() -> dict:
    """ワンクリックで ComfyUI 内の Python へ rembg[cpu] とアニメ用モデルを導入する"""
    with _install_lock:
        if _rembg_install_state.get("busy"):
            return {"ok": True, "already_running": True}

    eng_py = _find_engine_python(force=True)
    if not eng_py:
        return {
            "ok": False,
            "error": "先に左上のランプから「ComfyUIを自動導入」を完了させてください。",
        }

    _set_install_state(
        busy=True,
        progress=3,
        message="導入を開始しています…",
        error="",
        done=False,
    )
    t = threading.Thread(target=_install_rembg_worker, args=(eng_py,), daemon=True)
    t.start()
    return {"ok": True, "started": True}


def _cutout_with_rembg(raw_bytes: bytes, prefer_anime: bool = True) -> Image.Image | None:
    global _cached_rembg_python
    py = _find_rembg_python()
    if not py:
        return None

    helper_code = (
        "import sys\n"
        "from rembg import remove, new_session\n"
        "in_p, out_p, model = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "with open(in_p, 'rb') as f:\n"
        "    data = f.read()\n"
        "out = None\n"
        "if model:\n"
        "    try:\n"
        "        session = new_session(model)\n"
        "        out = remove(data, session=session)\n"
        "    except Exception:\n"
        "        out = None\n"
        "if out is None:\n"
        "    out = remove(data)\n"
        "with open(out_p, 'wb') as f:\n"
        "    f.write(out)\n"
    )

    model_name = "isnet-anime" if prefer_anime else "u2net"
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = os.path.join(tmpdir, "in.png")
            out_path = os.path.join(tmpdir, "out.png")
            Image.open(io.BytesIO(raw_bytes)).convert("RGBA").save(in_path, format="PNG")

            proc = subprocess.run(
                [py, "-c", helper_code, in_path, out_path, model_name],
                capture_output=True,
                timeout=180,
                creationflags=_creation_flags(),
                env=_rembg_env(),
            )
            if proc.returncode != 0 or not os.path.isfile(out_path):
                if proc.returncode != 0:
                    _cached_rembg_python = ""
                return None

            out_img = Image.open(out_path).convert("RGBA")
            w, h = out_img.size
            alpha_hist = out_img.getchannel("A").histogram()
            fg_ratio = sum(alpha_hist[128:]) / float(max(1, w * h))
            if fg_ratio < 0.02 or fg_ratio > 0.99:
                return None
            return out_img
    except Exception:
        return None


def _sample_edge_palette(px, ww: int, wh: int, per_edge_max: int = 4) -> list[tuple[int, int, int]]:
    """上・下・左・右の各辺から代表背景色を均等に採取"""
    sx = max(1, ww // 30)
    sy = max(1, wh // 30)
    edges = [
        [px[x, 0] for x in range(0, ww, sx)],
        [px[x, wh - 1] for x in range(0, ww, sx)],
        [px[0, y] for y in range(0, wh, sy)],
        [px[ww - 1, y] for y in range(0, wh, sy)],
    ]
    palette: list[tuple[int, int, int]] = []
    min_dist_sq = 26 * 26 * 3
    for samples in edges:
        edge_added = 0
        for c in samples:
            if not any(
                (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 + (c[2] - p[2]) ** 2 < min_dist_sq
                for p in palette
            ):
                palette.append(c)
                edge_added += 1
                if edge_added >= per_edge_max:
                    break
    return palette


def _run_floodfill_alpha(
    px,
    ww: int,
    wh: int,
    bg_palette: list[tuple[int, int, int]],
    tol: int,
) -> Image.Image:
    tol_sq = (tol * tol) * 3
    step_tol_sq = (max(6, int(tol * 0.45)) ** 2) * 3

    def is_bg_like(c1: tuple[int, int, int], c_prev: tuple[int, int, int]) -> bool:
        for p in bg_palette:
            dp = (c1[0] - p[0]) ** 2 + (c1[1] - p[1]) ** 2 + (c1[2] - p[2]) ** 2
            if dp <= tol_sq:
                return True
        d_prev = (c1[0] - c_prev[0]) ** 2 + (c1[1] - c_prev[1]) ** 2 + (c1[2] - c_prev[2]) ** 2
        if d_prev <= step_tol_sq:
            for p in bg_palette:
                dp = (c1[0] - p[0]) ** 2 + (c1[1] - p[1]) ** 2 + (c1[2] - p[2]) ** 2
                if dp <= int(tol_sq * 1.18):
                    return True
        return False

    bg_mask = bytearray(ww * wh)
    q = collections.deque()

    for x in range(ww):
        bg_mask[x] = 1
        q.append((x, 0))
        bg_mask[(wh - 1) * ww + x] = 1
        q.append((x, wh - 1))
    for y in range(1, wh - 1):
        bg_mask[y * ww] = 1
        q.append((0, y))
        bg_mask[y * ww + (ww - 1)] = 1
        q.append((ww - 1, y))

    while q:
        cx, cy = q.popleft()
        c_curr = px[cx, cy]
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < ww and 0 <= ny < wh:
                idx = ny * ww + nx
                if bg_mask[idx] == 0 and is_bg_like(px[nx, ny], c_curr):
                    bg_mask[idx] = 1
                    q.append((nx, ny))

    fg_bytes = bytes(0 if b else 255 for b in bg_mask)
    return Image.frombytes("L", (ww, wh), fg_bytes)


def _cutout_fallback_floodfill(
    img: Image.Image,
    tolerance: int = 38,
    subject_box: list | None = None,
) -> Image.Image:
    w, h = img.size
    work_img = img
    scale = 1.0
    if max(w, h) > 1280:
        scale = 1280.0 / float(max(w, h))
        work_img = img.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.LANCZOS)

    ww, wh = work_img.size
    rgb = work_img.convert("RGB")
    px = rgb.load()
    bg_palette = _sample_edge_palette(px, ww, wh, per_edge_max=4)

    base_tol = max(10, min(65, int(round(tolerance * 0.72))))
    fg_alpha = Image.new("L", (ww, wh), 255)
    for factor in (1.0, 0.7, 0.45):
        cand = _run_floodfill_alpha(px, ww, wh, bg_palette, max(8, int(round(base_tol * factor))))
        if subject_box and len(subject_box) >= 4:
            try:
                x1, y1, x2, y2 = [float(v) for v in subject_box[:4]]
                if max(x1, y1, x2, y2) <= 1.0:
                    x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0
                pad = 45.0
                bx1 = int(max(0, min(ww, (min(x1, x2) - pad) / 1000.0 * ww)))
                by1 = int(max(0, min(wh, (min(y1, y2) - pad) / 1000.0 * wh)))
                bx2 = int(max(0, min(ww, (max(x1, x2) + pad) / 1000.0 * ww)))
                by2 = int(max(0, min(wh, (max(y1, y2) + pad) / 1000.0 * wh)))
                box_mask = Image.new("L", (ww, wh), 0)
                ImageDraw.Draw(box_mask).rectangle([bx1, by1, bx2, by2], fill=255)
                box_mask = box_mask.filter(ImageFilter.GaussianBlur(radius=8))
                cand = ImageChops.darker(cand, box_mask)
            except Exception:
                pass
        fg_pixels = sum(cand.histogram()[128:])
        if fg_pixels >= int(ww * wh * 0.08):
            fg_alpha = cand
            break

    fg_alpha = fg_alpha.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(radius=1.5))
    if scale < 1.0:
        fg_alpha = fg_alpha.resize((w, h), Image.LANCZOS)

    out = img.copy()
    out.putalpha(fg_alpha)
    return out


def auto_cutout_character(
    image_data_url: str,
    tolerance: int = 38,
    subject_box: list | None = None,
) -> Image.Image:
    """
    キャラ画像から背景を自動透過した RGBA 画像を返す。
    1. すでに透過チャンネルを持つ PNG はそのまま維持
    2. rembg が利用可能なら AI 背景透過（isnet-anime 優先）を使用
    3. 未導入・失敗時は4辺均等サンプリングの改良版フラッドフィルを使用
    """
    raw_bytes = _decode_data_url(image_data_url)
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    w, h = img.size

    alpha_band = img.getchannel("A")
    alpha_hist = alpha_band.histogram()
    transparent_ratio = sum(alpha_hist[:200]) / float(max(1, w * h))
    if transparent_ratio >= 0.05:
        return img

    ai_cut = _cutout_with_rembg(raw_bytes, prefer_anime=True)
    if ai_cut is not None:
        return ai_cut

    return _cutout_fallback_floodfill(img, tolerance=tolerance, subject_box=subject_box)


def list_characters(include_images: bool = True) -> list[dict]:
    items = _load_meta()
    result = []
    for item in items:
        entry = dict(item)
        img_path = os.path.join(CHARACTERS_DIR, item.get("image_file", ""))
        thumb_path = os.path.join(CHARACTERS_DIR, item.get("thumb_file", ""))
        entry["exists"] = os.path.isfile(img_path)
        if include_images:
            if os.path.isfile(thumb_path):
                try:
                    with open(thumb_path, "rb") as f:
                        entry["thumb_data_url"] = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
                except Exception:
                    entry["thumb_data_url"] = ""
            elif os.path.isfile(img_path):
                try:
                    with open(img_path, "rb") as f:
                        entry["thumb_data_url"] = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
                except Exception:
                    entry["thumb_data_url"] = ""
            else:
                entry["thumb_data_url"] = ""
        result.append(entry)
    return result


def get_character_by_id(char_id: str, include_full_image: bool = False) -> dict | None:
    for item in _load_meta():
        if item.get("id") == char_id:
            entry = dict(item)
            if include_full_image:
                img_path = os.path.join(CHARACTERS_DIR, item.get("image_file", ""))
                if os.path.isfile(img_path):
                    with open(img_path, "rb") as f:
                        entry["image_data_url"] = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
                cut_path = os.path.join(CHARACTERS_DIR, item.get("cutout_file", ""))
                if os.path.isfile(cut_path):
                    with open(cut_path, "rb") as f:
                        entry["cutout_data_url"] = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
            return entry
    return None


def save_character(
    name: str,
    image_data_url: str,
    prompt_tags: str,
    summary_ja: str = "",
    cutout_tolerance: int = 38,
    char_id: str = "",
    skip_auto_cutout: bool = False,
) -> dict:
    ensure_characters_dir()
    items = _load_meta()

    cid = (char_id or "").strip() or f"char_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    img_file = f"{cid}.png"
    cut_file = f"{cid}_cutout.png"
    thumb_file = f"{cid}_thumb.png"

    raw_bytes = _decode_data_url(image_data_url)
    orig = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    orig.save(os.path.join(CHARACTERS_DIR, img_file), format="PNG")

    if not skip_auto_cutout:
        cutout = auto_cutout_character(image_data_url, tolerance=cutout_tolerance)
        cutout.save(os.path.join(CHARACTERS_DIR, cut_file), format="PNG")
    else:
        cutout = None

    thumb = orig.copy()
    thumb.thumbnail((256, 256), Image.LANCZOS)
    thumb.save(os.path.join(CHARACTERS_DIR, thumb_file), format="PNG")

    record = {
        "id": cid,
        "name": (name or "マイキャラ").strip(),
        "prompt_tags": (prompt_tags or "").strip(),
        "summary_ja": (summary_ja or "").strip(),
        "image_file": img_file,
        "cutout_file": cut_file,
        "thumb_file": thumb_file,
        "created_at": int(time.time()),
    }

    updated = False
    for i, it in enumerate(items):
        if it.get("id") == cid:
            items[i] = record
            updated = True
            break
    if not updated:
        items.insert(0, record)

    _save_meta(items)
    record["thumb_data_url"] = _pil_to_data_url(thumb, "PNG")
    record["cutout_data_url"] = _pil_to_data_url(cutout, "PNG") if cutout is not None else ""
    return record


def update_character_meta(char_id: str, name: str, prompt_tags: str, summary_ja: str = "") -> dict | None:
    items = _load_meta()
    for i, it in enumerate(items):
        if it.get("id") == char_id:
            it["name"] = (name or it.get("name") or "マイキャラ").strip()
            it["prompt_tags"] = (prompt_tags or "").strip()
            it["summary_ja"] = (summary_ja or "").strip()
            items[i] = it
            _save_meta(items)
            return dict(it)
    return None


def delete_character(char_id: str) -> bool:
    items = _load_meta()
    target = None
    kept = []
    for it in items:
        if it.get("id") == char_id:
            target = it
        else:
            kept.append(it)
    if not target:
        return False

    for key in ("image_file", "cutout_file", "thumb_file"):
        fname = target.get(key, "")
        if fname:
            fpath = os.path.join(CHARACTERS_DIR, fname)
            try:
                if os.path.isfile(fpath):
                    os.remove(fpath)
            except Exception:
                pass
    _save_meta(kept)
    return True


def regenerate_cutout_data_url(image_data_url: str, tolerance: int = 38) -> str:
    cutout = auto_cutout_character(image_data_url, tolerance=tolerance)
    return _pil_to_data_url(cutout, "PNG")


def compose_character_on_background(
    bg_data_url: str,
    char_cutout_data_url: str,
    x_ratio: float = 0.5,
    y_ratio: float = 0.55,
    scale_ratio: float = 0.65,
    flip_h: bool = False,
    add_drop_shadow: bool = True,
) -> dict:
    bg = Image.open(io.BytesIO(_decode_data_url(bg_data_url))).convert("RGBA")
    ch = Image.open(io.BytesIO(_decode_data_url(char_cutout_data_url))).convert("RGBA")

    bbox = ch.getbbox()
    if bbox:
        ch = ch.crop(bbox)
    if flip_h:
        ch = ch.transpose(Image.FLIP_LEFT_RIGHT)

    bw, bh = bg.size
    cw, ch_h = ch.size
    target_h = max(64, int(bh * max(0.1, min(1.8, float(scale_ratio)))))
    target_w = max(64, int(round(cw * (target_h / float(max(1, ch_h))))))
    ch_resized = ch.resize((target_w, target_h), Image.LANCZOS)

    paste_x = int(round(bw * float(x_ratio) - target_w / 2.0))
    paste_y = int(round(bh * float(y_ratio) - target_h / 2.0))

    canvas = bg.copy()
    ch_alpha = ch_resized.getchannel("A")

    if add_drop_shadow:
        shadow_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        shadow_alpha = ch_alpha.point(lambda p: int(p * 0.28))
        shadow_rgba = Image.new("RGBA", (target_w, target_h), (12, 16, 24, 255))
        shadow_rgba.putalpha(shadow_alpha)
        off_x = max(4, int(target_w * 0.025))
        off_y = max(4, int(target_h * 0.02))
        shadow_layer.paste(shadow_rgba, (paste_x + off_x, paste_y + off_y), shadow_rgba)
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=max(6, int(min(bw, bh) * 0.012))))
        canvas = Image.alpha_composite(canvas, shadow_layer)

    fg_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    fg_layer.paste(ch_resized, (paste_x, paste_y), ch_resized)
    composed = Image.alpha_composite(canvas, fg_layer).convert("RGB")

    full_alpha = fg_layer.getchannel("A")
    expand_k = max(9, (int(min(bw, bh) * 0.02) | 1))
    expanded_mask = full_alpha.filter(ImageFilter.MaxFilter(min(31, expand_k)))
    blend_mask = expanded_mask.filter(ImageFilter.GaussianBlur(radius=max(6, int(min(bw, bh) * 0.01))))

    return {
        "composite_data_url": _pil_to_data_url(composed, "PNG"),
        "blend_mask_data_url": _pil_to_data_url(blend_mask, "PNG"),
        "width": bw,
        "height": bh,
    }
