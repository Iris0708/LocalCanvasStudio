import glob
import io
import json
import os
import re
import shutil
import subprocess
import threading
import zipfile
import requests

from config import OUTPUTS_DIR, ensure_dirs

DATA_ROOT = os.path.dirname(OUTPUTS_DIR)
FFMPEG_DIR = os.path.join(DATA_ROOT, "engines", "ffmpeg")
LOCAL_FFMPEG_EXE = os.path.join(FFMPEG_DIR, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
COMFY_ENGINE_DIR = os.path.join(DATA_ROOT, "engines", "comfyui")

_ffmpeg_dl_lock = threading.Lock()
_cached_ffmpeg_path = ""


def _win_flags() -> int:
    return 0x08000000 if os.name == "nt" else 0


def _search_existing_ffmpeg() -> str:
    """導入済みの ffmpeg 実行ファイルをローカル環境から自動探索する（通信なし・高速）"""
    global _cached_ffmpeg_path
    if _cached_ffmpeg_path and os.path.isfile(_cached_ffmpeg_path):
        return _cached_ffmpeg_path

    # 1. LCS 専用フォルダ（自動取得済み）
    if os.path.isfile(LOCAL_FFMPEG_EXE) and os.path.getsize(LOCAL_FFMPEG_EXE) > 1_000_000:
        _cached_ffmpeg_path = LOCAL_FFMPEG_EXE
        return _cached_ffmpeg_path

    # 2. OS の PATH
    which_ff = shutil.which("ffmpeg")
    if which_ff and os.path.isfile(which_ff):
        _cached_ffmpeg_path = which_ff
        return _cached_ffmpeg_path

    # 3. 実行環境（または exe 同梱）の imageio_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            _cached_ffmpeg_path = exe
            return _cached_ffmpeg_path
    except Exception:
        pass

    # 4. ComfyUI ポータブル環境内の ffmpeg / imageio_ffmpeg バイナリ
    search_patterns = [
        os.path.join(COMFY_ENGINE_DIR, "**", "imageio_ffmpeg", "binaries", "ffmpeg*.exe"),
        os.path.join(COMFY_ENGINE_DIR, "**", "Scripts", "ffmpeg.exe"),
        os.path.join(DATA_ROOT, "engines", "**", "ffmpeg.exe"),
    ]
    for pat in search_patterns:
        for hit in glob.glob(pat, recursive=True):
            if os.path.isfile(hit) and os.path.getsize(hit) > 1_000_000:
                _cached_ffmpeg_path = hit
                return _cached_ffmpeg_path

    return ""


def _download_ffmpeg_from_pypi() -> str:
    """
    PyPI の公式 imageio-ffmpeg (Windows x64 wheel) から軽量な単体 ffmpeg.exe だけを取り出して
    lcs_data/engines/ffmpeg/ffmpeg.exe に保存する。
    """
    ensure_dirs()
    os.makedirs(FFMPEG_DIR, exist_ok=True)
    if os.path.isfile(LOCAL_FFMPEG_EXE) and os.path.getsize(LOCAL_FFMPEG_EXE) > 1_000_000:
        return LOCAL_FFMPEG_EXE

    headers = {"User-Agent": "LocalCanvasStudio/1.6.3"}
    meta_res = requests.get("https://pypi.org/pypi/imageio-ffmpeg/json", headers=headers, timeout=15)
    meta_res.raise_for_status()
    data = meta_res.json()
    urls = data.get("urls") or []

    wheel_url = ""
    for item in urls:
        fname = str(item.get("filename") or "").lower()
        if fname.endswith(".whl") and "win_amd64" in fname:
            wheel_url = str(item.get("url") or "")
            break
    if not wheel_url:
        for item in urls:
            fname = str(item.get("filename") or "").lower()
            if fname.endswith(".whl") and "win" in fname:
                wheel_url = str(item.get("url") or "")
                break
    if not wheel_url:
        raise RuntimeError("Windows 用の ffmpeg パッケージ URL が見つかりませんでした。")

    whl_res = requests.get(wheel_url, headers=headers, timeout=(20, 120))
    whl_res.raise_for_status()

    tmp_exe = LOCAL_FFMPEG_EXE + ".part"
    with zipfile.ZipFile(io.BytesIO(whl_res.content), "r") as zf:
        candidates = [
            name for name in zf.namelist()
            if name.lower().endswith(".exe") and "ffmpeg" in os.path.basename(name).lower()
        ]
        if not candidates:
            raise RuntimeError("取得したパッケージ内に ffmpeg.exe が含まれていませんでした。")
        target_member = candidates[0]
        with zf.open(target_member) as src_f, open(tmp_exe, "wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f, length=1024 * 256)

    if not os.path.isfile(tmp_exe) or os.path.getsize(tmp_exe) < 1_000_000:
        try:
            os.remove(tmp_exe)
        except Exception:
            pass
        raise RuntimeError("ffmpeg.exe の展開に失敗しました。")

    if os.path.isfile(LOCAL_FFMPEG_EXE):
        try:
            os.remove(LOCAL_FFMPEG_EXE)
        except Exception:
            pass
    os.replace(tmp_exe, LOCAL_FFMPEG_EXE)
    return LOCAL_FFMPEG_EXE


def find_ffmpeg(auto_download: bool = False) -> str:
    """
    ffmpeg のパスを返す。
    auto_download=True のとき未導入なら lcs_data/engines/ffmpeg/ へ自動ダウンロードする。
    """
    global _cached_ffmpeg_path
    found = _search_existing_ffmpeg()
    if found or not auto_download:
        return found

    with _ffmpeg_dl_lock:
        found = _search_existing_ffmpeg()
        if found:
            return found
        try:
            downloaded = _download_ffmpeg_from_pypi()
            if downloaded and os.path.isfile(downloaded):
                _cached_ffmpeg_path = downloaded
                return downloaded
        except Exception:
            return ""
    return ""


def ensure_ffmpeg() -> tuple[str, str]:
    """動画処理前に呼び出し、必要なら自動で ffmpeg.exe を導入して (path, error) を返す"""
    ff = find_ffmpeg(auto_download=False)
    if ff:
        return ff, ""
    with _ffmpeg_dl_lock:
        ff = find_ffmpeg(auto_download=False)
        if ff:
            return ff, ""
        try:
            downloaded = _download_ffmpeg_from_pypi()
            if downloaded and os.path.isfile(downloaded):
                global _cached_ffmpeg_path
                _cached_ffmpeg_path = downloaded
                return downloaded, ""
            return "", "ffmpeg の自動導入に失敗しました。"
        except Exception as e:
            return "", f"ffmpeg の自動導入に失敗しました（ネットワーク接続を確認してください）: {e}"


def find_ffprobe(ffmpeg_path: str = "") -> str:
    if ffmpeg_path:
        cand = os.path.join(os.path.dirname(ffmpeg_path), "ffprobe.exe" if os.name == "nt" else "ffprobe")
        if os.path.isfile(cand):
            return cand
    return shutil.which("ffprobe") or ""


def get_video_info(video_path: str) -> dict:
    """動画の解像度・FPS・再生時間・音声有無を取得する（ffprobe が無くても ffmpeg 単体で動作）"""
    info = {"width": 0, "height": 0, "fps": 24.0, "duration": 0.0, "has_audio": False}
    if not video_path or not os.path.isfile(video_path):
        return info

    ff = find_ffmpeg(auto_download=False)
    probe = find_ffprobe(ff)

    if probe:
        try:
            cmd = [
                probe, "-v", "error", "-print_format", "json",
                "-show_format", "-show_streams", video_path,
            ]
            r = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=15, creationflags=_win_flags(),
            )
            if r.returncode == 0 and r.stdout.strip():
                data = json.loads(r.stdout)
                fmt = data.get("format") or {}
                if fmt.get("duration"):
                    info["duration"] = round(float(fmt["duration"]), 2)
                for st in data.get("streams") or []:
                    ctype = st.get("codec_type")
                    if ctype == "video" and not info["width"]:
                        info["width"] = int(st.get("width") or 0)
                        info["height"] = int(st.get("height") or 0)
                        rate = str(st.get("avg_frame_rate") or st.get("r_frame_rate") or "24/1")
                        if "/" in rate:
                            num, den = rate.split("/", 1)
                            if float(den) > 0:
                                info["fps"] = round(float(num) / float(den), 2)
                        elif rate:
                            info["fps"] = round(float(rate), 2)
                    elif ctype == "audio":
                        info["has_audio"] = True
                if info["width"] > 0:
                    return info
        except Exception:
            pass

    if not ff:
        return info

    # ffprobe が無い環境（imageio-ffmpeg 単体バイナリ等）では ffmpeg -i の標準エラー出力から解析
    try:
        r = subprocess.run(
            [ff, "-hide_banner", "-i", video_path],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=15, creationflags=_win_flags(),
        )
        txt = r.stderr or ""
        m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", txt)
        if m_dur:
            h, m, s = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
            info["duration"] = round(h * 3600 + m * 60 + s, 2)

        for line in txt.splitlines():
            if "Video:" in line:
                m_res = re.search(r",\s*(\d{2,5})x(\d{2,5})(?:[\s,\[]|$)", line)
                if m_res:
                    info["width"] = int(m_res.group(1))
                    info["height"] = int(m_res.group(2))
                m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", line)
                if m_fps:
                    info["fps"] = round(float(m_fps.group(1)), 2)
            elif "Audio:" in line:
                info["has_audio"] = True
    except Exception:
        pass

    return info


def extract_last_frame(video_path: str, output_png: str) -> dict:
    """動画の最終フレームを PNG として抽出する（必要なら ffmpeg を自動導入）"""
    if not video_path or not os.path.isfile(video_path):
        return {"ok": False, "error": f"動画ファイルが見つかりません: {video_path}"}

    ff, err = ensure_ffmpeg()
    if not ff:
        return {"ok": False, "error": err or "ffmpeg の準備に失敗しました。"}

    os.makedirs(os.path.dirname(os.path.abspath(output_png)), exist_ok=True)

    # 1) 末尾直前シーク（高速） → 2) 少し手前からシーク → 3) duration 指定の順で確実に抜く
    attempts = [
        [ff, "-y", "-sseof", "-0.12", "-i", video_path, "-update", "1", "-frames:v", "1", output_png],
        [ff, "-y", "-sseof", "-0.5", "-i", video_path, "-update", "1", "-q:v", "2", output_png],
    ]
    vinfo = get_video_info(video_path)
    dur = float(vinfo.get("duration") or 0.0)
    if dur > 0.2:
        seek_sec = max(0.0, dur - 0.15)
        attempts.append([ff, "-y", "-ss", f"{seek_sec:.3f}", "-i", video_path, "-frames:v", "1", output_png])
    attempts.append([ff, "-y", "-i", video_path, "-vf", "select=eq(n\\,0)", "-frames:v", "1", output_png])

    last_err = ""
    for cmd in attempts:
        try:
            if os.path.isfile(output_png):
                os.remove(output_png)
            r = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=30, creationflags=_win_flags(),
            )
            if r.returncode == 0 and os.path.isfile(output_png) and os.path.getsize(output_png) > 100:
                return {"ok": True, "frame_path": os.path.abspath(output_png)}
            last_err = (r.stderr or "").strip()[-240:]
        except Exception as e:
            last_err = str(e)

    return {"ok": False, "error": f"最終フレームの抽出に失敗しました: {last_err}"}


def concat_videos(video_paths: list[str], output_mp4: str, allow_reencode: bool = True) -> dict:
    """複数の動画クリップを順番に連結して 1 本の MP4 に書き出す（必要なら ffmpeg を自動導入）"""
    valid = [os.path.abspath(p) for p in (video_paths or []) if p and os.path.isfile(p)]
    if len(valid) < 2:
        return {"ok": False, "error": "連結するには 2 本以上の動画ファイルが必要です。"}

    ff, err = ensure_ffmpeg()
    if not ff:
        return {"ok": False, "error": err or "ffmpeg の準備に失敗しました。"}

    os.makedirs(os.path.dirname(os.path.abspath(output_mp4)), exist_ok=True)
    list_txt = output_mp4 + ".concat_list.txt"

    infos = [get_video_info(p) for p in valid]
    first = infos[0]
    same_spec = all(
        (it.get("width") == first.get("width") and it.get("height") == first.get("height")
         and bool(it.get("has_audio")) == bool(first.get("has_audio")))
        for it in infos
    )

    try:
        # 解像度・音声有無が一致していれば高速・無劣化コピー連結を先に試す
        if same_spec:
            with open(list_txt, "w", encoding="utf-8") as f:
                for p in valid:
                    safe_p = p.replace("\\", "/").replace("'", "'\\''")
                    f.write(f"file '{safe_p}'\n")

            cmd_copy = [
                ff, "-y", "-f", "concat", "-safe", "0", "-i", list_txt,
                "-c", "copy", "-movflags", "+faststart", output_mp4,
            ]
            r = subprocess.run(
                cmd_copy, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=300, creationflags=_win_flags(),
            )
            if r.returncode == 0 and os.path.isfile(output_mp4) and os.path.getsize(output_mp4) > 1024:
                return {"ok": True, "video_path": os.path.abspath(output_mp4), "mode": "無劣化連結"}

        if not allow_reencode:
            return {"ok": False, "error": "解像度または形式が異なるため無劣化連結できませんでした。"}

        # 解像度・FPS・音声有無が異なるクリップ混在時は 1 本目の解像度へ揃えて再エンコード連結
        tw = int(first.get("width") or 864)
        th = int(first.get("height") or 480)
        if tw % 2:
            tw += 1
        if th % 2:
            th += 1
        tfps = round(float(first.get("fps") or 24.0), 2)
        any_audio = any(bool(it.get("has_audio")) for it in infos)

        cmd = [ff, "-y"]
        for p in valid:
            cmd.extend(["-i", p])

        filter_parts = []
        concat_inputs = []
        for idx, it in enumerate(infos):
            filter_parts.append(
                f"[{idx}:v]scale={tw}:{th}:force_original_aspect_ratio=decrease,"
                f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={tfps},format=yuv420p[v{idx}]"
            )
            if any_audio:
                if it.get("has_audio"):
                    filter_parts.append(f"[{idx}:a]aresample=44100,aformat=channel_layouts=stereo[a{idx}]")
                else:
                    dur = max(0.5, float(it.get("duration") or 5.0))
                    filter_parts.append(
                        f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:{dur:.2f}[a{idx}]"
                    )
                concat_inputs.append(f"[v{idx}][a{idx}]")
            else:
                concat_inputs.append(f"[v{idx}]")

        if any_audio:
            filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(valid)}:v=1:a=1[outv][outa]")
            cmd.extend([
                "-filter_complex", ";".join(filter_parts),
                "-map", "[outv]", "-map", "[outa]",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", output_mp4,
            ])
        else:
            filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(valid)}:v=1:a=0[outv]")
            cmd.extend([
                "-filter_complex", ";".join(filter_parts),
                "-map", "[outv]",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", output_mp4,
            ])

        r2 = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=600, creationflags=_win_flags(),
        )
        if r2.returncode == 0 and os.path.isfile(output_mp4) and os.path.getsize(output_mp4) > 1024:
            return {"ok": True, "video_path": os.path.abspath(output_mp4), "mode": "形式統一・再エンコード連結"}

        return {"ok": False, "error": f"動画の連結に失敗しました: {(r2.stderr or '')[-300:]}"}
    finally:
        if os.path.isfile(list_txt):
            try:
                os.remove(list_txt)
            except Exception:
                pass
