import json
import os
import shutil
import subprocess
import sys
import tempfile
import time


_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def find_ffmpeg() -> str:
    """ffmpeg 実行ファイルのパスを返す（見つからない場合は空文字）"""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return ""


def find_ffprobe() -> str:
    """ffprobe 実行ファイルのパスを返す（見つからない場合は空文字）"""
    found = shutil.which("ffprobe")
    if found:
        return found
    ffmpeg_path = find_ffmpeg()
    if ffmpeg_path:
        base_dir = os.path.dirname(ffmpeg_path)
        candidate = os.path.join(base_dir, "ffprobe.exe" if sys.platform == "win32" else "ffprobe")
        if os.path.isfile(candidate):
            return candidate
    return ""


def get_video_info(video_path: str) -> dict:
    """動画の基本情報（幅・高さ・fps・尺・音声有無）を取得する"""
    info = {
        "ok": False,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "duration": 0.0,
        "has_audio": False,
    }
    if not video_path or not os.path.isfile(video_path):
        return info

    ffprobe = find_ffprobe()
    if not ffprobe:
        return info

    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        video_path,
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res.returncode != 0:
            return info
        data = json.loads(res.stdout or "{}")
        streams = data.get("streams") or []
        for s in streams:
            ctype = s.get("codec_type")
            if ctype == "video" and not info["width"]:
                info["width"] = int(s.get("width") or 0)
                info["height"] = int(s.get("height") or 0)
                rate = str(s.get("r_frame_rate") or "0/1")
                if "/" in rate:
                    num, den = rate.split("/", 1)
                    if float(den or 0) > 0:
                        info["fps"] = round(float(num) / float(den), 2)
                else:
                    info["fps"] = round(float(rate or 0), 2)
            elif ctype == "audio":
                info["has_audio"] = True
        fmt = data.get("format") or {}
        if fmt.get("duration"):
            info["duration"] = round(float(fmt["duration"]), 2)
        info["ok"] = info["width"] > 0 and info["height"] > 0
        return info
    except Exception:
        return info


def extract_last_frame(video_path: str, output_png: str) -> dict:
    """
    動画の最終フレーム（末尾付近）を PNG 画像として抽出する。
    5秒リレー延長で次の I2V の開始フレームに渡すために使用。
    """
    if not video_path or not os.path.isfile(video_path):
        return {"ok": False, "error": f"動画ファイルが見つかりません: {video_path}"}

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return {
            "ok": False,
            "error": "ffmpeg が見つかりません。PATH に ffmpeg を通すか、imageio-ffmpeg を導入してください。",
        }

    out_dir = os.path.dirname(os.path.abspath(output_png))
    os.makedirs(out_dir, exist_ok=True)
    if os.path.isfile(output_png):
        try:
            os.remove(output_png)
        except Exception:
            pass

    # まず -sseof -0.15 で末尾付近から最後の1フレームを狙う（高速・高精度）
    cmd = [
        ffmpeg,
        "-y",
        "-sseof",
        "-0.15",
        "-i",
        video_path,
        "-update",
        "1",
        "-q:v",
        "2",
        output_png,
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res.returncode == 0 and os.path.isfile(output_png) and os.path.getsize(output_png) > 0:
            return {"ok": True, "path": os.path.abspath(output_png)}

        # フォールバック：少し手前（-0.5秒）から取得
        cmd_fb = [
            ffmpeg,
            "-y",
            "-sseof",
            "-0.5",
            "-i",
            video_path,
            "-frames:v",
            "1",
            output_png,
        ]
        res_fb = subprocess.run(
            cmd_fb,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res_fb.returncode == 0 and os.path.isfile(output_png) and os.path.getsize(output_png) > 0:
            return {"ok": True, "path": os.path.abspath(output_png)}

        return {"ok": False, "error": f"最終フレームの抽出に失敗しました: {(res_fb.stderr or res.stderr)[-300:]}"}
    except Exception as e:
        return {"ok": False, "error": f"最終フレーム抽出エラー: {e}"}


def concat_videos(video_paths: list[str], output_mp4: str, allow_reencode: bool = True) -> dict:
    """
    複数の MP4 クリップを順番に連結して 1 本の MP4 に書き出す。
    1. まず -c copy（無劣化・高速）を試行
    2. 失敗した場合のみ allow_reencode=True なら H.264/AAC で再エンコード結合
    """
    valid = [os.path.abspath(p) for p in (video_paths or []) if p and os.path.isfile(p)]
    if len(valid) < 2:
        return {"ok": False, "error": "連結するには 2 本以上の動画ファイルが必要です。"}

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return {
            "ok": False,
            "error": "ffmpeg が見つかりません。PATH に ffmpeg を通すか、imageio-ffmpeg を導入してください。",
        }

    out_dir = os.path.dirname(os.path.abspath(output_mp4))
    os.makedirs(out_dir, exist_ok=True)
    if os.path.isfile(output_mp4):
        try:
            os.remove(output_mp4)
        except Exception:
            pass

    # concat 用リストファイル（日本語パス対策で UTF-8、シングルクォートをエスケープ）
    list_path = os.path.join(tempfile.gettempdir(), f"lcs_concat_{int(time.time() * 1000)}.txt")
    try:
        with open(list_path, "w", encoding="utf-8", newline="\n") as f:
            for p in valid:
                escaped = p.replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        cmd_copy = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            list_path,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            output_mp4,
        ]
        res = subprocess.run(
            cmd_copy,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res.returncode == 0 and os.path.isfile(output_mp4) and os.path.getsize(output_mp4) > 0:
            return {"ok": True, "path": os.path.abspath(output_mp4), "mode": "copy"}

        if not allow_reencode:
            return {"ok": False, "error": f"無劣化連結に失敗しました: {(res.stderr or '')[-300:]}"}

        # 再エンコード結合（解像度・音声設定が混在している場合用）
        cmd_enc = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            list_path,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            output_mp4,
        ]
        res_enc = subprocess.run(
            cmd_enc,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res_enc.returncode == 0 and os.path.isfile(output_mp4) and os.path.getsize(output_mp4) > 0:
            return {"ok": True, "path": os.path.abspath(output_mp4), "mode": "reencode"}

        return {"ok": False, "error": f"動画の連結に失敗しました: {(res_enc.stderr or '')[-300:]}"}
    except Exception as e:
        return {"ok": False, "error": f"動画連結エラー: {e}"}
    finally:
        if os.path.isfile(list_path):
            try:
                os.remove(list_path)
            except Exception:
                pass
