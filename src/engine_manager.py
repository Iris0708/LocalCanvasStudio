import json
import os
import subprocess
import threading
import time
import zipfile
import requests

from config import DATA_DIR, OLLAMA_MODELS_DIR, ensure_dirs
from model_inspector import FOLDER_MAP

ENGINES_DIR = os.path.join(DATA_DIR, "engines")
OLLAMA_DIR = os.path.join(ENGINES_DIR, "ollama")
OLLAMA_EXE = os.path.join(OLLAMA_DIR, "ollama.exe")
COMFY_DIR = os.path.join(ENGINES_DIR, "comfyui")
SEVENZR_EXE = os.path.join(ENGINES_DIR, "7zr.exe")

OLLAMA_ZIP_URL = "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip"
COMFY_RELEASES_API = "https://api.github.com/repos/comfyanonymous/ComfyUI/releases/latest"
COMFY_FALLBACK_URL = "https://github.com/comfyanonymous/ComfyUI/releases/latest/download/ComfyUI_windows_portable_nvidia.7z"
SEVENZR_URL = "https://www.7-zip.org/a/7zr.exe"

_ollama_proc = None
_comfy_proc = None

setup_state = {
    "busy": False,
    "task": "",
    "progress": 0,
    "message": "待機中",
}


def get_setup_state() -> dict:
    return dict(setup_state)


def is_ollama_installed() -> bool:
    return os.path.exists(OLLAMA_EXE)


def _find_comfy_root() -> str:
    candidates = [
        COMFY_DIR,
        os.path.join(COMFY_DIR, "ComfyUI_windows_portable"),
    ]
    for path in candidates:
        if os.path.exists(os.path.join(path, "ComfyUI", "main.py")):
            return path
    return COMFY_DIR


def is_comfy_installed() -> bool:
    root = _find_comfy_root()
    return os.path.exists(os.path.join(root, "ComfyUI", "main.py")) or os.path.exists(
        os.path.join(root, "run_nvidia_gpu.bat")
    )


def _creation_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _is_port_alive(url: str) -> bool:
    try:
        requests.get(url, timeout=1.5)
        return True
    except Exception:
        return False


def start_ollama(ollama_url: str = "http://127.0.0.1:11435") -> bool:
    global _ollama_proc
    if not is_ollama_installed():
        return False
    if _ollama_proc and _ollama_proc.poll() is None:
        return True
    if _is_port_alive(f"{ollama_url.rstrip('/')}/api/tags"):
        return True

    host_port = ollama_url.replace("http://", "").replace("https://", "").rstrip("/")
    env = os.environ.copy()
    env["OLLAMA_HOST"] = host_port
    env["OLLAMA_MODELS"] = OLLAMA_MODELS_DIR
    os.makedirs(OLLAMA_MODELS_DIR, exist_ok=True)

    try:
        _ollama_proc = subprocess.Popen(
            [OLLAMA_EXE, "serve"],
            env=env,
            cwd=OLLAMA_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_creation_flags(),
        )
        return True
    except Exception:
        return False


def _ensure_extra_model_paths() -> str:
    ensure_dirs()
    cfg_path = os.path.join(DATA_DIR, "extra_model_paths.yaml")
    data_posix = DATA_DIR.replace("\\", "/")
    content = (
        "lcs:\n"
        f"    base_path: {data_posix}\n"
        "    checkpoints: models\n"
        "    diffusion_models: diffusion_models\n"
        "    unet: diffusion_models\n"
        "    loras: loras\n"
        "    text_encoders: text_encoders\n"
        "    clip: text_encoders\n"
        "    vae: vae\n"
    )
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(content)
    return cfg_path


def start_comfy(comfy_url: str = "http://127.0.0.1:8189") -> bool:
    global _comfy_proc
    if not is_comfy_installed():
        return False
    if _comfy_proc and _comfy_proc.poll() is None:
        return True
    if _is_port_alive(f"{comfy_url.rstrip('/')}/system_stats"):
        return True

    port = "8189"
    if ":" in comfy_url:
        port = comfy_url.rstrip("/").split(":")[-1]

    root = _find_comfy_root()
    python_exe = os.path.join(root, "python_embeded", "python.exe")
    main_py = os.path.join(root, "ComfyUI", "main.py")
    if not (os.path.exists(python_exe) and os.path.exists(main_py)):
        return False

    try:
        _comfy_proc = subprocess.Popen(
            [
                python_exe,
                "-s",
                main_py,
                "--disable-auto-launch",
                "--listen",
                "127.0.0.1",
                "--port",
                port,
                "--extra-model-paths-config",
                _ensure_extra_model_paths(),
            ],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_creation_flags(),
        )
        return True
    except Exception:
        return False


def _kill_process_tree(proc) -> None:
    if not proc or proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_creation_flags(),
                timeout=5,
            )
            return
        except Exception:
            pass
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def stop_all() -> None:
    global _ollama_proc, _comfy_proc
    _kill_process_tree(_ollama_proc)
    _kill_process_tree(_comfy_proc)
    _ollama_proc = None
    _comfy_proc = None


def restart_all(ollama_url: str, comfy_url: str) -> None:
    """確実に停止してから最新パス設定で起動し直す"""
    stop_all()
    time.sleep(1.0)
    start_ollama(ollama_url)
    start_comfy(comfy_url)


def _ensure_7zr() -> str:
    if os.path.exists(SEVENZR_EXE):
        return SEVENZR_EXE
    os.makedirs(ENGINES_DIR, exist_ok=True)
    with requests.get(SEVENZR_URL, stream=True, timeout=30) as r:
        r.raise_for_status()
        with open(SEVENZR_EXE, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    return SEVENZR_EXE


def download_and_install_ollama(ollama_url: str) -> None:
    if setup_state["busy"]:
        return

    def _worker() -> None:
        setup_state.update({"busy": True, "task": "ollama_install", "progress": 0, "message": "Ollamaをダウンロード中…"})
        os.makedirs(OLLAMA_DIR, exist_ok=True)
        zip_path = os.path.join(ENGINES_DIR, "ollama_tmp.zip")
        try:
            with requests.get(OLLAMA_ZIP_URL, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                downloaded = 0
                with open(zip_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = int(downloaded * 85 / total)
                            setup_state["progress"] = pct
                            setup_state["message"] = f"Ollamaをダウンロード中… ({pct}%)"

            setup_state.update({"progress": 88, "message": "Ollamaを展開中…"})
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(OLLAMA_DIR)
            if os.path.exists(zip_path):
                os.remove(zip_path)

            setup_state.update({"progress": 95, "message": "Ollamaを裏起動中…"})
            start_ollama(ollama_url)
            setup_state.update({"busy": False, "progress": 100, "message": "Ollamaの準備が完了しました"})
        except Exception as e:
            setup_state.update({"busy": False, "progress": 0, "message": f"エラー: {e}"})

    threading.Thread(target=_worker, daemon=True).start()


def _resolve_comfy_download_url() -> str:
    try:
        res = requests.get(COMFY_RELEASES_API, timeout=15)
        res.raise_for_status()
        for asset in res.json().get("assets", []):
            name = asset.get("name", "").lower()
            if "windows_portable_nvidia" in name and name.endswith(".7z"):
                return asset.get("browser_download_url", COMFY_FALLBACK_URL)
    except Exception:
        pass
    return COMFY_FALLBACK_URL


def download_and_install_comfy(comfy_url: str) -> None:
    if setup_state["busy"]:
        return

    def _worker() -> None:
        setup_state.update({"busy": True, "task": "comfy_install", "progress": 0, "message": "ComfyUIの配布URLを確認中…"})
        os.makedirs(COMFY_DIR, exist_ok=True)
        archive_path = os.path.join(ENGINES_DIR, "comfyui_tmp.7z")
        try:
            url = _resolve_comfy_download_url()
            setup_state["message"] = "ComfyUIをダウンロード中…（サイズが大きいため数分かかります）"
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                downloaded = 0
                with open(archive_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = int(downloaded * 75 / total)
                            setup_state["progress"] = pct
                            mb = downloaded // (1024 * 1024)
                            total_mb = total // (1024 * 1024)
                            setup_state["message"] = f"ComfyUIをダウンロード中… {mb}/{total_mb} MB ({pct}%)"

            setup_state.update({"progress": 78, "message": "解凍ツール(7zr.exe)を準備中…"})
            sevenzr = _ensure_7zr()

            setup_state.update({"progress": 82, "message": "ComfyUIを展開中…（1〜2分ほどかかります）"})
            proc = subprocess.run(
                [sevenzr, "x", archive_path, f"-o{COMFY_DIR}", "-y"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_creation_flags(),
            )
            if proc.returncode != 0:
                err_text = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"7z解凍に失敗しました (code {proc.returncode}): {err_text}")

            if os.path.exists(archive_path):
                os.remove(archive_path)

            setup_state.update({"progress": 95, "message": "ComfyUIを裏起動中…"})
            start_comfy(comfy_url)
            setup_state.update({"busy": False, "progress": 100, "message": "ComfyUIの準備が完了しました"})
        except Exception as e:
            setup_state.update({"busy": False, "progress": 0, "message": f"エラー: {e}"})

    threading.Thread(target=_worker, daemon=True).start()


def download_parts(parts: list[dict], comfy_url: str = "") -> None:
    """不足している CLIP / Text Encoder / VAE パーツを自動で順番にダウンロードする"""
    if setup_state["busy"] or not parts:
        return

    def _worker() -> None:
        setup_state.update({"busy": True, "task": "parts_download", "progress": 0, "message": "不足パーツのダウンロードを開始します…"})
        total_files = len(parts)
        try:
            for idx, part in enumerate(parts):
                folder_path = FOLDER_MAP.get(part["folder"])
                if not folder_path:
                    continue
                os.makedirs(folder_path, exist_ok=True)
                dst_path = os.path.join(folder_path, part["filename"])
                tmp_path = dst_path + ".downloading"

                label = part.get("label", part["filename"])
                setup_state["message"] = f"({idx + 1}/{total_files}) {label} を取得中…"

                with requests.get(part["url"], stream=True, timeout=(20, 120)) as r:
                    r.raise_for_status()
                    total = int(r.headers.get("content-length", 0))
                    downloaded = 0
                    with open(tmp_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total > 0:
                                file_pct = downloaded / total
                                overall_pct = int(((idx + file_pct) / total_files) * 95)
                                mb = downloaded // (1024 * 1024)
                                total_mb = total // (1024 * 1024)
                                setup_state["progress"] = overall_pct
                                setup_state["message"] = (
                                    f"({idx + 1}/{total_files}) {part['filename']} 取得中… "
                                    f"{mb}/{total_mb} MB ({int(file_pct * 100)}%)"
                                )

                os.replace(tmp_path, dst_path)

            setup_state.update({"busy": False, "progress": 100, "message": "不足パーツのダウンロードが完了しました！そのまま生成できます。"})
        except Exception as e:
            setup_state.update({"busy": False, "progress": 0, "message": f"パーツ取得エラー: {e}"})

    threading.Thread(target=_worker, daemon=True).start()


def pull_llm_model(ollama_url: str, model_name: str) -> None:
    if setup_state["busy"] or not model_name.strip():
        return

    def _worker() -> None:
        target = model_name.strip()
        setup_state.update({"busy": True, "task": "llm_pull", "progress": 0, "message": f"{target} を取得中…"})
        try:
            with requests.post(
                f"{ollama_url.rstrip('/')}/api/pull",
                json={"name": target, "stream": True},
                stream=True,
                timeout=300,
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line.decode("utf-8"))
                    status = data.get("status", "")
                    total = data.get("total", 0)
                    completed = data.get("completed", 0)
                    if total > 0:
                        pct = int(completed * 100 / total)
                        setup_state.update({"progress": pct, "message": f"{target} ダウンロード中… ({pct}%)"})
                    else:
                        setup_state["message"] = f"{target}: {status}"
            setup_state.update({"busy": False, "progress": 100, "message": f"{target} の準備が完了しました"})
        except Exception as e:
            setup_state.update({"busy": False, "progress": 0, "message": f"エラー: {e}"})

    threading.Thread(target=_worker, daemon=True).start()
