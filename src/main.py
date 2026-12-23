import os
import sys
import webview


def resource_path(relative_path: str) -> str:
    """開発時とPyInstaller(.exe)実行時の両方で正しいパスを返す"""
    base_path = getattr(sys, "_MEIPASS", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    return os.path.join(base_path, relative_path)


def main() -> None:
    html_path = resource_path(os.path.join("ui", "index.html"))
    file_url = f"file:///{html_path.replace(os.sep, '/')}"

    webview.create_window(
        title="LocalきゃんばすStudio (LCS)",
        url=file_url,
        width=1280,
        height=800,
        min_size=(960, 640),
        background_color="#0f1115",
    )
    webview.start()


if __name__ == "__main__":
    main()
