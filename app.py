"""TurkishOCR engine: starts the reader and its small web page on this computer.

The desktop app (desktop/electron-main.js) runs this in the background and shows the page in its own window.
Started alone, it opens the page in the browser. Everything runs offline.
"""
import runpy
import socket
import sys
import threading
import webbrowser
from pathlib import Path

# bundled with the app so the reader works without Python installed
import clean_photo, correct, lm_decode, own_reader, page_reader  # noqa: E401,F401

HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


if __name__ == "__main__":
    # The desktop app passes --port N --no-browser and shows the page in its own window.
    args = sys.argv[1:]
    port = int(args[args.index("--port") + 1]) if "--port" in args else free_port()
    if "--no-browser" not in args:
        print("TurkishOCR is starting. Keep this window open while you use it.")
        threading.Timer(2.0, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    sys.argv = ["server.py", str(port)]
    runpy.run_path(str(HERE / "web" / "server.py"), run_name="__main__")
