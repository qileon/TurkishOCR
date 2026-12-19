"""TurkishOCR website: a small local web server.

Run:  python web/server.py      then open http://localhost:8000

The page sends the picture to this server. The server reads it with our own model
(page_reader.py) on this computer and sends the text back. Nothing goes to the internet.
"""
import json
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PAGE = Path(__file__).resolve().parent / "index.html"
MAX_BYTES = 40 * 1024 * 1024  # 40 MB
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000

reader = None  # loaded once, in the background, when the server starts
reader_ready = threading.Event()
reader_lock = threading.Lock()  # one page at a time: reading uses all the processor
jobs = {}


def load_reader():
    global reader
    from page_reader import PageReader
    reader = PageReader()
    reader_ready.set()
    print("Model is ready.", flush=True)


def run_job(job_id, data, filename):
    job = jobs[job_id]

    def progress(done, total):
        job.update(done=done, total=total)

    try:
        reader_ready.wait()
        with reader_lock:
            job["status"] = "reading"
            job["text"] = reader.read(data, filename, progress)
        job["status"] = "done"
    except Exception as e:  # a broken or unknown file
        job.update(status="error", error=f"Could not read this file ({type(e).__name__}).")


class Handler(BaseHTTPRequestHandler):
    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/api/job/"):
            job = jobs.get(self.path.rsplit("/", 1)[-1])
            self.send_json(job if job else {"status": "error", "error": "Unknown job."}, 200 if job else 404)
        elif self.path == "/api/status":
            self.send_json({"ready": reader_ready.is_set()})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/read":
            return self.send_error(404)
        size = int(self.headers.get("Content-Length", 0))
        if size <= 0 or size > MAX_BYTES:
            return self.send_json({"error": "The file is empty or larger than 40 MB."}, 400)
        data = self.rfile.read(size)
        filename = unquote(self.headers.get("X-Filename", ""))
        job_id = uuid.uuid4().hex
        jobs[job_id] = {"status": "waiting", "done": 0, "total": 0, "text": "", "error": ""}
        threading.Thread(target=run_job, args=(job_id, data, filename), daemon=True).start()
        self.send_json({"job": job_id})

    def log_message(self, *args):  # keep the terminal quiet
        pass


if __name__ == "__main__":
    threading.Thread(target=load_reader, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"TurkishOCR is running: open http://localhost:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
