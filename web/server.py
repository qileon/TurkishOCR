"""TurkishOCR website: a small local web server.

Run:  python web/server.py      then open http://localhost:8000

The page sends the picture to this server. The server reads it with our own model
(page_reader.py) on this computer and sends the text back. Nothing goes to the internet.
"""
# imports: tools for data, threads, ids and a small web server
import json
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

# the folder of the whole project, added to the search path so we can use our own files
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# the website file, the biggest upload allowed and the port number for the server
PAGE = Path(__file__).resolve().parent / "index.html"
MAX_BYTES = 40 * 1024 * 1024  # 40 MB
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000

# shared state: the model, a ready signal, a lock so only one page is read at a time, and the list of jobs
reader = None  # loaded once, in the background, when the server starts
reader_ready = threading.Event()
reader_lock = threading.Lock()  # one page at a time: reading uses all the processor
jobs = {}


# loads our model once when the server starts
def load_reader():
    global reader
    # load our reader (this takes a while, so it runs in the background)
    from page_reader import PageReader
    reader = PageReader()
    # tell everyone the model is ready
    reader_ready.set()
    print("Model is ready.", flush=True)


# reads one uploaded file in the background and saves the result in its job record
def run_job(job_id, data, filename):
    # find this job's record
    job = jobs[job_id]

    # saves how many lines are read so the website can show a progress bar
    def progress(done, total):
        job.update(done=done, total=total)

    # wait for the model, then read the file (one file at a time)
    try:
        reader_ready.wait()
        with reader_lock:
            job["status"] = "reading"
            job["text"] = reader.read(data, filename, progress)
        # mark the job as finished
        job["status"] = "done"
    # if anything goes wrong, save a friendly error message
    except Exception as e:  # a broken or unknown file
        job.update(status="error", error=f"Could not read this file ({type(e).__name__}).")


# answers the requests that come from the web page
class Handler(BaseHTTPRequestHandler):
    # sends an answer to the web page in JSON form
    def send_json(self, obj, code=200):
        # turn the answer into bytes and send it with the right headers
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # handles requests that ask for something
    def do_GET(self):
        # the main page: send the website file
        if self.path in ("/", "/index.html"):
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        # progress and result of a reading job
        elif self.path.startswith("/api/job/"):
            job = jobs.get(self.path.rsplit("/", 1)[-1])
            self.send_json(job if job else {"status": "error", "error": "Unknown job."}, 200 if job else 404)
        # tells the page whether the model is ready
        elif self.path == "/api/status":
            self.send_json({"ready": reader_ready.is_set()})
        else:
            # anything else does not exist
            self.send_error(404)

    # handles uploads from the web page
    def do_POST(self):
        # only the read address accepts uploads
        if self.path != "/api/read":
            return self.send_error(404)
        # check that the file size is allowed
        size = int(self.headers.get("Content-Length", 0))
        if size <= 0 or size > MAX_BYTES:
            return self.send_json({"error": "The file is empty or larger than 40 MB."}, 400)
        # read the uploaded file
        data = self.rfile.read(size)
        filename = unquote(self.headers.get("X-Filename", ""))
        # make a new job, read the page in the background and send the job number back
        job_id = uuid.uuid4().hex
        jobs[job_id] = {"status": "waiting", "done": 0, "total": 0, "text": "", "error": ""}
        threading.Thread(target=run_job, args=(job_id, data, filename), daemon=True).start()
        self.send_json({"job": job_id})

    # stops the server from printing a line for every request
    def log_message(self, *args):  # keep the terminal quiet
        pass


# starts the server when this file is run directly
if __name__ == "__main__":
    # start loading the model in the background
    threading.Thread(target=load_reader, daemon=True).start()
    # listen on this computer only, so nothing goes to the internet
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"TurkishOCR is running: open http://localhost:{PORT}", flush=True)
    # keep running until the user presses Ctrl+C
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
