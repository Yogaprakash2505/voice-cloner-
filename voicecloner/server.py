"""Local web page for recording, training and speaking. Only this computer can open it."""
import json
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import audio
from .dataset import MIN_TRAIN_CLIPS, Voice
from .paths import MODEL, OUTPUT, ROOT, TRAIN_SCRIPT, UserError
from .record import load_prompts

PAGE = Path(__file__).with_name("page.html")
MAX_BODY = audio.RATE * 4 * 120  # two minutes of 32-bit audio


class Jobs:
    """Runs one slow task (speech or training) at a time and remembers its progress."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"kind": None, "running": False, "message": "", "error": None, "file": None}
        self.model = None
        self.model_key = None

    def start(self, kind, work):
        with self.lock:
            if self.state["running"]:
                raise UserError("Something is already running. Please wait for it to finish.")
            self.state = {"kind": kind, "running": True, "message": "Starting...", "error": None, "file": None}
        threading.Thread(target=self._run, args=(work,), daemon=True).start()

    def _run(self, work):
        try:
            work()
        except UserError as e:
            self.state["error"] = str(e)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.state["error"] = f"{type(e).__name__}: {e}"
        finally:
            self.state["running"] = False

    def say(self, voice, text, trained):
        from .speak import load_model, speak

        voice.reference()  # fail early if nothing is recorded
        checkpoint = voice.checkpoint() if trained else None
        weights = checkpoint and checkpoint / "lora_weights.safetensors"
        key = (str(weights), weights.stat().st_mtime) if weights else None
        if self.model is None or self.model_key != key:
            self.state["message"] = "Loading the voice model..."
            self.unload()
            self.model, self.model_key = load_model(checkpoint), key
        out = OUTPUT / f"{voice.name}-{time.strftime('%Y%m%d-%H%M%S')}.wav"

        def progress(n, total):
            self.state["message"] = f"Speaking part {n} of {total}..."

        speak(voice, text, out, model=self.model, progress=progress)
        self.state["file"] = out.name
        self.state["message"] = "Speech is ready."

    def train(self, voice):
        self.unload()  # training needs the graphics memory
        cmd = [sys.executable, "-u", "-m", "voicecloner", "train", voice.name]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        tail = []
        for line in proc.stdout:
            if line.strip():
                print(line, end="")
                tail = (tail + [line.strip()])[-8:]
                self.state["message"] = line.strip()[:300]
        if proc.wait():
            raise UserError(" ".join(tail)[-900:])
        self.state["message"] = "Training finished. Speech will now use the trained voice."

    def unload(self):
        if self.model is not None:
            self.model = self.model_key = None
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()


JOBS = Jobs()
GPU = {"text": "Checking..."}


def check_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            torch.ones(8, device="cuda").sum().item()
            GPU["text"] = torch.cuda.get_device_properties(0).name
        else:
            GPU["text"] = "None found: speech is slow, no training"
    except ImportError:
        GPU["text"] = "Not checked: installation is not finished"
    except Exception as e:
        GPU["text"] = f"Not ready ({type(e).__name__})"


def voice_state(name):
    voice = Voice(name)
    rows = voice.usable()
    done = {r["text"] for r in rows}
    return {
        "consent": (voice.dir / "consent.txt").exists(),
        "prompts": [{"text": p, "done": p in done} for p in load_prompts()],
        "clips": len(rows),
        "minutes": round(sum(r["duration"] for r in rows) / 60, 1),
        "needed": MIN_TRAIN_CLIPS,
        "trained": voice.checkpoint() is not None,
        "installed": (MODEL / "model.safetensors").exists() and TRAIN_SCRIPT.exists(),
        "gpu": GPU["text"],
        "job": JOBS.state,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, status=200, kind="application/json"):
        if kind == "application/json":
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def handle_request(self, route):
        # Refuse other websites: they cannot fake the Host, or send X-Voice without permission.
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost"):
            return self.reply({"error": "Open this page on the computer that runs it."}, 403)
        if self.command == "POST" and self.headers.get("X-Voice") != "1":
            return self.reply({"error": "Request refused."}, 403)
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            route(url.path, query)
        except UserError as e:
            self.reply({"error": str(e)}, 400)
        except (BrokenPipeError, ConnectionError):
            pass

    def do_GET(self):
        self.handle_request(self.get)

    def do_POST(self):
        self.handle_request(self.post)

    def get(self, path, query):
        if path == "/":
            self.reply(PAGE.read_bytes(), kind="text/html; charset=utf-8")
        elif path == "/api/state":
            self.reply(voice_state(query.get("voice", "")))
        elif path == "/api/job":
            self.reply(JOBS.state)
        elif path == "/api/audio":
            file = OUTPUT / Path(query.get("file", "")).name
            if file.suffix != ".wav" or not file.is_file():
                return self.reply({"error": "Not found."}, 404)
            self.reply(file.read_bytes(), kind="audio/wav")
        else:
            self.reply({"error": "Not found."}, 404)

    def post(self, path, query):
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_BODY:
            self.close_connection = True
            raise UserError("That recording is too long.")
        body = self.rfile.read(size)
        voice = Voice(query.get("voice", ""))
        if path == "/api/consent":
            voice.confirm_consent(lambda _: "yes")  # the page only sends this once the box is ticked
            return self.reply({"ok": True})
        if path == "/api/clip":
            return self.clip(voice, query, body)
        data = json.loads(body or b"{}")
        if path == "/api/say":
            text = str(data.get("text", "")).strip()
            if not text:
                raise UserError("Type something to say first.")
            JOBS.start("say", lambda: JOBS.say(voice, text, bool(data.get("trained", True))))
        elif path == "/api/train":
            JOBS.start("train", lambda: JOBS.train(voice))
        else:
            return self.reply({"error": "Not found."}, 404)
        self.reply({"ok": True})

    def clip(self, voice, query, body):
        if not (voice.dir / "consent.txt").exists():
            raise UserError("Confirm that you have permission to use this voice first.")
        prompts = load_prompts()
        n = int(query.get("n", "-1")) if query.get("n", "").isdigit() else -1
        if not 0 <= n < len(prompts) or not body or len(body) % 4:
            raise UserError("The recording did not arrive correctly. Please try again.")
        samples = np.nan_to_num(np.frombuffer(body, dtype="<f4"))
        issues = audio.problems(samples)
        if query.get("save") == "1" and not issues:
            voice.remove(prompts[n])
            voice.add(samples, prompts[n])
        self.reply({"problems": issues})


def serve(port=8765, open_browser=True):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=check_gpu, daemon=True).start()
    url = f"http://localhost:{port}"
    print(f"Voice Cloner is running at {url}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
    if open_browser:
        webbrowser.open(url)
    server.serve_forever()
