"""Local music generator for the page: Stable Audio 3 Small on this computer.

Run it once per session, from the repository root:

    python tools/stable-audio-server.py

It listens only on 127.0.0.1:8787. The page asks it for a clip with POST /generate and gets back a WAV file.
The model is gated on Hugging Face: log in (`hf auth login`) with an account that accepted the Stable Audio 3 Small
licence at https://huggingface.co/stabilityai/stable-audio-3-small-music. Nothing is uploaded anywhere else.
"""

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import soundfile as sf
import torch
from stable_audio_3 import StableAudioModel

HOST, PORT = "127.0.0.1", 8787
MAX_SECONDS = 120.0

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("loading Stable Audio 3 Small on", device, flush=True)
model = StableAudioModel.from_pretrained("small-music")
generate_lock = threading.Lock()  # one clip at a time: the model is not thread-safe
print("ready on http://%s:%d" % (HOST, PORT), flush=True)


def to_wav(audio) -> bytes:
    data = audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio
    while data.ndim > 2 and data.shape[0] == 1:
        data = data[0]
    if data.ndim == 2 and data.shape[0] <= 2:
        data = data.T
    buffer = io.BytesIO()
    sf.write(buffer, data, getattr(model, "sample_rate", 44100), format="WAV", subtype="PCM_16")
    return buffer.getvalue()


# Only these pages may call the server, and only when they reach it at 127.0.0.1:8787 or localhost:8787.
ALLOWED_ORIGINS = {"https://julianvolodia.github.io", "http://localhost:5173", "http://127.0.0.1:5173"}
ALLOWED_HOSTS = {"127.0.0.1:8787", "localhost:8787"}
MAX_BODY_BYTES = 64 * 1024


class Handler(BaseHTTPRequestHandler):
    def _allowed(self) -> bool:
        # DNS rebinding and foreign pages are refused by checking the Host header and the Origin header.
        if self.headers.get("Host", "") not in ALLOWED_HOSTS:
            self._json(403, {"error": "host not allowed"})
            return False
        return True

    def _cors(self) -> None:
        origin = self.headers.get("Origin", "")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Private-Network", "true")

    def _json(self, status: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self) -> None:
        if not self._allowed():
            return
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        if not self._allowed():
            return
        if self.path == "/health":
            self._json(200, {"ok": True, "model": "stable-audio-3-small-music", "device": device})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._allowed():
            return
        if self.path != "/generate":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > MAX_BODY_BYTES:
                self._json(413, {"error": "request too large"})
                return
            request = json.loads(self.rfile.read(length) or b"{}")
            prompt = str(request.get("prompt", "")).strip()
            duration = float(request.get("duration", 30))
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"error": "send JSON with a prompt and a duration"})
            return
        if not prompt:
            self._json(400, {"error": "the prompt is empty"})
            return
        duration = min(max(duration, 5.0), MAX_SECONDS)
        with generate_lock:
            audio = model.generate(prompt=prompt, duration=duration)
            wav = to_wav(audio)
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(wav)))
        self.end_headers()
        self.wfile.write(wav)

    def log_message(self, format: str, *args) -> None:  # keep the terminal quiet
        return


if __name__ == "__main__":
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
