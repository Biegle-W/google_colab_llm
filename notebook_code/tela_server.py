"""OpenAI-compatible image / video server backed by Tela (sfumato-ai/tela), the C++/CUDA MiniMax H3 engine.

Starts `tela serve` as a child process against the hub's restored model folder (the same
diffusion_models / text_encoders / vae / loras tree ComfyUI uses), then exposes the hub's contract, the same
one notebook_code.comfyui_server serves:
  POST /v1/images/generations  (prompt, size, seed, steps)      -> data[0].b64_json
  POST /v1/videos/generations  (prompt, size, seconds, seed)    -> data[0].b64_mp4
Tela's own video API is asynchronous (POST /v1/videos, poll, GET content); this wrapper waits for the job.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import signal
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FPS = 24


def video_frames(seconds, fps=FPS):
    """Frames for `seconds` of MiniMax H3 video on its 17k+5 grid (5 s -> 124, as the ComfyUI workflow uses)."""
    n = max(5, round(float(seconds) * fps))
    return n + (5 - n % 17) % 17


def clamp_size(width, height, max_edge, multiple=32):
    """Tela wants both sides a multiple of 32."""
    width = int(width or max_edge)
    height = int(height or max_edge)
    scale = min(1.0, max_edge / max(width, height))
    width = max(multiple, int(round(width * scale / multiple) * multiple))
    height = max(multiple, int(round(height * scale / multiple) * multiple))
    return width, height


def serve_command(tela_bin, model_path, checkpoint, port, tela_args=()):
    """`tela serve` on one checkpoint, reading every other file from the hub's model folder only (--models
    turns off Tela's ~/ComfyUI fallback). Render flags (LoRA, sampler, knots, quant) follow as --key value."""
    ckpt = checkpoint if os.path.isabs(checkpoint) else os.path.join(str(model_path), checkpoint)
    return [str(tela_bin), "serve", "--models", str(model_path), "--checkpoint", ckpt,
            "--listen", f"127.0.0.1:{int(port)}", *[str(a) for a in tela_args]]


def _request(port, method, path, body=None, timeout=60, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    with opener.open(req, timeout=timeout) as r:
        payload = r.read()
    return payload if raw else (json.loads(payload) if payload else {})


def wait_tela(port, timeout=600, proc=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            if _request(port, "GET", "/health", timeout=3).get("status") == "ok":
                return True
        except (OSError, ValueError):
            pass
        time.sleep(1)
    return False


def tela_error(e):
    """Tela's own error message from an HTTPError body, else the exception text."""
    if isinstance(e, urllib.error.HTTPError):
        try:
            err = json.loads(e.read()).get("error")
            return (err.get("message") if isinstance(err, dict) else str(err)) or str(e)
        except (OSError, ValueError, AttributeError):
            pass
    return str(e)


def render_image(port, prompt, width, height, seed, steps=None, timeout=900):
    body = {"prompt": prompt, "size": f"{width}x{height}", "seed": int(seed), "response_format": "b64_json"}
    if steps:
        body["steps"] = int(steps)
    out = _request(port, "POST", "/v1/images/generations", body, timeout=timeout)
    return base64.b64decode(out["data"][0]["b64_json"])


def render_video(port, prompt, width, height, frames, seed, steps=None, timeout=3600, sleep=time.sleep):
    body = {"prompt": prompt, "size": f"{width}x{height}", "frames": int(frames), "audio": "generate",
            "seed": int(seed)}
    if steps:
        body["steps"] = int(steps)
    job = _request(port, "POST", "/v1/videos", body, timeout=60)
    jid = job["id"]
    deadline = time.monotonic() + timeout
    while True:
        st = _request(port, "GET", f"/v1/videos/{jid}", timeout=30)
        status = str(st.get("status", "")).lower()
        if status in ("completed", "succeeded", "done"):
            break
        if status in ("failed", "error", "cancelled"):
            raise RuntimeError(f"Tela video job {jid} {status}: {st.get('error')}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"Tela video job {jid} still {status or 'running'} after {timeout} s")
        sleep(1)
    mp4 = _request(port, "GET", f"/v1/videos/{jid}/content", timeout=300, raw=True)
    try:
        _request(port, "DELETE", f"/v1/videos/{jid}", timeout=30)
    except (OSError, ValueError):
        pass
    return mp4


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(self.command, self.path.split("?", 1)[0], flush=True)

        def send_json(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def error_json(self, status, message, code):
            self.send_json(status, {"error": {"message": message, "code": code, "type": "backend_error"}})

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/models"):
                return self.send_json(200, {"object": "list",
                                            "data": [{"id": state["model_id"], "object": "model",
                                                      "owned_by": "colab-tela", "kind": state["kind"]}]})
            self.error_json(404, "Unknown endpoint.", "not_found")

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            video = state["kind"] == "video"
            want = "/v1/videos/generations" if video else "/v1/images/generations"
            if path != want:
                return self.error_json(404, f"This engine serves {want} only.", "not_found")
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            except (ValueError, OSError):
                return self.error_json(400, "Invalid JSON request.", "bad_request")
            prompt = data.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                return self.error_json(400, "A text prompt is required.", "bad_request")
            model = data.get("model") or state["model_id"]
            if model != state["model_id"]:
                return self.error_json(404, f"This engine serves {state['model_id']}, not {model}.", "model_not_found")
            size = str(data.get("size") or "")
            width, height = data.get("width"), data.get("height")
            if "x" in size:
                try:
                    width, height = (int(x) for x in size.lower().split("x", 1))
                except ValueError:
                    pass
            if video and not width:
                width, height = 832, 480                  # what the ComfyUI H3 workflow renders by default
            width, height = clamp_size(width, height, state["max_edge"])
            steps = data.get("steps") or data.get("num_inference_steps") or state.get("default_steps")
            seed = data.get("seed")
            seed = random.randint(0, 2**31 - 1) if seed is None else int(seed)
            seconds = min(float(data.get("seconds") or data.get("duration") or 5), 15.0) if video else None
            with state["lock"]:                           # Tela renders one job at a time anyway
                try:
                    if video:
                        out = render_video(state["tela_port"], prompt, width, height, video_frames(seconds), seed,
                                           steps)
                    else:
                        out = render_image(state["tela_port"], prompt, width, height, seed, steps)
                except Exception as e:
                    traceback.print_exc()
                    return self.error_json(500, f"Generation failed: {tela_error(e)}", "generation_failed")
            from . import outputs
            meta = {"size": f"{width}x{height}", "steps": int(steps or 0), "seed": seed, "engine": "tela"}
            if video:
                saved = outputs.save([out], state["model_id"], prompt, ext="mp4", extra={**meta, "seconds": seconds})
                return self.send_json(200, {
                    "created": int(time.time()), "model": state["model_id"],
                    "data": [{"b64_mp4": base64.b64encode(out).decode("ascii")}],
                    "size": f"{width}x{height}", "seconds": seconds, "steps": int(steps or 0), "seed": seed,
                    "saved_to": saved})
            saved = outputs.save([out], state["model_id"], prompt, extra=meta)
            return self.send_json(200, {
                "created": int(time.time()), "model": state["model_id"],
                "data": [{"b64_json": base64.b64encode(out).decode("ascii"), "revised_prompt": None}],
                "size": f"{width}x{height}", "steps": int(steps or 0), "seed": seed, "saved_to": saved})

    return Handler


def main(argv=None):
    import threading
    p = argparse.ArgumentParser(prog="notebook_code.tela_server", allow_abbrev=False)
    p.add_argument("--tela-bin", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--checkpoint", required=True, help="DiT file, relative to --model-path or absolute")
    p.add_argument("--port", type=int, default=30097)
    p.add_argument("--tela-port", type=int, default=8765)
    p.add_argument("--max-edge", type=int, default=1024)
    p.add_argument("--steps", type=int, default=0, help="0: Tela's own schedule for the checkpoint")
    p.add_argument("--kind", default="image", choices=("image", "video"))
    a, tela_args = p.parse_known_args(argv)        # anything else goes to `tela serve` as a render flag

    if not os.access(a.tela_bin, os.X_OK):
        raise SystemExit(f"tela binary not found: {a.tela_bin}")
    cmd = serve_command(a.tela_bin, a.model_path, a.checkpoint, a.tela_port, tela_args)
    print("[tela] " + " ".join(cmd), flush=True)
    env = dict(os.environ, COMFYUI_MODELS="off", NO_COLOR="1", TELA_PREVIEW_PROTO="ansi")
    env.setdefault("TELA_CACHE", "/content/tela-cache")
    env.setdefault("TELA_OUTPUT_DIR", "/content/tela-output")
    # Same process group as this wrapper, so the hub's stop (a signal to the group) ends Tela too.
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL)
    if not wait_tela(a.tela_port, timeout=900, proc=proc):
        proc.terminate()
        raise SystemExit(f"tela serve did not become ready on :{a.tela_port} (exit code {proc.poll()})")
    state = {"model_id": a.model_id, "kind": a.kind, "max_edge": a.max_edge, "tela_port": a.tela_port,
             "default_steps": a.steps or None, "lock": threading.Lock()}
    print(f"[tela] ready on 127.0.0.1:{a.port} (tela serve :{a.tela_port})", flush=True)

    def on_term(signum, frame):                  # SIGTERM skips `finally`: stop Tela explicitly
        if proc.poll() is None:
            proc.terminate()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, on_term)
    try:
        ThreadingHTTPServer.daemon_threads = True
        ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(state)).serve_forever()
    finally:
        if proc.poll() is None:
            proc.terminate()


if __name__ == "__main__":
    sys.exit(main())
