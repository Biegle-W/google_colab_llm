"""Authenticated OpenAI-compatible hub: one endpoint for every catalog model that fits the GPU.

A request naming a model is proxied to its engine. If another model (or none) is loaded, a background
worker downloads/copies the files, waits for in-flight replies on the old model, stops it, starts the new
engine and waits until it answers. Streaming clients get SSE comment keep-alives while this happens;
non-streaming clients wait a bounded time and then receive 503 + Retry-After while the load continues.
Switching logic follows the local model hub this stack is modelled on: replies are never cut off, and
switches are serialized.
"""
import hmac
import http.client
import json
import threading
import socket
import re
import uuid
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from . import backends, catalog, gpu, idle_guard, reliability
from .privacy import clean

MAX_BODY = 32 * 1024 * 1024
KEEPALIVE = 10            # seconds between SSE comment keep-alives
DRAIN_TIMEOUT = 900       # wait this long for in-flight replies before refusing a switch
STREAM_WAIT = 7200        # a streaming request may wait this long for a model (large downloads)
NONSTREAM_WAIT = 85       # stay under common proxy idle limits (~100 s)
POLL = 1                  # seconds between readiness checks while an engine starts
ERROR_TTL = 20            # repeat a failed load's error for this long instead of retrying at once


VIDEO_PATH = "/v1/videos/generations"
KIND_PATHS = {"image": "/v1/images/generations", "video": VIDEO_PATH}

class HubError(Exception):
    def __init__(self, status, message, code, retry_after=None):
        super().__init__(message)
        self.status, self.code, self.retry_after = status, code, retry_after


class Hub:
    def __init__(self, entries, vram_gb, store, bins, log_dir, ctx_overrides=None, launch=backends.launch,
                 serving=backends.serving, gpu_used=gpu.used_mib, sleep=time.sleep, now=time.monotonic,
                 ready_timeout=backends.READY_TIMEOUT, gpu_name="", log=print, ram_gb=None, disk_gb=None,
                 arch=None, monitor=False):
        self.vram_gb, self.gpu_name = vram_gb, gpu_name
        self.ram_gb, self.disk_gb = ram_gb, disk_gb
        self.all_entries = catalog.by_id(entries)
        self.entries = catalog.by_id(catalog.visible(entries, vram_gb, ram_gb, disk_gb, arch))
        self.store, self.bins, self.log_dir = store, bins, log_dir
        self.arch = arch
        self.ctx_overrides = ctx_overrides or {}
        self._launch, self._serving, self._gpu_used = launch, serving, gpu_used
        self.sleep, self.now, self.ready_timeout, self.log = sleep, now, ready_timeout, lambda msg: log(clean(msg))
        self.cond = threading.Condition()
        self.starting = None
        self.engine = None        # running backends.Engine
        self.active = None        # model id that is ready to serve
        self.target = None        # model id the loader should load next
        self.loading = None       # model id being loaded right now
        self.phase = ""           # human-readable step of the current load
        self.inflight = 0
        self.switching = False
        self.errors = {}          # model id -> (message, code, time)
        self.stopping = False
        self.worker = threading.Thread(target=self._loader_loop, name="hub-loader", daemon=True)
        self.prefetching = set()
        self.closed = threading.Event()
        self.admission = reliability.Admission()
        self.failures = {}
        self.blocked = {}
        self.resources = {}
        self.monitored = monitor
        self.sample_id = 0
        self.pressure = {}
        self.instance = self.next_instance = None
        self.cancelled = 0
        self.cancel_load = False
        self.worker.start()
        threading.Thread(target=self._activity_loop, name="hub-activity", daemon=True).start()
        if monitor:
            threading.Thread(target=self._monitor, name="hub-monitor", daemon=True).start()

    def _failure(self, model):
        recent = [t for t in self.failures.get(model, []) if self.now() - t < 300]
        self.failures[model] = recent + [self.now()]
        if len(recent) >= 2:
            self.blocked[model] = "repeated engine failures"

    def _monitor(self):
        while not self.stopping:
            try:
                self.observe(reliability.sample(self.store))
            except Exception as exc:
                self.log(f"[hub] monitor failed ({type(exc).__name__})")
            self.closed.wait(3)

    def observe(self, resources):
        with self.cond:
            self.resources = resources
            self.sample_id += 1
            if self.active and not self.engine.alive:
                self._failure(self.active)
                self.active = None
            model = self.active or self.loading
            self.pressure = {(model, k): self.pressure.get((model, k), 0) + 1
                             for k, floor in reliability.FLOORS.items()
                             if model and resources.get(k) is not None and resources[k] < floor}
            for (_, key), count in self.pressure.items():
                if count >= 3:
                    self.blocked[model] = "critical " + key
                    if self.active:
                        self.engine.stop()
                        self.engine = self.active = None
                    self.cond.notify_all()
                    break

    def reset(self):
        with self.cond:
            if self.inflight or self.loading or self.target:
                raise HubError(409, "Wait for the current operation.", "backend_busy")
            self.blocked.clear()
            self.pressure.clear()
            self.failures.clear()
            self.errors.clear()

    def _check(self, model):
        if model in self.blocked:
            raise HubError(503, "Model paused: " + self.blocked[model] + ". Check resources and reset.",
                           "guard_tripped")

    # ---- model info ------------------------------------------------------------------------
    def context(self, model_id):
        return catalog.context_for(self.entries[model_id], self.vram_gb, self.ctx_overrides.get(model_id))

    def describe(self, model_id):
        e = self.entries[model_id]
        st = self.store.state(e)
        kind = catalog.kind_for(e)
        info = {"id": e["id"], "object": "model", "created": 0, "owned_by": "colab-" + e["backend"],
                "name": e["name"], "backend": e["backend"], "kind": kind,
                "context_length": self.context(e["id"]),
                "size_gb": e["size_gb"], "loaded": self.active == e["id"], "loading": self.loading == e["id"],
                "downloaded": st["on_drive"], "experimental": bool(e.get("experimental"))}
        quant = re.search(r"(?i)\b(?:UD-)?(?:I?Q[0-9][A-Z0-9_]*|[A-Z]*FP[0-9]+|INT[0-9]+|AWQ|GPTQ)\b",
                          e["name"])
        info["quant"] = e.get("quant") or (quant[0] if quant else None)
        info["storage"] = "disk streaming" if catalog.streams_from_disk(e) else "local"
        if kind == "image":
            info["max_edge"] = info["context_length"]
        return info

    def status(self):
        with self.cond:
            return {"gpu": self.gpu_name, "vram_gb": self.vram_gb, "active": self.active, "loading": self.loading,
                    "phase": self.phase, "inflight": self.inflight, "switching": self.switching,
                    "sample_id": self.sample_id if self.monitored else None,
                    "cancelled": self.cancelled, "resources": dict(self.resources), "blocked": dict(self.blocked),
                    "queue": self.admission.status(), "instance": self.instance if self.active else None,
                    "errors": {k: {"message": v[0], "code": v[1]} for k, v in self.errors.items()},
                    "downloads": dict(self.store.progress),
                    "local_free_gb": round(self.store.free_gb(), 1), "models": list(self.entries)}

    # ---- request side ----------------------------------------------------------------------
    def _busy(self):
        # Progress labels persist after a transfer finishes or fails.
        with self.cond:
            return bool(self.inflight or self.loading or self.target or self.prefetching
                        or getattr(self.store, "copying", False))

    def _activity_loop(self, every=20):
        while not self.stopping:
            if self._busy():
                idle_guard.touch_activity()
            self.closed.wait(every)

    def acquire(self, model_id, progress=lambda: None, timeout=NONSTREAM_WAIT, owner=None):
        """Reserve the engine for one request, loading the model if needed. Returns the engine's port."""
        idle_guard.touch_activity()
        if model_id not in self.entries:
            raise HubError(404, "Unknown model, or it does not fit this GPU. Use GET /v1/models.", "model_not_found")
        deadline = self.now() + timeout
        with self.cond:
            if owner and (self.active or self.loading or self.target):
                raise HubError(409, "Validation needs an empty hub.", "backend_busy")
            while True:
                if self.stopping:
                    raise HubError(503, "The hub is shutting down.", "hub_stopping")
                if self.active == model_id and self.engine is not None and not self.engine.alive:
                    self._failure(model_id)
                    self.active = None                             # the engine crashed; reload on demand
                self._check(model_id)
                if self.active == model_id and not self.switching:
                    self.inflight += 1
                    return self.engine.port
                err = self.errors.get(model_id)
                if err and self.loading != model_id and self.target != model_id:
                    if self.now() - err[2] < ERROR_TTL:
                        raise HubError(503, err[0], err[1])
                    self.errors.pop(model_id, None)
                if self.target is None and self.loading is None:
                    self.next_instance = owner
                    self.target = model_id
                    self.cond.notify_all()
                remaining = deadline - self.now()
                if remaining <= 0:
                    raise HubError(503, f"{model_id} is still loading ({self.phase or 'waiting'}); retry shortly.",
                                   "model_loading", retry_after=15)
                self.cond.wait(min(1.0, remaining))
                try:
                    progress()
                except OSError:
                    # Admission grants only one generation slot. A normal 503 timeout
                    # keeps warming the model, but a disconnected client has gone away.
                    if self.loading == model_id:
                        self.cancel_load = True
                    elif self.target == model_id:
                        self.target = None
                    raise

    def release(self):
        with self.cond:
            self.inflight -= 1
            self.cond.notify_all()

    # ---- loader ----------------------------------------------------------------------------
    def _loader_loop(self):
        while True:
            with self.cond:
                while self.target is None and not self.stopping:
                    self.cond.wait()
                if self.stopping:
                    return
                model, self.target, self.loading = self.target, None, self.target
            error = None
            try:
                self._load(model)
            except HubError as e:
                error = e
            except Exception as e:                                  # download failures, disk full, launch errors
                error = HubError(503, f"{model} could not be loaded ({type(e).__name__})", "backend_start_failed")
            with self.cond:
                self.loading, self.phase, self.switching = None, "", False
                self.cancel_load = False
                if error and error.code != "client_disconnected":
                    self.log(f"[hub] load of {model} failed: {error}")
                    if error.code in ("backend_start_failed", "backend_start_timeout"):
                        self._failure(model)
                    self.errors[model] = (clean(str(error)), error.code, self.now())
                else:
                    self.errors.pop(model, None)
                self.cond.notify_all()

    def _set_phase(self, text):
        with self.cond:
            self.phase = text

    def _check_load(self, model_id):
        self._check(model_id)
        if self.stopping:
            raise HubError(503, "The hub is shutting down.", "hub_stopping")
        if self.cancel_load:
            raise HubError(499, "Client disconnected.", "client_disconnected")

    def _start_engine(self, entry, path, ctx):
        # Serialize the handoff with shutdown so a child in its own process group
        # cannot outlive a stopped hub while still waiting for readiness.
        with self.cond:
            self._check_load(entry["id"])
            self.starting = self._launch(entry, path, ctx, self.bins, self.log_dir)
            self.cond.notify_all()
            return self.starting

    def _load(self, model_id):
        entry = self.entries[model_id]
        if entry.get("pipeline") in ("unsupported_use_comfy_or_sglang", "unsupported"):
            raise HubError(501, f"{model_id} is stored for ComfyUI / SGLang diffusion only; "
                                "see notebook_code/ENGINE_MATRIX.md.", "unsupported_backend")
        # 1. Get the files while the current model keeps serving.
        self._set_phase("getting model files")
        protect = [self.entries[self.active]] if self.active in self.entries else []
        path = self.store.resolve(entry, protect=protect)
        ctx = self.context(model_id)
        # 2. Wait for in-flight replies, then stop the old engine.
        self._set_phase("waiting for the current model's replies to finish")
        with self.cond:
            self._check_load(model_id)
            self.switching = True
            deadline = self.now() + DRAIN_TIMEOUT
            while self.inflight > 0:
                if self.now() >= deadline:
                    raise HubError(503, "Another model is still answering; retry when it finishes.", "backend_busy")
                self.cond.wait(1.0)
            old, self.engine, self.active = self.engine, None, None
        if old is not None:
            self._set_phase("stopping the previous model")
            old.stop()
            self._wait_gpu_free()
        # 3. Start the new engine and wait until it answers.
        self._set_phase("starting the engine")
        self._check_load(model_id)
        engine = self._start_engine(entry, path, ctx)
        try:
            # Strata's launcher asks to be run again when its post-load check fails; do that once.
            retries = 1 if engine.detaching else 0
            timeout = (self.ready_timeout + backends.start_copy_seconds(entry)
                       + backends.start_build_seconds(entry, self.bins))
            deadline = self.now() + timeout
            while True:
                self._check_load(model_id)
                if engine.settled and engine.alive and self._serving(engine.port, catalog.served_name(entry),
                                                                     backend=entry.get("backend")):
                    break
                if not engine.alive:
                    reason = "engine could not load the model; check the private engine log"
                    if retries > 0:
                        retries -= 1
                        self.log(f"[hub] {entry['backend']} did not start {model_id} ({reason[:200]}); starting it again")
                        with self.cond:
                            self._check_load(model_id)
                            self.starting = None
                        engine.stop()
                        self._wait_gpu_free()
                        self._check_load(model_id)
                        engine = self._start_engine(entry, path, ctx)
                        deadline = self.now() + timeout
                        continue
                    raise HubError(503, f"{entry['backend']} could not start {model_id}: {reason}",
                                   "backend_start_failed")
                if self.now() >= deadline:
                    raise HubError(504, f"{model_id} did not become ready in {timeout // 60} minutes.",
                                   "backend_start_timeout")
                self._set_phase(f"loading into GPU memory ({int(deadline - self.now())} s left before timeout)")
                self.sleep(POLL)
            with self.cond:
                self._check_load(model_id)
                self.instance = self.next_instance or uuid.uuid4().hex
                self.starting = None
                self.engine, self.active = engine, model_id
        except Exception:
            with self.cond:
                if self.starting is engine:
                    self.starting = None
                    engine.stop()
            raise
        self.log(f"[hub] {model_id} is ready (context {ctx})")
        if entry.get("backend") == "maya":
            self._save_maya_build()

    def _save_maya_build(self):
        """Keep the engine Maya just compiled on Drive (in the background), so the next session skips the compile."""
        from . import install
        root, builds = self.bins.get("maya", "/content/project-maya"), self.bins.get("builds")
        if not (builds and self.arch):
            return

        def save():
            try:
                install.save_maya_build(root, builds, self.arch, log=self.log)
            except Exception as e:             # never fails a load: the build is only kept for later sessions
                self.log(f"[hub] could not save Maya's build to Drive: {e}")
        threading.Thread(target=save, daemon=True).start()

    def _wait_gpu_free(self, limit_mib=2000, seconds=90):
        for _ in range(seconds):
            used = self._gpu_used()
            if used is None or used < limit_mib:
                return
            self.sleep(1)

    # ---- admin -----------------------------------------------------------------------------
    def prefetch(self, model_id):
        if model_id not in self.entries:
            raise HubError(404, "Unknown model, or it does not fit this GPU.", "model_not_found")
        entry = self.entries[model_id]
        def run():
            try:
                self.store.prefetch(entry, protect=protect)
            except Exception as e:
                self.log(f"[hub] prefetch of {model_id} failed: {e}")
            finally:
                with self.cond:
                    self.prefetching.discard(model_id)
                    self.cond.notify_all()

        with self.cond:
            if self.stopping:
                raise HubError(503, "The hub is shutting down.", "hub_stopping")
            if model_id in self.prefetching or model_id in (self.target, self.loading):
                return
            protect = [self.entries[self.active]] if self.active in self.entries else []
            self.prefetching.add(model_id)
            try:
                threading.Thread(target=run, name=f"prefetch-{model_id}", daemon=True).start()
            except RuntimeError:
                self.prefetching.discard(model_id)
                raise HubError(503, "Unable to start prefetch.", "backend_busy") from None

    def unload(self, expected=None):
        with self.cond:
            if expected is not None and (not self.active or expected != self.instance):
                raise HubError(409, "Engine changed.", "instance_changed")
            if self.inflight or self.loading or self.target or any(self.admission.status().values()):
                raise HubError(409, "A request is still being answered.", "backend_busy")
            # Finish stopping the owned process before the next load can claim its port.
            if self.engine is not None:
                self.engine.stop()
            self.engine = self.active = self.instance = None

    def shutdown(self):
        with self.cond:
            self.stopping = True
            self.closed.set()
            self.cond.notify_all()
            owned = self.starting or self.engine
            self.starting = self.engine = self.active = None
        if owned is not None:
            owned.stop()


def make_handler(hub, token):
    token = token.encode()

    class Handler(BaseHTTPRequestHandler):
        timeout = 30
        protocol_version = "HTTP/1.1"

        def log_request(self, code="-", size="-"):         # method, path and status; never bodies or credentials
            print(self.command, getattr(code, "value", code), flush=True)

        def log_message(self, fmt, *args):
            pass

        def send_json(self, status, value, headers=None):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(body)

        def error_json(self, status, message, code, retry_after=None):
            headers = {"Retry-After": retry_after} if retry_after else None
            if status == 401:
                headers = dict(headers or {}, **{"WWW-Authenticate": 'Bearer realm="colab-llm-hub"'})
            self.send_json(status, {"error": {"message": message, "code": code,
                                              "type": "invalid_request_error" if status < 500 else "backend_error"}}, headers)

        def authorized(self):
            header = self.headers.get("Authorization", "")
            supplied = header[7:].encode() if header.startswith("Bearer ") else b""
            if not supplied or not hmac.compare_digest(supplied, token):
                self.error_json(401, "A valid API key is required.", "invalid_api_key")
                return False
            return True

        # ---- GET ----
        def do_GET(self):
            if not self.authorized():
                return
            path = urlsplit(self.path).path
            if path == "/health":
                return self.send_json(200, {"status": "ok", "active": hub.active, "loading": hub.loading})
            if path == "/v1/hub/status":
                return self.send_json(200, hub.status())
            if path == "/v1/models":
                return self.send_json(200, {"object": "list", "data": [hub.describe(i) for i in hub.entries]})
            if path.startswith("/v1/models/"):
                mid = unquote(path.removeprefix("/v1/models/"))
                if mid in hub.entries:
                    return self.send_json(200, hub.describe(mid))
                return self.error_json(404, "Unknown model.", "model_not_found")
            self.error_json(404, "Unknown endpoint.", "not_found")

        # ---- POST ----
        def read_json(self):
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("chunked request bodies are not supported")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise OverflowError
            body = hub.admission.read(self.rfile, length)
            if len(body) != length:
                raise ValueError("incomplete body")
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError("body must be an object")
            return body, data

        def do_POST(self):
            self.close_connection = True
            if not self.authorized():
                return
            path = urlsplit(self.path).path
            try:
                body, data = self.read_json()
            except reliability.Busy:
                return self.error_json(429, "Too many uploads.", "queue_busy", 5)
            except OverflowError:
                return self.error_json(413, "Request must be between 1 byte and 32 MiB.", "body_size")
            except (ValueError, OSError):
                return self.error_json(400, "Invalid JSON request.", "bad_request")
            if path == "/v1/hub/prefetch":
                try:
                    hub.prefetch(str(data.get("model", "")))
                except HubError as e:
                    return self.error_json(e.status, str(e), e.code)
                return self.send_json(202, {"status": "started", "model": data["model"]})
            if path == "/v1/hub/reset":
                try:
                    hub.reset()
                except HubError as e:
                    return self.error_json(e.status, str(e), e.code)
                return self.send_json(200, {"status": "reset"})
            if path == "/v1/hub/unload":
                try:
                    hub.unload(data.get("instance"))
                except HubError as e:
                    return self.error_json(e.status, str(e), e.code)
                return self.send_json(200, {"status": "unloaded"})
            if path not in ("/v1/chat/completions", "/v1/completions", "/v1/images/generations", VIDEO_PATH):
                return self.error_json(404, "Only OpenAI chat/completion, image and video endpoints are exposed.",
                                       "not_found")
            model = data.get("model")
            if not isinstance(model, str):
                return self.error_json(400, "A model ID is required. Use GET /v1/models.", "bad_request")
            if model in hub.entries:
                kind = catalog.kind_for(hub.entries[model])
                want = KIND_PATHS.get(kind, "/v1/chat/completions")
                if (path in KIND_PATHS.values() or kind in KIND_PATHS) and path != want:
                    return self.error_json(400, f"{model} is a{'n' if kind == 'image' else ''} {kind} model; "
                                                f"use {want}.", "wrong_endpoint")
            self.owner = data.pop("_validation", None)
            if self.owner is not None:
                if not isinstance(self.owner, str) or not re.fullmatch("[0-9a-f]{32}", self.owner):
                    return self.error_json(400, "Invalid validation ID.", "bad_request")
                body = json.dumps(data).encode()
            entry = hub.entries.get(model)
            if entry is not None and catalog.served_name(entry) != model:
                # The engine answers to a fixed name of its own (HyperQwen); clients keep using the catalog id.
                data["model"] = catalog.served_name(entry)
                body = json.dumps(data).encode()
            with reliability.ClientWatch(self.connection) as self.watch:
                try:
                    with hub.admission.enter(len(body), self.watch):
                        try:
                            return self.generate(model, path, body, data)
                        finally:
                            if self.watch.cancelled.is_set():
                                with hub.cond:
                                    hub.cancelled += 1
                except reliability.Busy:
                    return self.error_json(429, "Generation queue busy.", "queue_busy", 5)

        def generate(self, model, path, body, data):
            if data.get("stream") and path not in KIND_PATHS.values():
                return self.stream(model, path, body)
            try:
                port = hub.acquire(model, self.watch.check, timeout=NONSTREAM_WAIT, owner=self.owner)
            except HubError as e:
                return self.error_json(e.status, str(e), e.code, e.retry_after)
            try:
                self.forward(port, path, body)
            finally:
                hub.release()

        def forward(self, port, path, body):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=86400)
            try:
                conn.connect()
                upstream = conn.sock
                self.watch.bind(lambda: upstream.shutdown(socket.SHUT_RDWR))
                conn.request("POST", path, body, {"Content-Type": "application/json"})
                resp = conn.getresponse()
                if resp.status >= 400:
                    return self.error_json(resp.status, "Engine rejected request.", "backend_error")
                payload = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (OSError, http.client.HTTPException):
                self.watch.check()
                self.error_json(503, "Engine connection failed; see /content/hub_logs.", "backend_unavailable")
            finally:
                conn.close()

        def stream(self, model, path, body):
            # Headers go out at once so the client (and any proxy) sees progress while a model loads.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            lock = threading.Lock()

            def write(chunk):
                with lock:
                    self.wfile.write(chunk)
                    self.wfile.flush()

            def event_error(status, message, code):
                write(b"data: " + json.dumps({"error": {"message": message, "code": code, "status": status}}).encode()
                      + b"\n\ndata: [DONE]\n\n")
            last = [time.monotonic()]

            def progress():
                self.watch.check()
                if time.monotonic() - last[0] >= KEEPALIVE:
                    write(f": loading {model} - {hub.phase}\n\n".encode())
                    last[0] = time.monotonic()
            try:
                port = hub.acquire(model, progress, timeout=STREAM_WAIT, owner=self.owner)
            except HubError as e:
                return event_error(e.status, str(e), e.code)
            except OSError:
                return
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=86400)
            try:
                conn.connect()
                upstream = conn.sock
                self.watch.bind(lambda: upstream.shutdown(socket.SHUT_RDWR))
                conn.request("POST", path, body, {"Content-Type": "application/json"})
                resp = conn.getresponse()
                if resp.status != 200:
                    return event_error(resp.status, "Engine rejected request.", "backend_error")
                while chunk := resp.read1(65536):
                    write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                self.watch.cancelled.set()
            except (OSError, http.client.HTTPException):
                self.watch.check()
                try:
                    event_error(503, "Engine connection failed; see /content/hub_logs.", "backend_unavailable")
                except OSError:
                    pass
            finally:
                conn.close()
                hub.release()

    return Handler


def make_server(hub, token, host="127.0.0.1", port=8000):
    ThreadingHTTPServer.daemon_threads = True
    return ThreadingHTTPServer((host, port), make_handler(hub, token))
