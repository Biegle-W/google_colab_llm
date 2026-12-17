# /// script
# requires-python = ">=3.12"
# dependencies = ["google-colab-cli==0.8.0", "requests>=2.32", "websocket-client>=1.8"]
# ///
"""Loopback OpenAI API for a Colab notebook. Never creates or deletes runtimes."""
import argparse
import base64
import contextlib
import datetime
import getpass
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import secrets
import signal
import sys
import threading
import time
import uuid
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.colab_client.reliability import Admission, Busy, ClientWatch
from tools.colab_client.privacy import clean

MCP = "https://colaboratory.googleapis.com/mcp"
MAX_BODY = 8 * 1024 * 1024
GET = {"/health", "/v1/models", "/v1/hub/status"}
POST = {"/v1/chat/completions", "/v1/completions"}
MARKER = "/tmp/colab-llm-gateway.json"


class GatewayError(Exception):
    """Safe to return to the local client."""


def _parse_mcp_reply(response, tool, req_id=1):
    raw = response.text.strip()
    ctype = ""
    headers = getattr(response, "headers", None)
    if isinstance(headers, dict):
        ctype = headers.get("Content-Type") or headers.get("content-type") or ""
    if "text/event-stream" in ctype.lower() or raw.startswith(("data:", "event:")) or "\ndata:" in raw:
        events = []
        buf = []
        for line in raw.replace("\r\n", "\n").splitlines():
            if not line.strip():
                if buf:
                    events.append("\n".join(buf))
                    buf = []
                continue
            if line.startswith("data:"):
                part = line[5:]
                if part.startswith(" "):
                    part = part[1:]
                buf.append(part)
        if buf:
            events.append("\n".join(buf))
        parsed = []
        for payload in events:
            text = payload.strip()
            if not text or text == "[DONE]":
                continue
            try:
                obj = json.loads(text)
            except ValueError:
                continue
            if isinstance(obj, dict):
                parsed.append(obj)
        for obj in parsed:
            if obj.get("id") == req_id and ("result" in obj or "error" in obj):
                return obj
        raise GatewayError(f"Colab {tool} returned no matching JSON-RPC response in event stream.")
    return response.json()


class Colab:
    def __init__(self, project, runtime=None):
        from colab_cli.auth import get_credentials
        self.auth = get_credentials()
        self.project = project
        self.runtime = runtime
        self.lock = threading.RLock()
        self.cached = None
        self.until = 0

    def call(self, tool, **args):
        with self.lock:
            return self._call(tool, **args)

    def _call(self, tool, **args):
        response = self.auth.post(MCP, headers={"X-Goog-User-Project": self.project,
                                  "Accept": "application/json, text/event-stream"},
                                  json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": tool, "arguments": args}},
                                  timeout=60, allow_redirects=False)
        reply = _parse_mcp_reply(response, tool, req_id=1)
        result = reply.get("result", {})
        if response.ok and tool == "delete_session" and "result" in reply and not result.get("isError"):
            return
        if not response.ok or result.get("isError") or "structuredContent" not in result:
            raise GatewayError(f"Colab {tool} failed. Check Colab login and quota project.")
        return result["structuredContent"]

    def connection(self):
        with self.lock:
            if time.time() < self.until:
                return self.cached
            if self.runtime:
                runtime = self.call("get_runtime", name=self.runtime)
            else:
                available = self.call("list_runtimes").get("runtimes", [])
                if len(available) != 1:
                    raise GatewayError("Start one notebook, or select its runtimes/... name with --runtime.")
                runtime = available[0]
            info = runtime["connectionInfo"]
            url = info["url"].rstrip("/")
            parsed = urlsplit(url)
            if parsed.scheme != "https" or not (parsed.hostname or "").endswith(
                    (".colab.dev", ".googleusercontent.com")):
                raise GatewayError("Unexpected Colab proxy address.")
            expiry = datetime.datetime.fromisoformat(info["expireTime"].replace("Z", "+00:00"))
            self.cached = (url, {"X-Colab-Runtime-Proxy-Token": info["token"]}, runtime["name"])
            self.until = min(time.time() + 60, expiry.timestamp() - 120)
            return self.cached

    def invalidate(self):
        with self.lock:
            self.until = 0


# Only fixed Python and base64 data cross the execution boundary. The key stays
# in the notebook's key file. History is disabled on the dedicated kernel.
def relay(encoded):
    import base64
    import hashlib
    import hmac
    import http.client
    import json
    from pathlib import Path

    def emit(*parts):
        print(json.dumps(parts), flush=True)

    marker, digest, method, path, data = json.loads(base64.b64decode(encoded))
    if not Path(marker).is_file():
        emit("error", "Select google in notebook cell 6.")
        return
    config = json.loads(Path(marker).read_text())
    key = Path(config["keyfile"]).read_text(encoding="utf-8-sig").strip()
    # Standalone clients use the hub key. Managed dsh authenticates locally
    # with a fresh key and the OAuth-authorized kernel reads the hub key here.
    if digest is not None and not hmac.compare_digest(hashlib.sha256(key.encode()).hexdigest(), digest):
        emit("error", "The notebook and gateway API keys differ.")
        return
    conn = http.client.HTTPConnection("127.0.0.1", int(config["port"]), timeout=3600)
    try:
        conn.request(method, path, base64.b64decode(data),
                     {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        response = conn.getresponse()
        sse = response.getheader("Content-Type", "").startswith("text/event-stream")
        emit("head", response.status, sse, response.getheader("Retry-After"))
        seq = 0
        while chunk := response.read1(32768):
            emit("body", seq, base64.b64encode(chunk).decode())
            seq += 1
        emit("end", seq)
    finally:
        conn.close()


def source(key, method, path, body, marker=MARKER):
    import inspect
    digest = hashlib.sha256(key.encode()).hexdigest() if key is not None else None
    data = [marker, digest, method, path,
            base64.b64encode(body).decode()]
    encoded = base64.b64encode(json.dumps(data).encode()).decode()
    return inspect.getsource(relay) + f"\nrelay('{encoded}')"


def frames(ws, code):
    mid = uuid.uuid4().hex
    header = dict(msg_id=mid, session=ws.client_id, username="gateway", version="5.3",
                  date=datetime.datetime.now(datetime.timezone.utc).isoformat(), msg_type="execute_request")
    ws.send(json.dumps(dict(header=header, parent_header={}, metadata={}, channel="shell",
                            content=dict(code=code, silent=False, store_history=False,
                                         user_expressions={}, allow_stdin=False, stop_on_error=True))))
    pending = ""
    seq = 0
    ended = False
    while True:
        msg = json.loads(ws.recv())
        if msg.get("parent_header", {}).get("msg_id") != mid:
            continue
        kind, content = msg["header"]["msg_type"], msg["content"]
        if kind == "error":
            raise GatewayError("Kernel relay failed. Check the notebook hub and Drive mount.")
        if kind == "status" and content["execution_state"] == "idle":
            if not ended or pending:
                raise GatewayError("Incomplete kernel output.")
            return
        if kind != "stream" or content["name"] != "stdout":
            continue
        pending += content["text"]
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            frame = json.loads(line)
            if frame[0] == "error":
                raise GatewayError(frame[1])
            if frame[0] == "head":
                yield frame[1:]
            elif frame[0] in ("body", "end") and frame[1] == seq:
                if frame[0] == "end":
                    ended = True
                else:
                    seq += 1
                    yield base64.b64decode(frame[2], validate=True)
            else:
                raise GatewayError("Lost kernel output.")


class Kernel:
    """Own a separate Jupyter kernel. A failed request is never replayed."""
    def __init__(self, colab):
        self.colab = colab
        self.session = None
        self.ws = None
        self._closed = False
        self._lock = threading.RLock()

    def close(self):
        with self._lock:
            ws, self.ws = self.ws, None
            session, self.session = self.session, None
        if ws:
            with contextlib.suppress(Exception):
                ws.close(timeout=1)
        if session:
            try:
                self.colab.call("delete_session", name=session)
            except Exception as e:
                print("Could not confirm gateway session cleanup.", type(e).__name__, file=sys.stderr)

    def shutdown(self):
        with self._lock:
            self._closed = True
        self.close()

    def abort(self):
        with self._lock:
            ws = self.ws
        if ws is not None:
            with contextlib.suppress(Exception):
                ws.abort()  # wake recv; request() owns session deletion

    def _check_open(self):
        with self._lock:
            if self._closed:
                raise GatewayError("Gateway is shutting down.")

    def request(self, code):
        import requests
        import websocket
        try:
            self._check_open()
            url, headers, runtime = self.colab.connection()
            self._check_open()
            if self.session and not self.session.startswith(runtime + "/sessions/"):
                self.close()
            if not self.session:
                sid = "gateway-" + uuid.uuid4().hex
                session_name = runtime + "/sessions/" + sid
                with self._lock:
                    if self._closed:
                        raise GatewayError("Gateway is shutting down.")
                    self.session = session_name
                self.colab.call("create_session", parent=runtime, sessionId=sid)
                self._check_open()
                r = requests.get(url + "/api/sessions", headers=headers, timeout=45,
                                 allow_redirects=False)
                r.raise_for_status()
                self.kid = next(item["kernel"]["id"] for item in r.json() if item["name"] == sid)
            # Renew between requests. Never replay a partially delivered completion.
            if self.ws and (time.monotonic() - self.opened > 2700 or
                            time.monotonic() - self.last_used > 60):
                with contextlib.suppress(Exception):
                    self.ws.close(timeout=1)
                self.ws = None
            endpoint = url.replace("https://", "wss://", 1) + "/api/kernels/" + self.kid
            if self.ws is None:
                self._check_open()
                sid = uuid.uuid4().hex
                ws = websocket.create_connection(endpoint + "/channels?session_id=" + sid,
                                                 header=headers, timeout=60, suppress_origin=True,
                                                 redirect_limit=0)
                if ws.status != 101:
                    with contextlib.suppress(Exception):
                        ws.close(timeout=1)
                    raise GatewayError(f"Handshake returned {ws.status}.")
                ws.client_id = sid
                ws.settimeout(600)
                with self._lock:
                    if self._closed:
                        with contextlib.suppress(Exception):
                            ws.close(timeout=1)
                        raise GatewayError("Gateway is shutting down.")
                    self.ws = ws
                self.opened = time.monotonic()
            self.watch.check()
            yield from frames(self.ws, code)
            self.last_used = time.monotonic()
        except BaseException:
            self.colab.invalidate()
            self.close()
            raise


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def log_message(self, *args):
        pass  # Never log prompts, query strings or credentials.

    def fail(self, status, message):
        data = json.dumps({"error": {"message": message, "type": "gateway_error"}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Connection", "close")
        if status == 429:
            self.send_header("Retry-After", "5")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_api(self):
        self.close_connection = True
        if not hmac.compare_digest(self.headers.get("Authorization", "").encode(),
                                   ("Bearer " + self.server.key).encode()):
            return self.fail(401, "A valid hub API key is required.")
        path = urlsplit(self.path).path
        if self.command == "GET":
            if path not in GET and not re.fullmatch(r"/v1/models/[\w.%-]+", path):
                return self.fail(404, "Unsupported endpoint.")
            body = b""
        else:
            owner = getattr(self.server, "validation", None)
            if path not in POST and not (owner and path == "/v1/hub/unload"):
                return self.fail(404, "Unsupported endpoint.")
            length = self.headers.get("Content-Length", "")
            if self.headers.get("Transfer-Encoding") or not re.fullmatch(r"[0-9]{1,10}", length):
                return self.fail(400, "Supply a Content-Length.")
            if not 0 < int(length) <= MAX_BODY:
                return self.fail(413, "Request exceeds the 8 MiB limit or is empty.")
            try:
                body = self.server.admission.read(self.rfile, int(length))
            except Busy:
                return self.fail(429, "Too many uploads.")
            if len(body) != int(length):
                return self.fail(400, "Incomplete request.")
            if path == "/v1/hub/unload" and body != json.dumps({"instance": owner}).encode():
                return self.fail(403, "Only the validation engine may be unloaded.")
        with ClientWatch(self.connection) as watch:
            try:
                with self.server.admission.enter(len(body), watch):
                    kernel = self.server.pool.get_nowait()
                    try:
                        kernel.watch = watch
                        watch.bind(getattr(kernel, "abort", None))
                        self.forward(kernel, path, body)
                    finally:
                        watch.stop()  # detach before another request can borrow the kernel
                        kernel.watch = None
                        self.server.pool.put(kernel)
            except Busy:
                self.fail(429, "Gateway queue busy. Try again shortly.")

    def forward(self, kernel, path, body):
        sent = False
        try:
            hub_key = None if getattr(self.server, "managed_dsh", False) else self.server.key
            code = source(hub_key, self.command, path, body)
            with contextlib.closing(kernel.request(code)) as chunks:
                status, stream, retry = next(chunks)
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.send_header("Transfer-Encoding", "chunked")
                if retry and re.fullmatch(r"[0-9]+", retry):
                    self.send_header("Retry-After", retry)
                sent = True
                self.end_headers()
                for data in chunks:
                    self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            if not sent and not kernel.watch.cancelled.is_set():
                self.fail(502, "Colab disconnected.")
        except Exception as e:
            if kernel.watch.cancelled.is_set():
                return
            print("Gateway request failed", type(e).__name__, flush=True, file=sys.stderr)
            if not sent and not kernel.watch.cancelled.is_set():
                self.fail(502, clean(str(e)) if isinstance(e, GatewayError) else "Colab connection failed.")

    do_GET = do_POST = handle_api


class _GatewayServer(ThreadingHTTPServer):
    daemon_threads = True


@contextlib.contextmanager
def gateway(colab, port, workers, key):
    """Own the loopback listener and dedicated kernels, never the runtime."""
    with _GatewayServer(("127.0.0.1", port), Handler) as server:
        server.managed_dsh = key is None
        server.key = secrets.token_urlsafe(32) if server.managed_dsh else key
        server.admission = Admission(workers)
        server.pool = queue.LifoQueue()
        kernels = [Kernel(colab) for _ in range(workers)]
        for kernel in kernels:
            server.pool.put(kernel)
        try:
            yield server
        finally:
            for kernel in kernels:
                if hasattr(kernel, "_lock") and hasattr(kernel, "_closed"):
                    with kernel._lock:
                        kernel._closed = True
                kernel.close()


@contextlib.contextmanager
def dsh_gateway(colab, port, workers, validation=None):
    with gateway(colab, port, workers, None) as server:
        server.validation = validation
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, server.key
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("COLAB_QUOTA_PROJECT"))
    parser.add_argument("--list", action="store_true", help="List runtime names and exit")
    parser.add_argument("--runtime", help="Pin an existing runtimes/... name instead of auto-discovery")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--key-file", type=Path, help="Local copy of the private hub API key")
    args = parser.parse_args()
    if not args.project:
        parser.error("Set GOOGLE_CLOUD_PROJECT, COLAB_QUOTA_PROJECT, or pass --project.")
    colab = Colab(args.project, args.runtime)
    if args.list:
        for runtime in colab.call("list_runtimes").get("runtimes", []):
            print(runtime["name"], runtime["runtimeSpec"]["accelerator"])
        return
    key = (args.key_file.read_text(encoding="utf-8-sig") if args.key_file else os.getenv("COLAB_LLM_API_KEY")
           or getpass.getpass("Notebook hub API key: ")).strip()
    if len(key) < 24:
        parser.error("Use the full notebook hub API key from access/api_key.txt.")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with gateway(colab, args.port, args.workers, key) as server:
        print(f"Colab gateway http://127.0.0.1:{server.server_port}/v1", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
