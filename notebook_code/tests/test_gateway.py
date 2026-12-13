"""Gateway tests with local HTTP and simulated Jupyter messages."""
import contextlib
import datetime
import io
import json
from pathlib import Path
import queue
import tempfile
import threading
import unittest
from unittest.mock import Mock
import urllib.error
import urllib.request

from notebook_code import tunnel
from tools import colab_gateway as gw


class Socket:
    client_id = "test"

    def send(self, msg):
        assert json.loads(msg)["header"]["session"] == self.client_id
        self.mid = json.loads(msg)["header"]["msg_id"]
        self.lines = iter(['["head",200,true,null]\n["bo', 'dy",0,"YWJj"]\n["end",1]\n'])

    def recv(self):
        part = next(self.lines, None)
        return json.dumps({"parent_header": {"msg_id": self.mid},
                           "header": {"msg_type": "stream" if part else "status"},
                           "content": {"execution_state": "idle", "name": "stdout", "text": part}})


class Gateway(unittest.TestCase):
    def test_choice_and_marker(self):
        pick = tunnel.choose_connection(None, True, lambda _: "6", lambda *_: None)
        self.assertEqual(pick, ("google", "google", False, False))
        self.assertEqual(tunnel.choose_connection("google", True, lambda _: "", lambda *_: None), pick)
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "gateway"
            tunnel.configure_gateway(8000, "/private/api_key", marker)
            self.assertEqual(json.loads(marker.read_text()), {"port": 8000, "keyfile": "/private/api_key"})
            self.assertEqual(marker.stat().st_mode & 0o777, 0o600)
            tunnel.configure_gateway(marker=marker)
            self.assertFalse(marker.exists())

    def test_frames(self):
        self.assertEqual(list(gw.frames(Socket(), "test")), [[200, True, None], b"abc"])
        class Dropped(Socket):
            def send(self, msg):
                super().send(msg)
                self.lines = iter(['["end",1]\n'])
        with self.assertRaises(gw.GatewayError):
            list(gw.frames(Dropped(), "test"))

    def test_discover_and_refresh(self):
        colab = gw.Colab.__new__(gw.Colab)
        colab.lock, colab.until, colab.runtime = threading.Lock(), 0, None
        colab.call = Mock(return_value={"runtimes": [{}, {}]})
        with self.assertRaises(gw.GatewayError):
            colab.connection()
        colab.runtime = "runtimes/test"
        expiry = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=90)
        colab.call.return_value = {"name": "runtimes/test", "connectionInfo": {"url": "https://example.colab.dev",
                                   "token": "old", "expireTime": expiry.isoformat()}}
        colab.connection()
        colab.call.return_value["connectionInfo"]["token"] = "new"
        self.assertEqual(colab.connection()[1]["X-Colab-Runtime-Proxy-Token"], "new")
        colab.call.assert_called_with("get_runtime", name=colab.runtime)

    def test_end_to_end(self):
        key = "test-only-key-for-local-mock"
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            def serve(handler):
                server = stack.enter_context(gw.ThreadingHTTPServer(("127.0.0.1", 0), handler))
                threading.Thread(target=server.serve_forever, daemon=True).start()
                stack.callback(server.shutdown)
                return server

            class Hub(gw.BaseHTTPRequestHandler):
                def do_POST(self):
                    data = self.rfile.read(int(self.headers["Content-Length"]))
                    self.send_response(200 if self.headers["Authorization"] == "Bearer " + key else 401)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(data + b"\n\ndata: [DONE]\n\n")

            remote = serve(Hub)
            marker = Path(tmp) / "marker"
            secret = Path(tmp) / "api_key"
            secret.write_text(key)
            tunnel.configure_gateway(remote.server_port, secret, marker)
            class Kernel:
                def request(self, code):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        exec(code, {})
                    lines = out.getvalue().splitlines(keepends=True)
                    class Reply(Socket):
                        def send(self, msg):
                            super().send(msg)
                            self.lines = iter(lines)
                    yield from gw.frames(Reply(), code)

            local = serve(gw.Handler)
            local.key = key
            local.admission = gw.Admission()
            local.pool = queue.Queue()
            local.pool.put(Kernel())
            url = f"http://127.0.0.1:{local.server_port}/v1/chat/completions"
            body = b"data: '); raise Exception() #"
            original = gw.source
            def source(*args):
                code = original(*args, marker=str(marker))
                self.assertNotIn(key, code)
                self.assertNotIn(body.decode(), code)
                return code
            with unittest.mock.patch.object(gw, "source", source):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(url, data=body)
                self.assertEqual(error.exception.code, 401)
                error.exception.close()
                req = urllib.request.Request(url, data=body, headers={"Authorization": "Bearer " + key})
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.read(), body + b"\n\ndata: [DONE]\n\n")
                    self.assertEqual(r.headers["Content-Type"], "text/event-stream")

    def test_managed_dsh_uses_separate_key_and_cleans_up(self):
        from tools import colab_dsh
        import socket
        from unittest.mock import patch

        kernel = Mock()
        def iter_response(code):
            yield [200, False, None]
            yield b'{"data":[{"id":"demo","name":"Test","context_length":8192}]}'

        kernel.request.side_effect = iter_response
        with patch.object(gw, "Kernel", return_value=kernel), patch.object(gw, "source", wraps=gw.source) as source:
            with gw.dsh_gateway(Mock(), 0, 1) as (port, key):
                self.assertGreaterEqual(len(key), 32)
                with self.assertRaises(SystemExit):
                    colab_dsh.discover(port, "incorrect")
                kernel.request.assert_not_called()
                self.assertEqual(colab_dsh.discover(port, key)[0]["id"], "demo")
                self.assertIsNone(source.call_args.args[0])
                self.assertNotIn(key, kernel.request.call_args.args[0])
            kernel.close.assert_called_once()
            with socket.socket() as client:
                self.assertNotEqual(client.connect_ex(("127.0.0.1", port)), 0)

    def test_generated_llm_uses_google_without_prompt(self):
        from notebook_code.make_engine_notebooks import build_notebook
        for engine, chat in [("llama", True), ("comfyui", False)]:
            cells = build_notebook(engine)["cells"]
            code = next("".join(c["source"]) for c in cells if "tunnel.choose_connection(" in "".join(c["source"]))
            self.assertEqual('CONNECTION = "google"' in code, chat)
            if chat:
                start = code.index("last_connection =")
                end = code.index('if TUNNEL == "cloudflare-named"', start)
                scope = dict(saved={"connect": "both"}, CONNECTION="google", tunnel=tunnel)
                with unittest.mock.patch.object(tunnel, "choose_connection", side_effect=AssertionError):
                    exec(code[start:end], scope)
                self.assertEqual(scope["TUNNEL"], "google")
                self.assertFalse(scope["OPEN_DSH"])

    def test_dsh_launch_uses_local_web_and_temporary_overlay(self):
        from tools import colab_dsh
        from unittest.mock import patch
        import sys

        model = {"id": "demo", "name": "Test", "context_length": 8192}
        def run(command, env):
            self.assertEqual(command[1:3], ["--profile", "web"])
            self.assertEqual(command[-4:], ["--host", "127.0.0.1", "--port", "0"])
            self.assertEqual(env["COLAB_LLM_API_KEY"], "ephemeral")
            overlay = Path(command[4]).read_text()
            self.assertIn("http://127.0.0.1:4567/v1", overlay)
            self.assertNotIn("ephemeral", overlay)
            return 0

        with (patch.object(sys, "argv", ["colab_dsh.py", "--project", "test", "--dsh", sys.executable]),
              patch.object(colab_dsh, "Colab") as colab,
              patch.object(colab_dsh, "dsh_gateway", return_value=contextlib.nullcontext((4567, "ephemeral"))) as start,
              patch.object(colab_dsh, "discover", return_value=[model]),
              patch.object(colab_dsh.signal, "signal"),
              patch.object(colab_dsh.subprocess, "call", side_effect=run) as launch):
            self.assertEqual(colab_dsh.main(), 0)
            start.assert_called_once_with(colab.return_value, 0, 2, validation=None)
            self.assertFalse(Path(launch.call_args.args[0][4]).exists())
