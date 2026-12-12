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
