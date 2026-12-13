import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock, patch

from notebook_code import backends, catalog, prepare, recommend, transformers_server as worker


TOOL = {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
CALL = '<tool_call>\n{"name":"read","arguments":{"file_path":"fixture.txt"}}\n</tool_call>'


class TransformersTest(unittest.TestCase):
    def test_t4_catalog_and_launch(self):
        entry = prepare.pick("transformers", "t4")
        self.assertEqual(entry["repo"], "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(prepare.recommended_models("t4"), [entry["id"]])
        self.assertEqual([x for x in recommend.notebook_plan() if x[0] == "t4"],
                         [("t4", "transformers", entry["id"])])
        self.assertEqual(catalog.context_for(entry, 16.1), 16384)
        cmd = backends.command(entry, "/model", 16384, {"python": "/py"}, port=1234)
        self.assertEqual(cmd, ["/py", "-m", "notebook_code.transformers_server", "--model", "/model",
                               "--id", entry["id"], "--ctx", "16384", "--port", "1234"])

    def test_untrusted_markup_is_not_executable(self):
        for text in (CALL[:-1], CALL.replace("read", "other"), CALL.replace("read", ""),
                     "<tool_call>invalid</tool_call>", CALL + CALL[:-1]):
            self.assertEqual(worker.assistant_message(text, {"read"}), dict(role="assistant", content=text))
        self.assertNotIn("tool_calls", worker.assistant_message(CALL, set()))

    def test_call_and_result_are_rendered_in_followup(self):
        assistant = worker.assistant_message(CALL, {"read"})
        function = assistant["tool_calls"][0]["function"]
        self.assertEqual(json.loads(function["arguments"]), {"file_path": "fixture.txt"})
        tok = Mock(return_value=SimpleNamespace(input_ids=SimpleNamespace(shape=(1, 40))))
        messages = [assistant, dict(role="tool", content=[dict(type="text", text="nonce")])]
        body = dict(messages=messages, tools=[TOOL], max_tokens=200)
        _, names, options = worker.prepare_chat(body, tok, 100)
        self.assertEqual(names, {"read"})
        self.assertEqual(options, dict(max_new_tokens=60, do_sample=False))
        self.assertEqual(function["arguments"], {"file_path": "fixture.txt"})
        self.assertEqual(messages[-1]["content"], "nonce")
        with self.assertRaises(ValueError):
            worker.prepare_chat(body, tok, 40)

    def test_openai_wire_format(self):
        tok = Mock(return_value=SimpleNamespace(input_ids=SimpleNamespace(shape=(1, 12))))
        server = ThreadingHTTPServer(("127.0.0.1", 0), worker.handler(None, tok, "test", 1024))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def ask(stream, tools):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            self.addCleanup(conn.close)
            body = dict(model="test", messages=[dict(role="user", content="Read the fixture")],
                        tools=tools, stream=stream, stream_options=dict(include_usage=True))
            conn.request("POST", "/v1/chat/completions", json.dumps(body))
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            if not stream:
                return json.load(response)
            lines = [line[6:].strip() for line in response if line.startswith(b"data: ")]
            self.assertEqual(lines.pop(), b"[DONE]")
            return [json.loads(line) for line in lines]

        with patch.object(worker, "generate", return_value=(CALL, 9)):
            result = ask(False, [TOOL])["choices"][0]
            self.assertEqual(result["finish_reason"], "tool_calls")
            self.assertNotIn("index", result["message"]["tool_calls"][0])
            chunks = ask(True, [TOOL])
            call = chunks[1]["choices"][0]["delta"]["tool_calls"][0]
            self.assertEqual(call["index"], 0)
            self.assertEqual(call["function"]["name"], "read")
            self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(chunks[-1]["usage"]["total_tokens"], 21)

        def plain(*args):
            args[-1]({"content": "hello"})
            args[-1]({"content": " world"})
            return "hello world", 2

        with patch.object(worker, "generate", side_effect=plain):
            chunks = ask(True, [])
            self.assertEqual([c["choices"][0]["delta"]["content"] for c in chunks[1:3]], ["hello", " world"])
