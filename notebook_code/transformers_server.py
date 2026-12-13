"""Single-GPU chat worker for local Transformers weights with Hermes-style tool calls."""
import argparse
import json
import re
import select
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def prepare_chat(body, tokenizer, ctx):
    messages = body["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("Missing messages")
    for msg in messages:
        if isinstance(msg.get("content"), list):
            if any(p.get("type") != "text" for p in msg["content"]):
                raise ValueError("Text only")
            msg["content"] = "".join(p["text"] for p in msg["content"])
        for call in msg.get("tool_calls") or []:
            function = call["function"]
            if isinstance(function["arguments"], str):
                function["arguments"] = json.loads(function["arguments"])
    choice = body.get("tool_choice", "auto")
    if choice not in ("auto", "none"):
        raise ValueError("Only automatic and disabled tool selection are supported")
    tools = body.get("tools") if choice == "auto" else None
    names = {tool["function"]["name"] for tool in tools or []}
    prompt = tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=False,
                                           add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    available = ctx - inputs.input_ids.shape[1]
    limit = min(available, int(body.get("max_completion_tokens") or body.get("max_tokens", 1024)))
    if limit <= 0:
        raise ValueError("No room for completion")
    temperature = float(body.get("temperature", 0))
    options = dict(max_new_tokens=limit, do_sample=temperature > 0)
    if temperature > 0:
        options.update(temperature=temperature, top_p=float(body.get("top_p", 1)))
    return inputs, names, options


CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def assistant_message(text, names):
    """Only forward complete calls to declared functions. Execution belongs to the client."""
    message = {"role": "assistant", "content": text}
    if not names or "<tool_call>" not in text:
        return message
    calls = []
    for match in CALL.finditer(text):
        try:
            fn = json.loads(match[1])
            if fn["name"] not in names or not isinstance(fn["arguments"], dict):
                return message
        except (KeyError, TypeError, ValueError):
            return message
        calls.append(dict(id="call_" + uuid.uuid4().hex, type="function",
                          function=dict(name=fn["name"], arguments=json.dumps(fn["arguments"]))))
    if calls and len(calls) == text.count("<tool_call>") == text.count("</tool_call>"):
        message.update(content=CALL.sub("", text).strip() or None, tool_calls=calls)
    return message


def generate(model, tokenizer, inputs, options, peer, write):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    stop = threading.Event()

    class Disconnect(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            if stop.is_set():
                return True
            try:
                return bool(select.select([peer], [], [], 0)[0]) and not peer.recv(1, socket.MSG_PEEK)
            except OSError:
                return True

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    result = []

    def run():
        try:
            with torch.inference_mode():
                output = model.generate(**inputs.to("cuda"), **options, streamer=streamer,
                                        stopping_criteria=StoppingCriteriaList([Disconnect()]))
                result.append(output.shape[1] - inputs.input_ids.shape[1])
        except Exception:
            streamer.end()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    pieces = []
    try:
        for piece in streamer:
            if piece:
                pieces.append(piece)
                if write:
                    write({"content": piece})
    finally:
        stop.set()
        thread.join()
    if not result:
        raise RuntimeError("Generation failed")
    return "".join(pieces), result[0]


def handler(model, tokenizer, model_id, ctx):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, obj):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                return self.reply(200, {"data": [{"id": model_id, "object": "model"}]})
            self.reply(404, {})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.reply(404, {})
            with lock:
                try:
                    length = int(self.headers["Content-Length"])
                    if not 0 < length <= 32 << 20:
                        raise ValueError
                    body = json.loads(self.rfile.read(length))
                    if body["model"] != model_id:
                        raise ValueError
                    inputs, names, options = prepare_chat(body, tokenizer, ctx)
                except Exception:
                    return self.reply(400, {"error": {"message": "Invalid chat request or context limit."}})
                try:
                    self.complete(inputs, names, options, body)
                except OSError:
                    pass

        def complete(self, inputs, names, options, body):
            stream = body.get("stream", False)
            meta = dict(id="chatcmpl-" + uuid.uuid4().hex, model=model_id, created=int(time.time()),
                        object="chat.completion.chunk" if stream else "chat.completion")

            def event(value):
                self.wfile.write(b"data: " + json.dumps(value).encode() + b"\n\n")
                self.wfile.flush()

            def emit(delta, finish_reason=None):
                event(dict(meta, choices=[dict(index=0, delta=delta, finish_reason=finish_reason)]))

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                emit({"role": "assistant"})
            # A tool turn must be parsed before forwarding any markup to the client.
            try:
                text, count = generate(model, tokenizer, inputs, options, self.connection,
                                       emit if stream and not names else None)
            except RuntimeError:
                error = {"error": {"message": "Generation failed."}}
                if not stream:
                    return self.reply(500, error)
                event(error)
                self.wfile.write(b"data: [DONE]\n\n")
                return
            prompt = inputs.input_ids.shape[1]
            usage = dict(prompt_tokens=prompt, completion_tokens=count, total_tokens=prompt + count)
            msg = assistant_message(text, names)
            reason = "length" if count >= options["max_new_tokens"] else "stop"
            if "tool_calls" in msg:
                reason = "tool_calls"
            if not stream:
                return self.reply(200, dict(meta, usage=usage,
                                             choices=[dict(index=0, message=msg, finish_reason=reason)]))
            if names:
                msg.pop("role")
                for index, call in enumerate(msg.get("tool_calls", [])):
                    call["index"] = index
                emit(msg)
            emit({}, reason)
            if (body.get("stream_options") or {}).get("include_usage"):
                event(dict(meta, choices=[], usage=usage))
            self.wfile.write(b"data: [DONE]\n\n")

    return Handler


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ctx", required=True, type=int)
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16,
                                                local_files_only=True).to("cuda").eval()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(model, tokenizer, args.id, args.ctx))
    server.serve_forever()


if __name__ == "__main__":
    main()
