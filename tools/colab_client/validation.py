"""Optional end-to-end chat and real dsh read test. Reports contain no prompts or credentials."""
import contextlib
import http.client
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time

from . import dsh_web


def check_events(events, nonce):
    calls = [e for e in events if e.get("type") == "tool_call"]
    results = [e for e in events if e.get("type") == "tool_result"]
    finals = [e for e in events if e.get("type") == "final"]
    if not (len(calls) == len(results) == len(finals) == 1 and calls[0].get("tool") == "read"
            and calls[0].get("callId") and results[0].get("callId") == calls[0]["callId"]
            and results[0].get("status") == "completed" and nonce in str(results[0].get("result"))
            and finals[0].get("text", "").strip() == nonce
            and events.index(calls[0]) < events.index(results[0]) < events.index(finals[0])):
        raise RuntimeError("Expected one completed dsh read and an exact follow-up answer.")


def harness(command, port, key, model, path=None):
    with tempfile.TemporaryDirectory(prefix="colab-read-") as tmp:
        root = Path(tmp)
        work = root / "work"
        work.mkdir()
        nonce = secrets.token_hex(12)
        (work / "fixture.txt").write_text(nonce)
        patch = root / "provider.yml"
        dsh_web.write_patch(patch, [model], port)
        env = dict(HOME=tmp, DSH_HOME=str(root / "profile"), PATH=path or os.environ["PATH"],
                   COLAB_LLM_API_KEY=key, LANG="en_US.UTF-8")
        args = [*command, "--profile", "headless", "--patch", str(patch), "--json",
                "--permission-mode", "read-only", "--approval-policy", "never",
                "Use the read tool exactly once to read fixture.txt in the current directory. "
                "Use no other tools. Reply with only the exact file contents."]
        try:
            run = subprocess.run(args, env=env, cwd=work, timeout=600, capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            raise RuntimeError("dsh timed out.") from None
        if run.returncode:
            raise RuntimeError(f"dsh failed in the temporary test workspace (exit {run.returncode}).")
        events = []
        for line in run.stdout.splitlines():
            with contextlib.suppress(ValueError):
                event = json.loads(line)
                if isinstance(event, dict):
                    events.append(event)
        check_events(events, nonce)


def metrics(usage, timings, first, last):
    count = usage.get("completion_tokens")
    decode = timings.get("predicted_per_second")
    if decode is None and count and count > 1 and last > first:
        decode = round((count - 1) / (last - first), 2)
    return dict(prefill_tps=timings.get("prompt_per_second"), ttft_s=round(first, 4),
                decode_tps=decode, prompt_tokens=usage.get("prompt_tokens"), output_tokens=count,
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))


def measure(response, start):
    first = last = None
    usage, timings = {}, {}
    chunks = 0
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if chunks < 2:
                raise RuntimeError("Expected multiple nonempty chat deltas.")
            return metrics(usage, timings, first, last)
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError("Engine returned a streaming error.")
        usage.update(event.get("usage") or {})
        timings.update(event.get("timings") or {})
        for choice in event.get("choices", []):
            if (choice.get("delta") or {}).get("content"):
                last = time.monotonic() - start
                if first is None:
                    first = last
                chunks += 1
    raise RuntimeError("Incomplete stream.")


def validate(port, key, command, model_id=None, path=None, owner=None):
    owner = owner or secrets.token_hex(16)

    @contextlib.contextmanager
    def request(route, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
        try:
            conn.request("GET" if body is None else "POST", "/v1/" + route,
                         None if body is None else json.dumps(body),
                         {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            with conn.getresponse() as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Validation {route} returned HTTP {resp.status}.")
                yield resp
        finally:
            conn.close()

    def api(route, body=None):
        with request(route, body) as resp:
            return json.load(resp)

    def status():
        return api("hub/status")

    def wait_for(predicate, seconds=30):
        deadline = time.monotonic() + seconds
        while True:
            current = status()
            if predicate(current):
                return current
            if time.monotonic() > deadline:
                raise RuntimeError("Validation timed out waiting for hub cleanup.")
            time.sleep(.5)

    models = api("models")["data"]
    def fresh_status():
        st = status()
        seq = st.get("sample_id")
        return st if seq is None else wait_for(lambda cur: cur["sample_id"] > seq)

    before = fresh_status()
    if before["loading"] or before["inflight"] or before["queue"]["queued"]:
        raise RuntimeError("Validation requires an idle hub.")
    chosen = model_id or before["active"]
    model = next((m for m in models if m.get("kind", "chat") == "chat" and
                  (not chosen or m["id"] == chosen)), None)
    if not model or before["active"] not in (None, model["id"]):
        raise RuntimeError("Select an available chat model and unload other models first.")
    cold = not before["active"]
    report = dict(model=model["id"], engine=model["backend"], context=model["context_length"],
                  quant=model.get("quant"), storage=model.get("storage"), gpu=before["gpu"],
                  before=before["resources"], start="cold" if cold else "warm")
    chat = dict(model=model["id"], messages=[dict(role="user", content="Count from one to twenty in words.")],
                max_tokens=128, stream=True, stream_options={"include_usage": True})
    failed = False
    try:
        start = time.monotonic()
        with request("chat/completions", dict(chat, _validation=owner) if cold else chat) as resp:
            report.update(measure(resp, start))
        loaded = fresh_status()
        report["loaded"] = loaded["resources"]
        plain = api("chat/completions", dict(model=model["id"], messages=chat["messages"], max_tokens=128))
        content = ((plain.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if not content.strip():
            raise RuntimeError("Empty chat completion.")
        start = time.monotonic()
        harness(command, port, key, model, path)
        report["dsh_read_followup_s"] = round(time.monotonic() - start, 3)
        previous = wait_for(lambda st: not st["inflight"] and not st["queue"]["queued"])["cancelled"]
        with request("chat/completions", dict(chat, max_tokens=1024,
                     messages=[dict(role="user", content="Count slowly to 1000, one number per line.")])) as resp:
            # Close after headers, while the engine is generating.
            pass
        wait_for(lambda st: st["cancelled"] > previous and not st["inflight"])
        report["cancelled"] = True
    except BaseException:
        failed = True
        raise
    finally:
        if cold:
            try:
                current = wait_for(lambda st: not st["inflight"] and not st["loading"], 90)
                if current["instance"] == owner:
                    api("hub/unload", {"instance": owner})
                    baseline = before["resources"].get("gpu_free_mib")
                    if baseline is not None:
                        last_sample = status().get("sample_id")
                        if last_sample is not None:
                            after = wait_for(lambda st: (st.get("sample_id") or 0) > last_sample
                                             and not st["active"]
                                             and st["resources"].get("gpu_free_mib") is not None
                                             and st["resources"]["gpu_free_mib"] >= baseline - 256, 90)
                            report["after"] = after["resources"]
                            report["cleanup"] = "GPU released"
                        else:
                            report["cleanup"] = "unloaded, GPU unverified"
                    else:
                        report["cleanup"] = "unloaded, GPU unverified"
                else:
                    report["cleanup"] = "no owned engine"
            except Exception as cleanup_err:
                if not failed:
                    raise
                report["cleanup"] = f"cleanup failed: {cleanup_err}"
        else:
            report["cleanup"] = "preserved existing engine"
    return report
