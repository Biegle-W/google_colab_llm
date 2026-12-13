import json
import random
import time



def _bench(model, port=8000, auth=None, target_tokens=3500, max_tokens=512, seed=None):
    import requests
    rnd = random.Random(seed if seed is not None else time.time_ns())
    words = ("river stone lantern copper orchard signal harbor meadow quartz falcon timber violet "
             "engine ledger canyon ember glacier prism saddle thistle beacon mosaic cobalt willow").split()
    tag = "".join(rnd.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(12))
    paras = []
    for i in range(max(1, int(target_tokens / 28))):
        paras.append(f"Note {tag}-{i}: " + " ".join(rnd.choice(words) for _ in range(rnd.randint(8, 12))) + ".")
    text = " ".join(paras)
    prompt = (f"Below are {len(paras)} field notes.\n\n{text}\n\nIgnore the notes above. "
              "Write a detailed, roughly 500-word essay about the history of lighthouses.")
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt}]}
    t0 = time.monotonic(); t_first = None; done = False; usage = None; out = []
    with requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", headers=auth, json=body,
                       stream=True, timeout=1800, proxies={"http": None, "https": None}) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1):
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            j = json.loads(data)
            if "error" in j:
                raise RuntimeError("Engine returned a streaming error")
            if j.get("usage"):
                usage = j["usage"]
            for c in j.get("choices") or []:
                d = c.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    t_last = time.monotonic()
                    if t_first is None:
                        t_first = t_last
                    out.append(d.get("content") or "")
    if not done or t_first is None:
        raise RuntimeError("Incomplete or empty benchmark stream")
    pt = (usage or {}).get("prompt_tokens")
    ct = (usage or {}).get("completion_tokens")
    ttft = t_first - t0
    decode = round((ct - 1) / (t_last - t_first), 1) if ct and ct > 1 and t_last > t_first else None
    res = {"model": model, "prompt_tokens": pt, "ttft_s": round(ttft, 2),
           "prefill_tok_s": round(pt / ttft) if pt and ttft > 0 else None,
           "completion_tokens": ct, "decode_tok_s": decode,
           "usage_reported": usage is not None, "sample": "".join(out)[:300]}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    BENCH = _bench(globals()["MODEL"], globals()["PORT"], globals()["AUTH"])
