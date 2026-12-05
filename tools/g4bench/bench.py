import json, time, random, requests
def _bench(model, port=8000, auth=None, target_tokens=3500, max_tokens=512, seed=None):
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
    t0 = time.time(); t_first = None; n_chunks = 0; usage = None; out = []
    with requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", headers=auth, json=body,
                       stream=True, timeout=1800, proxies={"http": None, "https": None}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            j = json.loads(data)
            if j.get("usage"):
                usage = j["usage"]
            for c in j.get("choices") or []:
                d = c.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    if t_first is None:
                        t_first = time.time()
                    n_chunks += 1
                    out.append(d.get("content") or "")
    t_end = time.time()
    pt = (usage or {}).get("prompt_tokens")
    ct = (usage or {}).get("completion_tokens") or n_chunks
    ttft = t_first - t0
    res = {"model": model, "prompt_tokens": pt, "ttft_s": round(ttft, 2),
           "prefill_tok_s": round(pt / ttft) if pt else None,
           "completion_tokens": ct, "decode_tok_s": round((ct - 1) / (t_end - t_first), 1),
           "usage_reported": usage is not None, "sample": "".join(out)[:300]}
    print(json.dumps(res, indent=1))
    return res
BENCH = _bench(MODEL, PORT, AUTH)
