# ggml-org now ships the Qwen4 GGUFs as 3 shards; main's catalog still names one file. Patches the catalog of the
# notebook's packed hub code (and main's clone, when present) in place. Run from cell 1, after the hub-code cell.
import json, os
for _cp in ("/content/notebook_code/notebook_code/catalog.json", "/content/repo_main/notebook_code/catalog.json"):
    if not os.path.isfile(_cp):
        continue
    _cat = json.load(open(_cp))
    for _e in _cat:
        _q = {"qwen4-35b-a3b-q8": "Q8_0", "qwen4-35b-a3b-q4": "Q4_K_M"}.get(_e["id"])
        if _q:
            _s = [f"Qwen4-35B-A3B-{_q}-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
            _e["files"] = _s + [f for f in _e["files"] if f.startswith("mtp-")]; _e["model_file"] = _s[0]
    json.dump(_cat, open(_cp, "w"), indent=1)
