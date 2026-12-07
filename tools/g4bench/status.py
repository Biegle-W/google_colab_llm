# Prints a short summary of the queue results so far (run from the Colab terminal while the queue runs).
import json, os, subprocess, sys
for f in sys.argv[1:] or ["/content/g4_results.jsonl", "/content/a100_results.jsonl"]:
    if not os.path.exists(f):
        continue
    for r in map(json.loads, open(f)):
        b = [(x.get("decode_tok_s"), x.get("prefill_tok_s"), x.get("ttft_s")) for x in r.get("bench", [])]
        print(r["model"], r.get("start_utc"), "cold", r.get("cold_first_request_s", r.get("cold_s")),
              "dl", r.get("download_s"), "inst", r.get("install_s"), b or "", (r.get("error") or "")[:150])
for m in sorted(x for x in os.listdir("/content") if x.startswith("built_")):
    print(m, open("/content/" + m).read()[:60].replace("\n", " "))
print(subprocess.run("df -h /content | tail -1; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader",
                     shell=True, capture_output=True, text=True).stdout)
