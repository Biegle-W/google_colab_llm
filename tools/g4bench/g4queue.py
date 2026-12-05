# G4 queue: after the notebook's Basalt hub is up. Measures Basalt, then switches engine+model in turn.
import os, sys, json, time, threading, subprocess, glob, requests, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import keepalive  # noqa: E402,F401  keeps idle_guard from releasing the VM
# Use main's hub code (Qwen4 catalog, llama.cpp b12977) for every switch after the notebook's own Basalt run.
import subprocess as _sp, sys as _sys
if not os.path.isdir("/content/repo_main"):
    _sp.run("git clone -q --depth 1 -b main https://github.com/Biegle-W/google_colab_llm.git /content/repo_main", shell=True, check=True)
for _k in [k for k in _sys.modules if k == "notebook_code" or k.startswith("notebook_code.")]:
    del _sys.modules[_k]
_sys.path.insert(0, "/content/repo_main")
HUB_DIR = "/content/repo_main"
from notebook_code import install, catalog
from notebook_code.store import ModelStore
P = {"http": None, "https": None}
OUT = "/content/g4_results.jsonl"
PATHS = dict(llama="llama-server", strata="strata", maya="/content/project-maya", tensorfold="tensorfold-native",
             ninfer=install.NINFER_ROOT + "/apps/ninfer-serve", basalt=install.BASALT_ROOT,
             strata_nvfp4=install.STRATA_NVFP4_ROOT)
PATHS["basalt"] = BASALT_ROOT
PATHS["llama"] = LLAMA_BIN
# Qwen4 entries for NInfer and Basalt (not in the catalog yet): written into main's catalog so the hub sees them.
QWEN4_EXTRA = [
    {"id": "ninfer-qwen4-35b-a3b", "name": "Qwen4-35B-A3B (NInfer)", "backend": "ninfer",
     "repo": "neroued/Qwen4-35B-A3B-NInfer", "released": "2026-12-04", "files": ["qwen4_35b_a3b.ninfer"],
     "model_file": "qwen4_35b_a3b.ninfer", "size_gb": 34.2, "gpu_arch": ["120"], "spec": "mtp",
     "draft_tokens": 3, "proposal_head": "optimized", "contexts": [[30, 65536], [90, 131072]],
     "extra_args": ["--ple-placement", "host", "--prefill-chunk", "4096"], "notes": "G4 bench only"},
    {"id": "basalt-qwen4-35b-a3b-nvfp4", "name": "Qwen4-35B-A3B NVFP4 (Basalt main)", "backend": "basalt",
     "repo": "jesdga/Qwen4-35B-A3B-Basalt", "released": "2026-12-04", "files": ["Qwen4-35B-A3B-NVFP4.basalt"],
     "model_file": "Qwen4-35B-A3B-NVFP4.basalt", "size_gb": 45.4, "gpu_arch": ["120"], "kv": "int8",
     "contexts": [[90, 131072]], "notes": "G4 bench only"},
]
_cp = "/content/repo_main/notebook_code/catalog.json"
_cat = json.load(open(_cp))
if not any(e["id"] == "ninfer-qwen4-35b-a3b" for e in _cat):
    for e in _cat:   # one W4A16 download for SGLang and both HyperQwen modes (the user's shared-weights rule)
        if e["id"] in ("qwen3.8-27b-w4a16-sglang", "hyperqwen-qwen3.8-27b-mtp", "hyperqwen-qwen3.8-27b-dflash2"):
            e["weights_dir"] = "qwen3.8-27b-w4a16"
    json.dump(_cat + QWEN4_EXTRA, open(_cp, "w"), indent=1)
exec(open("/content/g4bench/fixcat.py").read())   # Qwen4 GGUF shard names
exec(open('/content/g4bench/bench.py').read().split("BENCH = _bench")[0])   # defines _bench only

def _health(t=5):
    try:
        return requests.get(f"http://127.0.0.1:{PORT}/health", headers=AUTH, timeout=t, proxies=P).status_code == 200
    except requests.RequestException:
        return False

def switch(engine, model):
    global hub_proc, ENGINE, MODEL, HUB_LOG
    try:
        hub_proc.terminate(); hub_proc.wait(90)
    except Exception as e:
        print("previous hub:", e)
    subprocess.run("pkill -TERM -f '[n]otebook_code serve'", shell=True); time.sleep(8)
    ENGINE, MODEL = engine, model
    ents = catalog.for_engines(catalog.load(), [engine]); e = catalog.by_id(ents)[model]
    t0 = time.time()
    if model.startswith("basalt-qwen4"):
        PATHS["basalt"] = INSTALLS["basalt_main"].result()
    else:
        PATHS[engine] = INSTALLS[engine].result()
    inst = round(time.time() - t0); t1 = time.time()
    fut = DOWNLOADS.get(model)
    if fut is None:
        fut = DL.submit(_download, model)
    fut.result()
    dl = round(time.time() - t1)
    HUB_LOG = str(WS.logs / f"hub_{engine}.log")
    args = [sys.executable, "-m", "notebook_code", "serve", "--drive-dir", DRIVE_DIR,
            "--local-dir", str(WS.local_models), "--log-dir", str(WS.engine_logs), "--port", str(PORT),
            "--llama-bin", PATHS["llama"], "--strata-bin", PATHS["strata"], "--maya-root", PATHS["maya"],
            "--tensorfold-bin", PATHS["tensorfold"], "--comfyui-root", COMFYUI_ROOT, "--sparsa-root", SPARSA_ROOT,
            "--hyperqwen-root", HYPERQWEN_ROOT, "--ninfer-bin", PATHS["ninfer"], "--basalt-root", PATHS["basalt"],
            "--strata-nvfp4-root", PATHS["strata_nvfp4"], "--engines", engine, "--models", model]
    hub_proc = subprocess.Popen(args, cwd=HUB_DIR, env=dict(os.environ, PYTHONPATH=HUB_DIR, COLAB_LLM_DRIVE=DRIVE_DIR),
                                stdout=open(HUB_LOG, "w"), stderr=subprocess.STDOUT)
    for i in range(180):
        if _health(): break
        if hub_proc.poll() is not None: raise RuntimeError("hub exited:\n" + open(HUB_LOG).read()[-2000:])
        time.sleep(1)
    globals().update(hub_proc=hub_proc, ENGINE=ENGINE, MODEL=MODEL, HUB_LOG=HUB_LOG)
    return inst, dl

def _install(engine):
    t0 = time.time()
    if engine == "llama":
        return LLAMA_BIN          # built by the notebook's own install cell
    m = f"/content/built_{engine}"
    while not os.path.exists(m) and time.time() - t0 < 5400:   # the terminal's bgbuild.py builds it
        time.sleep(10)
    if engine == "llama": r = install.ensure_llama(BUILDS, G["arch"])
    elif engine == "strata": r = install.ensure_strata(BUILDS)
    elif engine == "maya": r = install.ensure_maya(BUILDS, arch=G["arch"])
    elif engine == "ninfer": r = install.ensure_ninfer(BUILDS, G["arch"], ref="master")
    elif engine == "strata_nvfp4": r = install.ensure_strata_nvfp4(BUILDS, G["arch"])
    elif engine == "basalt": r = install.ensure_basalt(BUILDS, G["arch"])
    elif engine == "basalt_main": r = "/content/basalt-main"
    elif engine == "sglang": r = install.ensure_sglang(BUILDS)
    elif engine == "hyperqwen": r = install.ensure_hyperqwen(BUILDS)
    print(f"[bg] installed {engine} in {time.time() - t0:.0f} s -> {r}"); return r

def _entry(model):
    return catalog.by_id(catalog.load())[model]

def _download(model):
    e = _entry(model); t0 = time.time()
    store = ModelStore(DRIVE_DIR, str(WS.local_models))
    if not store.state(e)["on_drive"]:
        store.prefetch(e)
    print(f"[bg] downloaded {model} ({e['size_gb']} GB) in {time.time() - t0:.0f} s"); return True

def cold(model, cap_s):
    t0 = time.time(); body = {"model": model, "max_tokens": 200, "stream": False,
                             "messages": [{"role": "user", "content": "In two sentences, what is a model hub?"}]}
    while True:
        r = requests.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", headers=AUTH, timeout=3600, proxies=P, json=body)
        if r.status_code != 503: break
        if time.time() - t0 > cap_s: raise RuntimeError(f"still loading after {cap_s} s: {r.text[:300]}")
        if hub_proc.poll() is not None: raise RuntimeError("hub exited")
        time.sleep(15)
    if not r.ok: raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
    return round(time.time() - t0), r.json()["choices"][0]["message"]["content"][:300]

def smi():
    return subprocess.run("nvidia-smi --query-gpu=memory.used,power.draw,utilization.gpu --format=csv,noheader",
                          shell=True, capture_output=True, text=True).stdout.strip()

def measure(engine, model, cap_s=1800, first=False):
    rec = {"engine": engine, "model": model, "start_utc": time.strftime("%H:%M:%S", time.gmtime())}; t0 = time.time()
    try:
        if not first: rec["install_s"], rec["download_s"] = switch(engine, model)
        rec["cold_first_request_s"], rec["cold_answer"] = cold(model, cap_s)
        rec["since_switch_s"] = round(time.time() - t0)
        runs = [_bench(model, PORT, AUTH, seed=s) for s in (1, 2)]
        rec["bench"] = [{k: v for k, v in b.items() if k != "sample"} for b in runs]
        rec["sample"] = runs[0]["sample"]; rec["smi_after"] = smi()
        logs = sorted(glob.glob(str(WS.engine_logs) + "/*"), key=os.path.getmtime)
        if logs:
            rec["engine_log_tail"] = [l for l in open(logs[-1], errors="ignore").read().splitlines()
                                      if any(w in l.lower() for w in ("accept", "draft", "spec", "offload", "expert", "error"))][-6:]
    except Exception as ex:
        rec["error"] = repr(ex)[:600]
        try: rec["hub_log_tail"] = open(HUB_LOG, errors="ignore").read()[-1500:]
        except Exception: pass
    print(json.dumps(rec, indent=1)); open(OUT, "a").write(json.dumps(rec) + "\n")
    retry_next = rec.get("error") and model.startswith("qwen4") and not os.environ.get("GGML_CUDA_DISABLE_GRAPHS")
    wd = _entry(model).get("weights_dir") or model
    later = [m for _e, m, _c, _f in QUEUE[[q[1] for q in QUEUE].index(model) + 1:]]
    shared_later = any((_entry(m).get("weights_dir") or m) == wd for m in later)
    for d in (f"{DRIVE_DIR}/models/{wd}", f"/content/models/{wd}"):
        if not retry_next and not shared_later:
            subprocess.run(["rm", "-rf", d])
    subprocess.run("df -h /content | tail -1", shell=True)
    return rec

# The user's order: Qwen4 first, then Qwen3.8, then Flash-Next; then Inkling and Hy4.
QUEUE = [("llama", "qwen4-35b-a3b-q8", 1800, True),        # the notebook's own model
         ("ninfer", "ninfer-qwen4-35b-a3b", 1800, False),
         ("basalt", "basalt-qwen4-35b-a3b-nvfp4", 1800, False),
         ("sglang", "qwen3.8-27b-w4a16-sglang", 1800, False),          # these three share one download
         ("hyperqwen", "hyperqwen-qwen3.8-27b-dflash2", 1800, False),
         ("hyperqwen", "hyperqwen-qwen3.8-27b-mtp", 1800, False),
         ("basalt", "basalt-flash-next-nvfp4-dq6k", 1800, False),
         ("ninfer", "ninfer-qwen3.8-flash-next", 1800, False),
         ("strata_nvfp4", "strata-nvfp4-flash-next-gptq", 1800, False),
         ("strata", "flash-next-strata-iq3-s", 1800, False),
         ("strata", "inkling-2-mini-sq-20", 1800, False),
         ("llama", "inkling-2-mini-q8", 1800, False),
         ("strata", "hy4-flash-sq-128", 2400, False),
         ("strata", "deepseek-strata-ist-1.75", 2400, False),    # 231 GB: needs the disk nearly empty
         ("maya", "hy4-flash-maya-l", 5400, False)]
IN = cf.ThreadPoolExecutor(1); DL = cf.ThreadPoolExecutor(1)
INSTALLS = {"llama": IN.submit(lambda: LLAMA_BIN)}
INSTALLS["basalt_main"] = IN.submit(_install, "basalt_main")
for eng, _m, _c, _f in QUEUE:
    if eng not in INSTALLS: INSTALLS[eng] = IN.submit(_install, eng)
DOWNLOADS = {}
for i, (eng, mid, cap, first) in enumerate(QUEUE):
    nxt = QUEUE[i + 1][1] if i + 1 < len(QUEUE) else None
    if nxt and nxt not in DOWNLOADS and _entry(mid)["size_gb"] + _entry(nxt)["size_gb"] < 215 \
            and (_entry(nxt).get("weights_dir") or nxt) != (_entry(mid).get("weights_dir") or mid):
        DOWNLOADS[nxt] = DL.submit(_download, nxt)     # next model downloads while this one is measured
    rec = measure(eng, mid, cap, first)
    if rec.get("error") and mid.startswith("qwen4") and not os.environ.get("GGML_CUDA_DISABLE_GRAPHS"):
        # llama.cpp issue 33673: MTP drafting with n-max >= 2 can hit an illegal memory access; retry once
        os.environ["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        r2 = measure(eng, mid, cap, False); r2["note"] = "retry with GGML_CUDA_DISABLE_GRAPHS=1"
        del os.environ["GGML_CUDA_DISABLE_GRAPHS"]
try:
    hub_proc.terminate()
except Exception:
    pass
print("G4 QUEUE DONE")
