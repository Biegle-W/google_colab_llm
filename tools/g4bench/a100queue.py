# A100 80 GB queue (BENCH_RT=g4: G4 image/video queue): after the notebook's own hub is up (started from the A100 flux-schnell notebook, HF only).
# Measures the notebook's model, then switches the hub to each queued engine + model. Engines install in a
# background thread while earlier models run; the next model downloads while the current one is measured.
# Models that share a weights_dir are measured back to back off one download (the user's shared-weights rule).
import os, sys, time, glob, shutil, subprocess, requests, concurrent.futures as cf
sys.path.insert(0, "/content/g4bench")
import saver
from notebook_code import install, catalog
from notebook_code.store import ModelStore
from bench import _bench
from queue_support import active_queue, discard_weights, stop_hub

# Capture notebook settings before switching engines.
from types import SimpleNamespace
_settings = """
AUTH BASALT_ROOT BUILDS COMFYUI_ROOT DRIVE_DIR ENGINE G HUB_DIR HUB_LOG
HYPERQWEN_ROOT LLAMA_BIN MAYA_ROOT MODEL NINFER_BIN PORT SPARSA_ROOT STRATA_BIN
STRATA_NVFP4_ROOT TENSORFOLD_BIN WS hub_proc
""".split()
nb = SimpleNamespace(**{key: globals()[key] for key in _settings})
hub_proc, HUB_LOG = nb.hub_proc, nb.HUB_LOG
P = {"http": None, "https": None}


RT = os.environ.get("BENCH_RT", "a100")   # "g4": start from the G4 flux-schnell notebook instead
OUT = f"/content/{RT}_results.jsonl"
if RT == "g4":
    QUEUE = [("diffusers", "flux-schnell", "image", True),               # the notebook's own model
             ("comfyui", "flux3-klein-comfy", "image", False),
             ("comfyui", "minimax-h3-image-g4-comfy", "image", False),   # these two share one download
             ("comfyui", "minimax-h3-g4-comfy", "video", False),
             ("comfyui", "qwen-image-2.1-turbo-bf16-comfy", "image", False),   # these two share one download
             ("comfyui", "qwen-image-2.1-bf16-comfy", "image", False),
             ("comfyui", "wan22-5b-comfy", "video", False)]
else:
    QUEUE = [("diffusers", "flux-schnell", "image", True),               # the notebook's own model
             ("comfyui", "minimax-h3-image-comfy", "image", False),      # these two share one download
             ("comfyui", "minimax-h3-comfy", "video", False),
             ("comfyui", "qwen-image-2.1-turbo-bf16-comfy", "image", False),   # these two share one download
             ("comfyui", "qwen-image-2.1-bf16-comfy", "image", False),
             ("comfyui", "wan22-5b-comfy", "video", False),
             ("llama", "inkling-2-mini-q8", "chat", False),
             ("strata", "inkling-2-mini-sq-20", "chat", False),
             ("strata", "hy4-flash-sq-128", "chat", False),
             ("maya", "hy4-flash-maya-l", "chat", False),
             ("maya", "glm-maya-s", "chat", False)]
# DeepSeek (230-250 GB each) is left out: its download alone would hold a billed GPU idle for 10-30 min.
# Stage it on a CPU runtime first, then add it back.
_SKIP = set(filter(None, os.environ.get("BENCH_SKIP", "").split(",")))   # e.g. gated models without an HF token
if _SKIP:
    QUEUE = [(e, m, k, False) for e, m, k, _f in QUEUE if m not in _SKIP]   # the hub is (re)started by switch()
ALL = catalog.load(); BY = catalog.by_id(ALL)
PATHS = dict(llama=nb.LLAMA_BIN, strata=nb.STRATA_BIN, maya=nb.MAYA_ROOT, tensorfold=nb.TENSORFOLD_BIN, comfyui=nb.COMFYUI_ROOT,
             sparsa=nb.SPARSA_ROOT, hyperqwen=nb.HYPERQWEN_ROOT, ninfer=nb.NINFER_BIN, basalt=nb.BASALT_ROOT,
             strata_nvfp4=nb.STRATA_NVFP4_ROOT)

FATAL = ("exiting due to model loading error", "401 Unauthorized", "GatedRepoError", "403 Forbidden", "failed to load model", "CUDA error", "out of memory",
         "Segmentation fault", "core dumped", "illegal memory access")
def fatal_in_logs(*paths):
    """Return the first fatal engine-log line, so a model that can't load fails at once instead of
    holding a billed GPU for the whole loading cap (2026-12-06: a G4 waited 40 min on a dead load)."""
    import glob as _g
    for p in paths:
        for f in (_g.glob(p + "/*.log") if os.path.isdir(p) else [p]):
            try:
                tail = open(f, errors="ignore").read()[-20000:]
            except OSError:
                continue
            for line in tail.splitlines():
                if any(k in line for k in FATAL):
                    return f"{os.path.basename(f)}: {line.strip()[:300]}"
    return None

def _wd(m):
    return BY[m].get("weights_dir") or m

def _install(engine):
    t0 = time.time()
    if engine == "diffusers": r = install.ensure_diffusers(nb.BUILDS); r = "diffusers"
    elif engine == "comfyui":
        pins = [BY[m].get("comfyui_pin") for e, m, k, f in QUEUE if e == "comfyui"]
        r = install.ensure_comfyui(nb.BUILDS, pin=max((p for p in pins if p), key=install.version_key, default=None))
    elif engine == "maya": r = install.ensure_maya(nb.BUILDS, arch=nb.G["arch"])
    elif engine == "strata": r = install.ensure_strata(nb.BUILDS)
    elif engine == "llama": r = install.ensure_llama(nb.BUILDS, nb.G["arch"])
    else: raise ValueError(engine)
    print(f"[bg] installed {engine} in {time.time() - t0:.0f} s -> {r}", flush=True); return r

def _free_gb():
    return shutil.disk_usage("/content").free / 1e9

def _download(model):
    e = BY[model]; t0 = time.time()
    store = ModelStore(nb.DRIVE_DIR, str(nb.WS.local_models))
    if not store.state(e)["on_drive"]:
        if e["size_gb"] > _free_gb() - 5:
            raise RuntimeError(f"{model} needs {e['size_gb']} GB; only {_free_gb():.0f} GB free on this disk")
        store.prefetch(e)
    print(f"[bg] downloaded {model} ({e['size_gb']} GB) in {time.time() - t0:.0f} s", flush=True); return True

def _health(t=5):
    try:
        return requests.get(f"http://127.0.0.1:{nb.PORT}/health", headers=nb.AUTH, timeout=t, proxies=P).status_code == 200
    except requests.RequestException:
        return False

def switch(engine, model):
    global hub_proc, HUB_LOG
    stop_hub(hub_proc)
    t0 = time.time(); PATHS[engine] = INSTALLS[engine].result(); inst = round(time.time() - t0)
    t1 = time.time(); fut = DOWNLOADS.get(model) or DL.submit(_download, model); fut.result()
    dl = round(time.time() - t1)
    HUB_LOG = str(nb.WS.logs / f"hub_{engine}.log")
    for _f in glob.glob(str(nb.WS.engine_logs) + "/*.log"):
        os.rename(_f, _f + ".old")
    args = [sys.executable, "-m", "notebook_code", "serve", "--drive-dir", nb.DRIVE_DIR,
            "--local-dir", str(nb.WS.local_models), "--log-dir", str(nb.WS.engine_logs), "--port", str(nb.PORT),
            "--llama-bin", PATHS["llama"], "--strata-bin", PATHS["strata"], "--maya-root", PATHS["maya"],
            "--tensorfold-bin", PATHS["tensorfold"], "--comfyui-root", PATHS["comfyui"],
            "--sparsa-root", PATHS["sparsa"], "--hyperqwen-root", PATHS["hyperqwen"], "--ninfer-bin", PATHS["ninfer"],
            "--basalt-root", PATHS["basalt"], "--strata-nvfp4-root", PATHS["strata_nvfp4"],
            "--engines", engine, "--models", model]
    hub_proc = subprocess.Popen(args, cwd=nb.HUB_DIR, env=dict(os.environ, PYTHONPATH=nb.HUB_DIR, COLAB_LLM_DRIVE=nb.DRIVE_DIR),
                                stdout=open(HUB_LOG, "w"), stderr=subprocess.STDOUT)
    for _ in range(180):
        if _health(): break
        if hub_proc.poll() is not None: raise RuntimeError("hub exited:\n" + open(HUB_LOG).read()[-2000:])
        time.sleep(1)
    else:
        raise TimeoutError("Hub never became healthy")
    return inst, dl

def _post(path, body, cap_s, timeout=7200):
    t0 = time.time()
    while True:
        r = requests.post(f"http://127.0.0.1:{nb.PORT}{path}", headers=nb.AUTH, timeout=timeout, proxies=P, json=body)
        if r.status_code != 503 or r.json().get("error", {}).get("code") != "model_loading": break
        if time.time() - t0 > cap_s: raise RuntimeError(f"still loading after {cap_s} s: {r.text[:300]}")
        if hub_proc.poll() is not None: raise RuntimeError("hub exited")
        bad = fatal_in_logs(HUB_LOG, str(nb.WS.engine_logs))
        if bad: raise RuntimeError("engine failed to load: " + bad)
        time.sleep(10)
    if not r.ok: raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
    return round(time.time() - t0, 1), r.json()

def smi():
    return subprocess.run("nvidia-smi --query-gpu=memory.used,power.draw,utilization.gpu --format=csv,noheader",
                          shell=True, capture_output=True, text=True).stdout.strip()

def measure(engine, model, kind, first):
    rec = {"engine": engine, "model": model, "kind": kind, "start_utc": time.strftime("%H:%M:%S", time.gmtime())}
    cap = 5400 if kind == "chat" else 2400
    try:
        if not first: rec["install_s"], rec["download_s"] = switch(engine, model)
        if kind == "chat":
            rec["cold_first_request_s"], j = _post("/v1/chat/completions", {
                "model": model, "max_tokens": 200, "stream": False,
                "messages": [{"role": "user", "content": "In two sentences, what is a model hub?"}]}, cap)
            rec["cold_answer"] = j["choices"][0]["message"]["content"][:300]
            runs = [_bench(model, nb.PORT, nb.AUTH, seed=s) for s in (1, 2)]
            rec["bench"] = [{k: v for k, v in b.items() if k != "sample"} for b in runs]
            rec["sample"] = runs[0]["sample"]
        elif kind == "image":
            body = {"model": model, "prompt": "a lighthouse at dusk, oil painting", "size": "1024x1024", "n": 1}
            rec["cold_s"], j = _post("/v1/images/generations", body, cap)
            rec["sample_file"] = saver.save_sample(j, RT, model)
            body["prompt"] = "a red fox in snow, photo"; rec["warm1_s"], _ = _post("/v1/images/generations", body, 60)
            body["prompt"] = "a city street in the rain at night"; rec["warm2_s"], _ = _post("/v1/images/generations", body, 60)
        else:
            body = {"model": model, "prompt": "a red fox trotting through fresh snow at dawn", "size": "832x480", "seconds": 5}
            rec["cold_s"], j = _post("/v1/videos/generations", body, cap)
            rec["sample_file"] = saver.save_sample(j, RT, model)
            rec["warm1_s"], _ = _post("/v1/videos/generations", body, 60)
        rec["smi_after"] = smi()
    except Exception as ex:
        rec["error"] = repr(ex)[:600]
        try: rec["hub_log_tail"] = open(HUB_LOG, errors="ignore").read()[-1500:]
        except Exception: pass
    saver.save(rec, OUT)
    later = [m for _e, m, _k, _f in QUEUE[[q[1] for q in QUEUE].index(model) + 1:]]
    if not any(_wd(m) == _wd(model) for m in later):
        discard_weights(os.path.join(nb.DRIVE_DIR, "models"), _wd(model))
        discard_weights(nb.WS.local_models, _wd(model))
    subprocess.run("df -h /content | tail -1", shell=True)
    return rec

if QUEUE and QUEUE[0][-1] and (nb.ENGINE, nb.MODEL) != QUEUE[0][:2]:
    raise RuntimeError("Start the queue from its first model notebook")
with active_queue(), cf.ThreadPoolExecutor(1) as IN, cf.ThreadPoolExecutor(1) as DL:
    try:
        INSTALLS = {"diffusers": IN.submit(lambda: "diffusers")}
        for eng, _m, _k, _f in QUEUE:
            if eng not in INSTALLS: INSTALLS[eng] = IN.submit(_install, eng)
        DOWNLOADS = {}
        for i, (eng, mid, kind, first) in enumerate(QUEUE):
            nxt = QUEUE[i + 1][1] if i + 1 < len(QUEUE) else None
            if nxt and nxt not in DOWNLOADS and _wd(nxt) != _wd(mid) and BY[mid]["size_gb"] + BY[nxt]["size_gb"] < 200:
                DOWNLOADS[nxt] = DL.submit(_download, nxt)     # next model downloads while this one is measured
            measure(eng, mid, kind, first)
    finally:
        stop_hub(hub_proc)
print(RT.upper(), "QUEUE DONE", flush=True)
