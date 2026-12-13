# Run after the first llama.cpp model is serving in the G4 notebook.
import os, sys, time, subprocess, glob, concurrent.futures as cf
import requests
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
HYPERQWEN_ROOT LLAMA_BIN MODEL PORT SPARSA_ROOT WS hub_proc
""".split()
nb = SimpleNamespace(**{key: globals()[key] for key in _settings})
hub_proc, HUB_LOG = nb.hub_proc, nb.HUB_LOG
P = {"http": None, "https": None}
OUT = "/content/g4_results.jsonl"
PATHS = dict(llama="llama-server", strata="strata", maya="/content/project-maya", tensorfold="tensorfold-native",
             ninfer=install.NINFER_ROOT + "/apps/ninfer-serve", basalt=install.BASALT_ROOT,
             strata_nvfp4=install.STRATA_NVFP4_ROOT)
PATHS["basalt"] = nb.BASALT_ROOT
PATHS["llama"] = nb.LLAMA_BIN


def _health(t=5):
    try:
        return requests.get(f"http://127.0.0.1:{nb.PORT}/health", headers=nb.AUTH, timeout=t, proxies=P).status_code == 200
    except requests.RequestException:
        return False

def switch(engine, model):
    global hub_proc, ENGINE, MODEL, HUB_LOG
    stop_hub(hub_proc)
    ENGINE, MODEL = engine, model
    t0 = time.time()
    PATHS[engine] = INSTALLS[engine].result()
    inst = round(time.time() - t0); t1 = time.time()
    fut = DOWNLOADS.get(model)
    if fut is None:
        fut = DL.submit(_download, model)
    fut.result()
    dl = round(time.time() - t1)
    HUB_LOG = str(nb.WS.logs / f"hub_{engine}.log")
    args = [sys.executable, "-m", "notebook_code", "serve", "--drive-dir", nb.DRIVE_DIR,
            "--local-dir", str(nb.WS.local_models), "--log-dir", str(nb.WS.engine_logs), "--port", str(nb.PORT),
            "--llama-bin", PATHS["llama"], "--strata-bin", PATHS["strata"], "--maya-root", PATHS["maya"],
            "--tensorfold-bin", PATHS["tensorfold"], "--comfyui-root", nb.COMFYUI_ROOT, "--sparsa-root", nb.SPARSA_ROOT,
            "--hyperqwen-root", nb.HYPERQWEN_ROOT, "--ninfer-bin", PATHS["ninfer"], "--basalt-root", PATHS["basalt"],
            "--strata-nvfp4-root", PATHS["strata_nvfp4"], "--engines", engine, "--models", model]
    hub_proc = subprocess.Popen(args, cwd=nb.HUB_DIR, env=dict(os.environ, PYTHONPATH=nb.HUB_DIR, COLAB_LLM_DRIVE=nb.DRIVE_DIR),
                                stdout=open(HUB_LOG, "w"), stderr=subprocess.STDOUT)
    for _ in range(180):
        if _health(): break
        if hub_proc.poll() is not None: raise RuntimeError("hub exited:\n" + open(HUB_LOG).read()[-2000:])
        time.sleep(1)
    else:
        raise TimeoutError("Hub never became healthy")
    return inst, dl

def _install(engine):
    t0 = time.time()
    if engine == "llama":
        return nb.LLAMA_BIN          # built by the notebook's own install cell
    if engine == "strata": r = install.ensure_strata(nb.BUILDS)
    elif engine == "maya": r = install.ensure_maya(nb.BUILDS, arch=nb.G["arch"])
    elif engine == "ninfer": r = install.ensure_ninfer(nb.BUILDS, nb.G["arch"])
    elif engine == "strata_nvfp4": r = install.ensure_strata_nvfp4(nb.BUILDS, nb.G["arch"])
    elif engine == "basalt": r = install.ensure_basalt(nb.BUILDS, nb.G["arch"])
    elif engine == "sglang": r = install.ensure_sglang(nb.BUILDS)
    elif engine == "hyperqwen": r = install.ensure_hyperqwen(nb.BUILDS)
    else: raise ValueError(engine)
    print(f"[bg] installed {engine} in {time.time() - t0:.0f} s -> {r}"); return r

def _entry(model):
    return catalog.by_id(catalog.load())[model]

def _download(model):
    e = _entry(model); t0 = time.time()
    store = ModelStore(nb.DRIVE_DIR, str(nb.WS.local_models))
    if not store.state(e)["on_drive"]:
        store.prefetch(e)
    print(f"[bg] downloaded {model} ({e['size_gb']} GB) in {time.time() - t0:.0f} s"); return True

def cold(model, cap_s):
    t0 = time.time(); body = {"model": model, "max_tokens": 200, "stream": False,
                             "messages": [{"role": "user", "content": "In two sentences, what is a model hub?"}]}
    while True:
        r = requests.post(f"http://127.0.0.1:{nb.PORT}/v1/chat/completions", headers=nb.AUTH, timeout=3600, proxies=P, json=body)
        if r.status_code != 503 or r.json().get("error", {}).get("code") != "model_loading": break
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
        runs = [_bench(model, nb.PORT, nb.AUTH, seed=s) for s in (1, 2)]
        rec["bench"] = [{k: v for k, v in b.items() if k != "sample"} for b in runs]
        rec["sample"] = runs[0]["sample"]; rec["smi_after"] = smi()
        logs = sorted(glob.glob(str(nb.WS.engine_logs) + "/*"), key=os.path.getmtime)
        if logs:
            rec["engine_log_tail"] = [l for l in open(logs[-1], errors="ignore").read().splitlines()
                                      if any(w in l.lower() for w in ("accept", "draft", "spec", "offload", "expert", "error"))][-6:]
    except Exception as ex:
        rec["error"] = repr(ex)[:600]
        try: rec["hub_log_tail"] = open(HUB_LOG, errors="ignore").read()[-1500:]
        except Exception: pass
    saver.save(rec, OUT)
    retry_next = rec.get("error") and model.startswith("qwen4") and not os.environ.get("GGML_CUDA_DISABLE_GRAPHS")
    wd = _entry(model).get("weights_dir") or model
    later = [m for _e, m, _c, _f in QUEUE[[q[1] for q in QUEUE].index(model) + 1:]]
    shared_later = any((_entry(m).get("weights_dir") or m) == wd for m in later)
    if not retry_next and not shared_later:
        discard_weights(os.path.join(nb.DRIVE_DIR, "models"), wd)
        discard_weights(nb.WS.local_models, wd)
    subprocess.run("df -h /content | tail -1", shell=True)
    return rec

# The user's order: Qwen4 first, then Qwen3.8, then Flash-Next; then Inkling and Hy4.
QUEUE = [("llama", "qwen4-35b-a3b-q8", 1800, True),        # the notebook's own model
         ("ninfer", "ninfer-qwen4-35b-a3b", 1800, False),
         ("basalt", "basalt-qwen4-35b-a3b", 1800, False),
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
if QUEUE and QUEUE[0][-1] and (nb.ENGINE, nb.MODEL) != QUEUE[0][:2]:
    raise RuntimeError("Start the queue from its first model notebook")
with active_queue(), cf.ThreadPoolExecutor(1) as IN, cf.ThreadPoolExecutor(1) as DL:
    try:
        INSTALLS = {"llama": IN.submit(lambda: nb.LLAMA_BIN)}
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
                try:
                    measure(eng, mid, cap, False)
                finally:
                    del os.environ["GGML_CUDA_DISABLE_GRAPHS"]
    finally:
        stop_hub(hub_proc)
print("G4 QUEUE DONE")
