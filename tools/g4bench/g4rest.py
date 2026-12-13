# G4: the models the 2026-12-05 queue did not reach. Run in the FOREGROUND of a notebook cell
# (`!python3 -u /content/g4bench/g4rest.py`) so the cell keeps executing for the whole run.
# Weights: Drive copy when there is one (copied to local disk first), else Hugging Face. Engines build in a
# background thread while the first weights stage. Every result is saved locally and to Drive the moment it lands.
import os, sys, json, time, glob, shutil, subprocess, threading, traceback, requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import socket, tempfile
from bench import _bench
if not os.path.isdir("/content/repo_main"):
    subprocess.run("git clone -q --depth 1 -b main https://github.com/Biegle-W/google_colab_llm.git /content/repo_main",
                   shell=True, check=True)
sys.path.insert(0, "/content/repo_main")
from notebook_code import catalog, keyfile, install  # noqa: E402
from queue_support import active_queue, discard_weights, stop_hub
import saver
# Let the engine fetch its own files where its layout differs from the repository.
ENGINE_FETCH = {"hy4-flash-maya-l"}
from notebook_code.store import ModelStore, weights_dir  # noqa: E402

P = {"http": None, "https": None}; PORT = 8000; OUT = "/content/g4_results.jsonl"
DRIVE = "/content/drive/MyDrive/colab_model_server"; NODRIVE = "/content/nodrive"; LOCAL = "/content/models"
KEY = "/content/colab_model_server/access/api_key"; B = "/content/colab_model_server/engines"
LOGS = "/content/colab_model_server/logs"
for d in (NODRIVE + "/models", LOCAL, B, LOGS + "/engines", os.path.dirname(KEY)):
    os.makedirs(d, exist_ok=True)
AUTH = {"Authorization": "Bearer " + keyfile.load_or_create(KEY)}
# Keep run-specific settings out of the checkout.
with socket.socket() as probe:
    probe.bind(("127.0.0.1", PORT))
BY = catalog.by_id(catalog.load())
for mid in ENGINE_FETCH:
    BY[mid]["engine_download"] = True
ROOTS = ["--basalt-root", install.BASALT_ROOT, "--ninfer-bin", install.NINFER_ROOT + "/apps/ninfer-serve",
         "--strata-nvfp4-root", install.STRATA_NVFP4_ROOT]
# Drive-backed models first (anonymous HF throttles after ~200 GB), biggest-risk last.
Q = [("basalt", "basalt-flash-next-nvfp4-dq6k"), ("maya", "hy4-flash-maya-l"), ("strata", "hy4-flash-sq-128"),
     ("ninfer", "ninfer-qwen3.8-flash-next"), ("strata_nvfp4", "strata-nvfp4-flash-next-gptq"),
     ("strata", "deepseek-strata-ist-2.00"), ("llama", "deepseek-v4.1-flash-1017-iq1s")]
if len(sys.argv) > 1:   # run the named models in the order given
    Q = [q for m in sys.argv[1:] for q in Q if q[1] == m]

FATAL = ("exiting due to model loading error", "failed to load model", "CUDA error", "out of memory",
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

BUILT = {}
def _builds():
    fns = {"basalt": lambda: install.ensure_basalt(B, "120"), "maya": lambda: install.ensure_maya(B, arch="120"),
           "strata": lambda: install.ensure_strata(B), "ninfer": lambda: install.ensure_ninfer(B, "120"),
           "strata_nvfp4": lambda: install.ensure_strata_nvfp4(B, "120"),
           "llama": lambda: install.ensure_llama(B, "120")}
    for eng in dict.fromkeys(e for e, _m in Q):
        t0 = time.time()
        try:
            BUILT[eng] = ("ok", fns[eng](), round(time.time() - t0))
        except Exception:
            BUILT[eng] = ("fail", traceback.format_exc()[-800:], round(time.time() - t0))
        print(f"[build] {eng}: {BUILT[eng][0]} in {BUILT[eng][2]} s", flush=True)


# G4_NODRIVE=id,id: serve these from /content/models without pointing the hub at Drive (weights already placed
# locally, e.g. symlinked to a Drive file): a Drive marker that reads empty made the hub re-download into Drive.
NODRIVE_IDS = set(filter(None, os.environ.get("G4_NODRIVE", "").split(",")))
def src(m):
    if m in ENGINE_FETCH or m in NODRIVE_IDS:
        return NODRIVE
    return DRIVE if os.path.isdir(f"{DRIVE}/models/{weights_dir(BY[m])}") else NODRIVE
def free():
    return shutil.disk_usage("/content").free / 1e9
STAGED = {}
def stage_bg(m):
    box = {}
    def run():
        t0 = time.time()
        try:
            ModelStore(src(m), LOCAL).ensure_local(BY[m], background_drive_copy=False); box["r"] = round(time.time() - t0)
        except Exception as ex:
            box["r"] = ex
        print(f"[stage] {m}: {box['r']}", flush=True)
    t = threading.Thread(target=run, daemon=True); t.start(); STAGED[m] = (t, box)

with active_queue(), tempfile.TemporaryDirectory(dir="/content") as scratch:
    config = os.path.join(scratch, "catalog.json")
    with open(config, "w") as f:
        json.dump(list(BY.values()), f)
    threading.Thread(target=_builds, daemon=True).start()
    for i, (eng, m) in enumerate(Q):
        e = BY[m]; wd = weights_dir(e)
        rec = {"runtime": "g4", "engine": eng, "model": m, "start_utc": time.strftime("%H:%M:%S", time.gmtime()),
               "source": "Drive" if src(m) == DRIVE else "HF", "size_gb": e.get("size_gb")}
        hub = None
        engine_dir = os.path.join(scratch, str(i))
        log = f"{LOGS}/hub_rest_{eng}_{m}.log"
        for _f in glob.glob(LOGS + "/engines/*.log"):
            os.rename(_f, _f + ".old")
        try:
            if m not in STAGED:
                have = sum(os.path.getsize(os.path.join(r, f)) for r, _d, fs in os.walk(f"{LOCAL}/{wd}") for f in fs) / 1e9
                need = e["size_gb"] + 10 - have   # weights already staged locally don't need room again
                if free() < need:
                    raise RuntimeError(f"skipped: needs {need:.0f} GB local disk, {free():.0f} GB free")
                stage_bg(m)
            t, box = STAGED[m]; t0 = time.time(); t.join()
            if isinstance(box["r"], Exception):
                raise box["r"]
            rec["stage_s"] = box["r"]; rec["stage_wait_s"] = round(time.time() - t0)
            nxt = Q[i + 1][1] if i + 1 < len(Q) else None
            if nxt and free() > BY[nxt]["size_gb"] + 25:
                stage_bg(nxt)
            while eng not in BUILT:
                time.sleep(10)
            if BUILT[eng][0] != "ok":
                raise RuntimeError(f"{eng} build failed: {BUILT[eng][1]}")
            rec["build_s"] = BUILT[eng][2]
            extra = {"strata": ["--strata-bin", str(BUILT[eng][1])], "maya": ["--maya-root", str(BUILT[eng][1])],
                     "llama": ["--llama-bin", str(BUILT[eng][1])]}.get(eng, [])
            if src(m) == NODRIVE and not os.path.lexists(f"{NODRIVE}/models/{wd}"):
                os.symlink(f"{LOCAL}/{wd}", f"{NODRIVE}/models/{wd}")
            hub = subprocess.Popen([sys.executable, "-m", "notebook_code", "serve", "--drive-dir", src(m), "--key-file", KEY,
                                    "--local-dir", LOCAL, "--log-dir", LOGS + "/engines", "--port", str(PORT), *ROOTS, *extra,
                                    "--catalog", config, "--maya-models", engine_dir,
                                    "--strata-data", engine_dir, "--engines", eng, "--models", m], cwd="/content/repo_main",
                                   env=dict(os.environ, PYTHONPATH="/content/repo_main", COLAB_LLM_DRIVE=src(m)),
                                   stdout=open(log, "w"), stderr=subprocess.STDOUT)
            body = {"model": m, "max_tokens": 200, "stream": False,
                    "messages": [{"role": "user", "content": "In two sentences, what is a model hub?"}]}
            t0 = time.time()
            while True:
                try:
                    r = requests.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", headers=AUTH, timeout=3600, proxies=P, json=body)
                    if r.status_code != 503 or r.json().get("error", {}).get("code") != "model_loading":
                        break
                except requests.RequestException:
                    pass
                if hub.poll() is not None:
                    raise RuntimeError("hub exited")
                bad = fatal_in_logs(log, LOGS + "/engines")
                if bad:
                    raise RuntimeError("engine failed to load: " + bad)
                if time.time() - t0 > 2400:
                    raise RuntimeError("still loading after 2400 s")
                time.sleep(10)
            if not r.ok:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            rec["cold_start_s"] = round(time.time() - t0)
            rec["cold_answer"] = r.json()["choices"][0]["message"]["content"][:300]
            rec["bench"] = [{k: v for k, v in _bench(m, PORT, AUTH, seed=s).items() if k != "sample"} for s in (1, 2)]
            rec["smi_after"] = subprocess.run("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader",
                                              shell=True, capture_output=True, text=True).stdout.strip()
        except Exception as ex:
            rec["error"] = repr(ex)[:600]
            try:
                rec["hub_log_tail"] = open(log, errors="ignore").read()[-1500:]
            except Exception:
                pass
        finally:
            try:
                saver.save(rec, OUT)
            finally:
                stop_hub(hub)
        if not any(weights_dir(BY[mm]) == wd for _e, mm in Q[i + 1:]):
            discard_weights(LOCAL, wd)
        shutil.rmtree(engine_dir, ignore_errors=True)
        print("free GB", round(free()), flush=True)
print("G4REST DONE", flush=True)
