"""MiniMax H3 head-to-head: Tela vs ComfyUI on one GPU runtime, off one download.

Run from the benchmark notebook (notebooks/<runtime>/tela/tela-vs-comfyui-h3-bench.ipynb). For every model of
the runtime's plan it starts the hub on that one model, times the cold request (engine start + load + first
image / clip) and the warm requests after it, keeps the first output as the sample, and writes the record
the moment it is measured: to the runtime's disk and, when Drive is mounted, to
MyDrive/colab_model_server/bench_results/. A runtime that Colab takes back loses nothing already measured.

Weights come from Hugging Face onto the runtime's disk; a model already complete on Drive is copied from there
instead when Hugging Face fails (or first, with weights="drive"). Models that share files share one folder,
so each file is fetched once.
"""
import base64
import csv
import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# (engine, model id) in run order: image before video (short runs first, so an early stop still leaves a
# result), each ComfyUI model followed at once by Tela on the same files, then Tela's own 4-bit checkpoint.
PLANS = {
    "g4": [("comfyui", "minimax-h3-image-g4-comfy"), ("tela", "tela-minimax-h3-image-g4"),
           ("tela", "tela-minimax-h3-image-nvfp4-g4"),
           ("comfyui", "minimax-h3-g4-comfy"), ("tela", "tela-minimax-h3-g4"),
           ("tela", "tela-minimax-h3-nvfp4-g4")],
    "l4": [("comfyui", "minimax-h3-image-l4-comfy"), ("tela", "tela-minimax-h3-image-int4-l4"),
           ("comfyui", "minimax-h3-l4-comfy"), ("tela", "tela-minimax-h3-l4"),
           ("tela", "tela-minimax-h3-int4-l4")],
}
# Which ComfyUI run each Tela run is compared with.
BASELINE = {
    "tela-minimax-h3-image-g4": "minimax-h3-image-g4-comfy", "tela-minimax-h3-image-nvfp4-g4": "minimax-h3-image-g4-comfy",
    "tela-minimax-h3-g4": "minimax-h3-g4-comfy", "tela-minimax-h3-nvfp4-g4": "minimax-h3-g4-comfy",
    "tela-minimax-h3-image-int4-l4": "minimax-h3-image-l4-comfy",
    "tela-minimax-h3-l4": "minimax-h3-l4-comfy", "tela-minimax-h3-int4-l4": "minimax-h3-l4-comfy",
}
# The requests of the 2026-12-06 A100 ComfyUI runs (results/runs), so the numbers line up with them.
IMAGE_PROMPTS = ("a lighthouse at dusk, oil painting", "a red fox in snow, photo", "a city street in the rain at night")
VIDEO_PROMPT = "a red fox trotting through fresh snow at dawn"
IMAGE_SIZE, VIDEO_SIZE, VIDEO_SECONDS, SEED = "1024x1024", "832x480", 5, 42
LOAD_CAP_S = 1500            # a model still loading after 25 min is a failure, not a wait
FATAL = ("exiting due to model loading error", "401 Unauthorized", "GatedRepoError", "403 Forbidden",
         "failed to load model", "CUDA error", "out of memory", "Segmentation fault", "core dumped",
         "illegal memory access", "is unsupported on compute capability", "is not supported on compute capability",
         "did not become ready")
DRIVE_RESULTS = "/content/drive/MyDrive/colab_model_server/bench_results"
CSV_COLUMNS = ("runtime", "engine", "model", "kind", "prefill_tok_s", "ttft_s", "prompt_tokens", "decode_tok_s",
               "cold_start_s", "per_item_s", "sample", "date")
ENGINE_TITLES = {"comfyui": "ComfyUI", "tela": "Tela"}


def runtime_for(arch):
    """The plan a GPU runs: G4 (sm_120) or L4 (sm_89). Tela has no kernels for the A100 (sm_80)."""
    arch = str(arch)
    if arch == "120":
        return "g4"
    if arch == "89":
        return "l4"
    raise RuntimeError(f"Tela does not run on this GPU (compute capability {arch}): it supports sm_86 / sm_89 / "
                       "sm_120 only, so the A100 (sm_80) is out. Disconnect and delete this runtime, then use a G4 "
                       "(or an L4).")


def plan(runtime, only=None, skip=None):
    """[(engine, model id)] for a runtime, optionally narrowed (only) or with models left out (skip)."""
    rows = list(PLANS[runtime])
    if only:
        rows = [r for r in rows if r[1] in set(only)]
    if skip:
        rows = [r for r in rows if r[1] not in set(skip)]
    return rows


def _append(path, line):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def save_record(rec, local_path, drive_results=DRIVE_RESULTS, log=print):
    """Append one result to the local jsonl and to Drive (when mounted), flushed and fsynced."""
    rec.setdefault("saved_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    line = json.dumps(rec) + "\n"
    _append(local_path, line)
    where = [str(local_path)]
    if drive_results and os.path.isdir(os.path.dirname(drive_results)):
        drive_path = f"{drive_results}/{time.strftime('%Y-%m-%d', time.gmtime())}-{os.path.basename(local_path)}"
        try:
            _append(drive_path, line)
            where.append(drive_path)
        except OSError as e:
            log(f"[bench] Drive copy failed: {e!r}")
    log(f"[bench] saved {rec.get('model')} to {', '.join(where)}")
    log("[result] " + line.strip())          # also in the cell output, readable from the browser or the CLI
    return where


def save_sample(resp_json, runtime, model, local_dir="/content/bench_samples", drive_results=DRIVE_RESULTS, log=print):
    """Keep a run's first image / video as results/samples/<runtime>_<model>.jpg|mp4. Returns the local path or
    None; never raises (a missing sample must not cost a measured result)."""
    try:
        item = (resp_json.get("data") or [{}])[0]
        if item.get("b64_mp4"):
            data, ext = base64.b64decode(item["b64_mp4"]), "mp4"
        elif item.get("b64_json"):
            data, ext = base64.b64decode(item["b64_json"]), "png"
            try:                                  # the results table shows JPEGs of at most 1024 px
                from PIL import Image
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im.thumbnail((1024, 1024))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=85)
                data, ext = buf.getvalue(), "jpg"
            except Exception:
                pass
        else:
            log(f"[bench] no image/video in the response for {model}")
            return None
        name, where = f"{runtime}_{model}.{ext}", []
        dirs = [local_dir]
        if drive_results and os.path.isdir(os.path.dirname(drive_results)):
            dirs.append(f"{drive_results}/samples")
        for d in dirs:
            try:
                os.makedirs(d, exist_ok=True)
                with open(f"{d}/{name}", "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                where.append(f"{d}/{name}")
            except OSError as e:
                log(f"[bench] sample copy to {d} failed: {e!r}")
        log(f"[bench] sample {name} ({len(data) // 1024} KB) saved to {', '.join(where)}")
        return where[0] if where else None
    except Exception as e:
        log(f"[bench] sample for {model} not saved: {e!r}")
        return None


def fatal_in_logs(*paths):
    """The first fatal line in the hub / engine logs, so a model that cannot load fails at once instead of
    holding a billed GPU until the loading cap."""
    for p in paths:
        files = sorted(Path(p).glob("*.log")) if os.path.isdir(p) else [Path(p)]
        for f in files:
            try:
                tail = f.read_text(errors="ignore")[-20000:]
            except OSError:
                continue
            for line in tail.splitlines():
                if any(k in line for k in FATAL):
                    return f"{f.name}: {line.strip()[:300]}"
    return None


class VramPeak:
    """Peak GPU memory in MiB while a block runs (nvidia-smi once a second)."""

    def __init__(self, every=1.0, query=None):
        self.peak, self.every, self._stop = 0, every, threading.Event()
        self.query = query or self._smi

    @staticmethod
    def _smi():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, int(self.query()))
            except Exception:
                pass
            self._stop.wait(self.every)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=5)


def per_item(rec):
    """Seconds per image / clip after the first: the mean of the warm runs."""
    warm = [rec[k] for k in ("warm1_s", "warm2_s") if isinstance(rec.get(k), (int, float))]
    return round(sum(warm) / len(warm), 1) if warm else None


def csv_row(rec, date=None):
    """A results/results.csv row (in CSV_COLUMNS order) for one successful record, or None for a failed one."""
    if rec.get("error") or per_item(rec) is None:
        return None
    sample = rec.get("sample_file")
    row = {"runtime": rec["runtime"], "engine": ENGINE_TITLES.get(rec["engine"], rec["engine"]), "model": rec["model"],
           "kind": rec["kind"], "cold_start_s": rec.get("cold_s", ""), "per_item_s": per_item(rec),
           "sample": f"samples/{os.path.basename(sample)}" if sample else "",
           "date": date or time.strftime("%Y-%m-%d", time.gmtime())}
    return [row.get(c, "") for c in CSV_COLUMNS]


def csv_text(records, date=None):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for rec in records:
        row = csv_row(rec, date)
        if row:
            w.writerow(row)
    return buf.getvalue()


def summary(records):
    """Markdown table of the runs, each Tela run with its speed-up over the ComfyUI run it is paired with."""
    ok = {r["model"]: r for r in records if not r.get("error")}
    lines = ["| Engine | Model | Kind | Cold start | Per item (warm) | Peak VRAM | vs ComfyUI |", "|---|---|---|---|---|---|---|"]
    for r in records:
        title = ENGINE_TITLES.get(r["engine"], r["engine"])
        if r.get("error"):
            lines.append(f"| {title} | `{r['model']}` | {r['kind']} | failed: {str(r['error'])[:80]} | | | |")
            continue
        base, mine, ratio = ok.get(BASELINE.get(r["model"])), per_item(r), ""
        if base and mine and per_item(base):
            ratio = f"{per_item(base) / mine:.2f}x"
        vram = f"{r['peak_vram_mib'] / 1024:.1f} GiB" if r.get("peak_vram_mib") else ""
        lines.append(f"| {title} | `{r['model']}` | {r['kind']} | {r.get('cold_s', '')} s | "
                     f"{mine if mine is not None else ''} s | {vram} | {ratio} |")
    return "\n".join(lines)


def fetch_weights(entry, hf_store, drive_store=None, prefer="huggingface", log=print):
    """Put a model's files on the runtime's disk (hf_store's folder), once. Returns (source, seconds).

    Hugging Face and Drive are each other's fallback: `prefer` picks which goes first; Drive only counts when
    it is mounted (drive_store) and already holds the complete model."""
    from .store import entry_complete
    t0 = time.time()
    dest = hf_store.drive_path(entry)
    if entry_complete(dest, entry):
        return "already on disk", 0

    def from_hf():
        hf_store.download_to_drive(entry, staging=hf_store.local_root / ".staging" / dest.name, fast=True)
        return "HF"

    def from_drive():
        if drive_store is None or not entry_complete(drive_store.drive_path(entry), entry):
            raise RuntimeError("not complete on Drive (or Drive is not mounted)")
        drive_store._copy_tree(entry, drive_store.drive_path(entry), dest, "copying from Drive")
        return "Drive"
    routes = [from_drive, from_hf] if prefer == "drive" else [from_hf, from_drive]
    try:
        source = routes[0]()
    except Exception as first:
        log(f"[bench] {entry['id']}: {routes[0].__name__[5:]} failed ({first}); trying {routes[1].__name__[5:]}")
        try:
            source = routes[1]()
        except Exception as second:
            raise RuntimeError(f"no weights for {entry['id']}: {first}; then {second}") from second
    return source, round(time.time() - t0)


class Bench:
    """Runs a plan against the hub. `paths`: drive_dir (where weights live on this runtime), local_models,
    log_dir, hub_dir (the folder holding notebook_code), comfyui_root, tela_bin."""

    def __init__(self, runtime, paths, port=8000, out=None, drive_results=DRIVE_RESULTS, log=print,
                 http=None, popen=subprocess.Popen, sleep=time.sleep):
        self.runtime, self.paths, self.port, self.log = runtime, dict(paths), port, log
        self.out = out or f"/content/{runtime}_tela_h3_results.jsonl"
        self.drive_results, self.popen, self.sleep = drive_results, popen, sleep
        self.hub, self.hub_log, self.records = None, None, []
        if http is None:
            import requests
            http = requests
        self.http = http
        from . import keyfile
        self.auth = {"Authorization": "Bearer " + keyfile.load_or_create(os.path.join(self.paths["drive_dir"], "access", "api_key"))}

    # ---- hub ---------------------------------------------------------------------------------
    def stop_hub(self):
        if self.hub is not None:
            try:
                self.hub.terminate()
                self.hub.wait(90)
            except Exception as e:
                self.log(f"[bench] stopping the previous hub: {e!r}")
        subprocess.run("pkill -TERM -f '[n]otebook_code serve'", shell=True)
        self.hub = None

    def _healthy(self):
        try:
            return self.http.get(f"http://127.0.0.1:{self.port}/health", headers=self.auth, timeout=5,
                                 proxies={"http": None, "https": None}).status_code == 200
        except Exception:
            return False

    def start_hub(self, engine, model):
        self.stop_hub()
        self.sleep(5)
        p = self.paths
        os.makedirs(p["log_dir"], exist_ok=True)
        for f in Path(p["log_dir"]).glob("*.log"):               # an earlier model's errors are not this one's
            f.rename(f.with_name(f.name + ".old"))
        self.hub_log = os.path.join(p["log_dir"], f"hub_{model}.hublog")
        args = [sys.executable, "-m", "notebook_code", "serve", "--drive-dir", p["drive_dir"],
                "--local-dir", p["local_models"], "--log-dir", p["log_dir"], "--port", str(self.port),
                "--comfyui-root", p["comfyui_root"], "--tela-bin", p["tela_bin"],
                "--engines", engine, "--models", model]
        env = dict(os.environ, PYTHONPATH=p["hub_dir"], COLAB_LLM_DRIVE=p["drive_dir"], COLAB_LLM_NO_DRIVE="1")
        self.hub = self.popen(args, cwd=p["hub_dir"], env=env, stdout=open(self.hub_log, "w"),
                              stderr=subprocess.STDOUT)
        for _ in range(180):
            if self._healthy():
                return
            if self.hub.poll() is not None:
                raise RuntimeError("hub exited:\n" + open(self.hub_log, errors="ignore").read()[-2000:])
            self.sleep(1)
        raise RuntimeError("hub did not answer /health in 3 min")

    def post(self, path, body, cap_s=LOAD_CAP_S, timeout=7200):
        """POST, waiting while the hub answers 503 (model loading). Returns (seconds, json)."""
        t0 = time.time()
        while True:
            r = self.http.post(f"http://127.0.0.1:{self.port}{path}", headers=self.auth, timeout=timeout, json=body,
                               proxies={"http": None, "https": None})
            if r.status_code != 503:
                break
            if time.time() - t0 > cap_s:
                raise RuntimeError(f"still loading after {cap_s} s: {r.text[:300]}")
            if self.hub.poll() is not None:
                raise RuntimeError("hub exited")
            bad = fatal_in_logs(self.hub_log, self.paths["log_dir"])
            if bad:
                raise RuntimeError("engine failed to load: " + bad)
            self.sleep(10)
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
        return round(time.time() - t0, 1), r.json()

    # ---- one model ---------------------------------------------------------------------------
    def measure(self, engine, entry, extra=None):
        model, kind = entry["id"], entry.get("kind", "image")
        rec = {"runtime": self.runtime, "engine": engine, "model": model, "kind": kind,
               "start_utc": time.strftime("%H:%M:%S", time.gmtime()), **(extra or {})}
        try:
            self.start_hub(engine, model)
            with VramPeak() as vram:
                if kind == "video":
                    body = {"model": model, "prompt": VIDEO_PROMPT, "size": VIDEO_SIZE, "seconds": VIDEO_SECONDS,
                            "seed": SEED}
                    rec["cold_s"], j = self.post("/v1/videos/generations", body)
                    rec["sample_file"] = save_sample(j, self.runtime, model, drive_results=self.drive_results, log=self.log)
                    rec["warm1_s"], _ = self.post("/v1/videos/generations", body, cap_s=60)
                else:
                    body = {"model": model, "prompt": IMAGE_PROMPTS[0], "size": IMAGE_SIZE, "n": 1, "seed": SEED}
                    rec["cold_s"], j = self.post("/v1/images/generations", body)
                    rec["sample_file"] = save_sample(j, self.runtime, model, drive_results=self.drive_results, log=self.log)
                    for i, prompt in enumerate(IMAGE_PROMPTS[1:], 1):
                        rec[f"warm{i}_s"], _ = self.post("/v1/images/generations", dict(body, prompt=prompt), cap_s=60)
                rec["size"] = j.get("size")
                rec["steps"] = j.get("steps")
            rec["peak_vram_mib"] = vram.peak
        except Exception as e:
            rec["error"] = repr(e)[:600]
            try:
                rec["hub_log_tail"] = open(self.hub_log, errors="ignore").read()[-1500:]
            except Exception:
                pass
        save_record(rec, self.out, self.drive_results, self.log)
        self.records.append(rec)
        return rec

    def run(self, rows, entries, fetch, versions=None):
        """Measure every (engine, model) of `rows`. `fetch(entry)` puts its weights on disk and returns
        (source, seconds); a model whose weights cannot be had is recorded as failed and the run goes on."""
        for engine, model in rows:
            extra = {"engine_version": (versions or {}).get(engine)}
            try:
                extra["source"], extra["download_s"] = fetch(entries[model])
            except Exception as e:
                rec = {"runtime": self.runtime, "engine": engine, "model": model,
                       "kind": entries[model].get("kind", "image"), "error": "download: " + repr(e)[:500], **extra}
                save_record(rec, self.out, self.drive_results, self.log)
                self.records.append(rec)
                continue
            self.measure(engine, entries[model], extra)
        self.stop_hub()
        return self.records
