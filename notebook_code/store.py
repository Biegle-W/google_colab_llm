"""Model files: Hugging Face and Google Drive are each other's fallback; engines read from the runtime's local disk.

A GPU session copies a model to the runtime's local disk before the engine loads it (resolve()): reading weights
straight off the Drive mount is too slow for some engines' startup timeouts. The source is Drive when the model is
saved there (COLAB_LLM_WEIGHTS_FIRST=huggingface turns that round) and Hugging Face otherwise; when the first route
fails (a Hugging Face rate limit included, after one short retry) the other is tried at once. A model that streams
part of its weights from disk and is saved on Drive gets only its streamed files copied, the rest linked from Drive.
Drive copies are made on a CPU runtime (download_to_drive, notebooks/cpu/prepare_cpu.ipynb).
A marker file written last makes copies atomic: a half-copied model is never mistaken for a complete one.
"""
import fcntl
import fnmatch
import json
import os
import shutil
import threading
import time
from pathlib import Path

MARKER = ".complete.json"
XET_HP_MIN_RAM = 64 * 2**30   # Xet's high-performance preset sizes its buffers for a big host (Unsloth: up to 64 GB)


def tune_xet(env=os.environ, ram_bytes=None):
    """Turn on hf_xet's high-performance downloads (more parallel streams and bigger buffers) on runtimes with the
    RAM for it: the A100 80 GB and the G4 (167 GB), not the L4 or a CPU runtime. Read by hf_xet at import, so this
    runs before any download; a value the user set is kept. Returns the value in effect."""
    if "HF_XET_HIGH_PERFORMANCE" not in env:
        if ram_bytes is None:
            try:
                ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            except (ValueError, OSError, AttributeError):
                ram_bytes = 0
        if ram_bytes >= XET_HP_MIN_RAM:
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
    return env.get("HF_XET_HIGH_PERFORMANCE")


tune_xet()
# Engines that memory-map their weights and read them in small scattered pieces, which the Drive mount serves at
# a few MB/s: their models are read once, start to finish, before the engine starts (see warm_read).
WARM_READ_BACKENDS = ("strata", "maya", "sparsa", "basalt", "strata_nvfp4")
USED = ".last_used"
CHUNK = 16 * 1024 * 1024


class StoreError(RuntimeError):
    pass


def hf_download(repo, patterns, dest, token=None, exclude=None):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, allow_patterns=patterns, ignore_patterns=exclude or None,
                      local_dir=str(dest), token=token)


def hf_list_files(repo, token=None):
    """[(path, size_bytes)] for every file in a Hugging Face model repo."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True, token=token)
    return [(s.rfilename, s.size) for s in info.siblings]


RATE_LIMIT_WAITS = (60, 120, 240, 480, 600, 600)   # Hugging Face answers 429 to bursts of anonymous downloads
# On a GPU runtime a rate limit is not waited out: one short retry, then the other route (or a clear error).
GPU_RATE_LIMIT_WAITS = (30,)


def gpu_fetch(repo, path, dest, token=None):
    return hf_fetch_file(repo, path, dest, token, waits=GPU_RATE_LIMIT_WAITS)


def link_or_copy(src, dst, on_bytes=None):
    """Move a staged file into place on the same disk without a second copy (copier for local downloads)."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    try:
        if Path(dst).exists():
            Path(dst).unlink()
        os.link(src, dst)
        if on_bytes:
            on_bytes(Path(dst).stat().st_size)
    except OSError:
        copy_file_atomic(src, dst, on_bytes)


def is_rate_limited(error):
    text = str(error)
    return "429" in text or "Too Many Requests" in text


def hf_fetch_file(repo, path, dest, token=None, waits=RATE_LIMIT_WAITS, sleep=time.sleep, log=print):
    """Download one file into dest (keeping its repo path) and return the local path.

    A 429 (rate limit) is waited out and retried; the partial download is resumed. A Hugging Face token
    (HF_TOKEN, a Colab secret) raises the limit."""
    from huggingface_hub import hf_hub_download
    for wait in list(waits) + [None]:
        try:
            return hf_hub_download(repo_id=repo, filename=path, local_dir=str(dest), token=token)
        except Exception as e:
            if wait is None or not is_rate_limited(e):
                raise
            log(f"[store] Hugging Face rate limit (429) on {path}; retrying in {wait} s"
                + ("" if token else " (an HF_TOKEN secret raises the limit)"))
            sleep(wait)


def fetch_checked(fetch, repo, path, dest, size, token=None, log=print):
    """fetch() one file and check it has the size the repo lists; a short file (a download cut off by a killed
    runtime, which hf_hub_download can later return as finished) is deleted with its metadata and fetched again."""
    for _ in range(2):
        got = Path(fetch(repo, path, dest, token))
        have = got.stat().st_size if got.is_file() else 0
        if size is None or have == size:
            return got
        log(f"[store] {path}: {have} bytes, the repo lists {size}; downloading it again")
        got.unlink(missing_ok=True)
        for meta in Path(dest).glob(f".cache/huggingface/download/{path}*"):
            meta.unlink()
    raise StoreError(f"{path}: downloaded {got.stat().st_size if got.is_file() else 0} bytes twice, expected {size}")


def select_files(files, allow=None, exclude=None):
    """Filter [(path, size)] the way snapshot_download's allow_patterns / ignore_patterns do."""
    def norm(patterns):
        return [p + "*" if p.endswith("/") else p for p in patterns] if patterns else None
    allow, exclude = norm(allow), norm(exclude)
    return [(p, n) for p, n in files
            if (allow is None or any(fnmatch.fnmatchcase(p, a) for a in allow))
            and not (exclude and any(fnmatch.fnmatchcase(p, x) for x in exclude))]


def _download_kwargs(entry):
    """Optional catalog field `exclude`: patterns to skip (duplicate weight variants, legacy checkpoints)."""
    return {"exclude": list(entry["exclude"])} if entry.get("exclude") else {}


def _files(root):
    out = {}
    for p in sorted(Path(root).rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and not rel.parts[0].startswith(".") and not p.name.endswith(".part"):
            out[rel.as_posix()] = p.stat().st_size
    return out


def is_complete(root, marker=MARKER):
    root = Path(root)
    try:
        listed = json.loads((root / marker).read_text())["files"]
    except (OSError, ValueError, KeyError):
        return False
    try:  # a file removed while this runs (an eviction, a cleanup) means not complete, not an error
        return bool(listed) and all((root / rel).is_file() and (root / rel).stat().st_size == size
                                    for rel, size in listed.items())
    except OSError:
        return False


def write_marker(root, repo, marker=MARKER, only=None):
    files = _files(root)
    if only is not None:                                   # a shared folder: list just this model's files
        files = {rel: n for rel, n in files.items() if rel in only}
    if not files:
        raise StoreError(f"nothing was downloaded into {root}")
    (Path(root) / marker).write_text(json.dumps({"repo": repo, "files": files}))


def entry_complete(root, entry):
    """`root` holds a complete copy of this catalog entry: its marker is good and lists the files the engine
    opens. A copy made before the catalog changed its files (a repo re-uploaded as shards) is stale."""
    if not is_complete(root, marker_for(entry)):
        return False
    try:
        listed = json.loads((Path(root) / marker_for(entry)).read_text())["files"]
    except (OSError, ValueError, KeyError):
        return False
    return all(entry[k] in listed for k in ("model_file", "draft_file") if entry.get(k))


def any_complete(root):
    """A model folder holding at least one complete model (shared folders carry one marker per model)."""
    return any(is_complete(root, m.name) for m in Path(root).glob(".complete*.json"))


def copy_file_atomic(src, dst, on_bytes=None):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    with open(src, "rb") as a, open(part, "wb") as b:
        while chunk := a.read(CHUNK):
            b.write(chunk)
            if on_bytes:
                on_bytes(len(chunk))
    os.replace(part, dst)


def model_disk_gb(local_dir):
    """GB a model can use on the local disk: free space plus complete cached models, which the store evicts
    (they stay on Drive) when it needs room."""
    root = Path(local_dir)
    root.mkdir(parents=True, exist_ok=True)
    cached = sum(p.stat().st_size for d in root.iterdir() if d.is_dir() and any_complete(d)
                 for p in d.rglob("*") if p.is_file())
    return round((shutil.disk_usage(root).free + cached) / 1e9, 1)


def weights_dir(entry):
    """Folder name of a model's weights on Drive and local disk. Entries that run the same files on different
    engines (vLLM / SGLang / HyperQwen on one AutoRound checkpoint) name one shared folder with `weights_dir`."""
    return entry.get("weights_dir") or entry["id"]


def marker_for(entry):
    """Completeness marker of one model. In a folder shared by several models each has its own, listing only
    its files: one model's files being complete says nothing about another's."""
    return MARKER if weights_dir(entry) == entry["id"] else f".complete.{entry['id']}.json"


class ModelStore:
    def __init__(self, drive_dir, local_dir, token=None, downloader=hf_download, min_free_gb=8, log=print):
        self.drive_root = Path(drive_dir) / "models"
        self.local_root = Path(local_dir)
        from .privacy import clean
        self.token, self.downloader, self.min_free_gb = token, downloader, min_free_gb
        self.log = lambda msg: log(clean(msg))
        self.drive_root.mkdir(parents=True, exist_ok=True)
        self.local_root.mkdir(parents=True, exist_ok=True)
        self.progress = {}          # model id -> {"phase", "done_bytes", "total_bytes"}
        self._threads = []
        self._copying = set()       # local dirs being copied to Drive: never evict these

    # ---- locations -------------------------------------------------------------------------
    def drive_path(self, entry): return self.drive_root / weights_dir(entry)
    def local_path(self, entry): return self.local_root / weights_dir(entry)

    def model_path(self, entry, base=None):
        """What the engine is pointed at: a GGUF file for llama.cpp, a model directory otherwise."""
        base = Path(base) if base is not None else self.local_path(entry)
        if entry["backend"] in ("llama", "ninfer", "basalt"):
            return base / entry["model_file"]
        # Strata / Maya / vLLM / SGLang / Diffusers all take a directory of shards.
        return base

    def state(self, entry):
        return {"on_drive": entry_complete(self.drive_path(entry), entry), "local": entry_complete(self.local_path(entry), entry),
                **self.progress.get(entry["id"], {})}

    # ---- progress --------------------------------------------------------------------------
    def _set(self, entry, phase, done=0):
        self.progress[entry["id"]] = {"phase": phase, "done_bytes": int(done),
                                      "total_bytes": int(entry["size_gb"] * 1e9)}

    def _add(self, entry, nbytes):
        p = self.progress[entry["id"]]
        p["done_bytes"] += nbytes

    # ---- disk space ------------------------------------------------------------------------
    def local_models(self):
        return [d for d in self.local_root.iterdir() if d.is_dir() and any_complete(d)]

    def free_gb(self):
        return shutil.disk_usage(self.local_root).free / 1e9

    def evict_for(self, entry, protect=()):
        """Delete least-recently-used local copies (they stay on Drive) until the model fits."""
        need = entry["size_gb"] + self.min_free_gb
        protected = ({str(self.local_path(e)) for e in protect} | {str(self.local_path(entry))}
                     | {str(self.local_root / i) for i in self._copying})
        while self.free_gb() < need:
            victims = sorted((d for d in self.local_models() if str(d) not in protected),
                             key=lambda d: (d / USED).stat().st_mtime if (d / USED).exists() else 0)
            if not victims:
                raise StoreError(f"Not enough local disk for {entry['id']}: need {need:.0f} GB free, "
                                 f"have {self.free_gb():.0f} GB and nothing left to evict.")
            self.log(f"[store] freeing local disk: removing {victims[0].name} (kept on Drive if saved)")
            shutil.rmtree(victims[0])

    def touch(self, entry):
        p = self.local_path(entry) / USED
        if p.parent.exists():
            p.write_text(str(time.time()))

    # ---- main entry points -----------------------------------------------------------------
    def _lock(self, entry):
        self.local_root.mkdir(parents=True, exist_ok=True)      # /content is wiped when the runtime restarts
        f = open(self.local_root / f".{weights_dir(entry)}.lock", "w")
        fcntl.flock(f, fcntl.LOCK_EX)
        return f

    def ensure_local(self, entry, protect=(), background_drive_copy=True):
        """Make the model available on local disk and return the path to give the engine."""
        lock = self._lock(entry)
        try:
            local, drive = self.local_path(entry), self.drive_path(entry)
            # Strata/Maya DeepSeek packs often download through the engine itself (signed feeds /
            # setup.sh), not a plain HF snapshot. Skip HF when flagged; the engine uses data-dir.
            if entry.get("engine_download") and not entry_complete(drive, entry) and not entry_complete(local, entry):
                local.mkdir(parents=True, exist_ok=True)
                self._set(entry, "engine_managed")
                self.touch(entry)
                self.log(f"[store] {entry['id']}: files come from {entry['backend']} on first start "
                         f"(engine_download); Drive path {drive}")
                return self.model_path(entry)
            if entry_complete(local, entry):
                self.touch(entry)
                return self.model_path(entry)
            if entry.get("backend") == "maya" and entry_complete(drive, entry):
                # Maya's own --import-model --copy makes the one local copy; a hub copy first would
                # need the disk twice over (DeepSeek Maya-XS: 2 x 282 GB on a 340 GB A100 disk).
                self._set(entry, "ready", entry["size_gb"] * 1e9)
                self.log(f"[store] {entry['id']}: Maya imports straight from Drive ({drive})")
                return self.model_path(entry, drive)
            if (local / marker_for(entry)).exists():
                # Marked complete once, but files are missing or changed. A shared folder also holds other
                # models' files: drop only this model's marker (the download re-checks its files by size).
                if weights_dir(entry) == entry["id"]:
                    shutil.rmtree(local)
                else:
                    (local / marker_for(entry)).unlink()
            # Otherwise keep partial downloads: Hugging Face resumes them.
            self.evict_for(entry, protect)
            if entry_complete(drive, entry):
                self._copy_tree(entry, drive, local, "copying from Drive")
            else:
                self._download(entry, local)
                if background_drive_copy:
                    self._drive_copy_async(entry)
            self.touch(entry)
            return self.model_path(entry)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()

    def _copy_tree(self, entry, src, dst, phase):
        marker = json.loads((Path(src) / marker_for(entry)).read_text())
        self._set(entry, phase)
        self.log(f"[store] {entry['id']}: {phase} ({entry['size_gb']:.1f} GB)")
        for rel in marker["files"]:
            copy_file_atomic(Path(src) / rel, Path(dst) / rel, lambda n: self._add(entry, n))
        shutil.copyfile(Path(src) / marker_for(entry), Path(dst) / marker_for(entry))       # marker last
        self._set(entry, "ready", entry["size_gb"] * 1e9)

    def _download(self, entry, local):
        self._set(entry, "downloading")
        self.log(f"[store] {entry['id']}: downloading {entry['repo']} ({entry['size_gb']:.1f} GB)")
        stop = threading.Event()

        def watch():                                  # snapshot_download has no byte callback; watch the directory
            while not stop.wait(3):
                try:
                    self.progress[entry["id"]]["done_bytes"] = sum(
                        p.stat().st_size for p in local.rglob("*") if p.is_file())
                except OSError:
                    pass
        t = threading.Thread(target=watch, daemon=True)
        t.start()
        try:
            local.mkdir(parents=True, exist_ok=True)
            self.downloader(entry["repo"], entry["files"], local, self.token, **_download_kwargs(entry))
            # Optional companion packs (e.g. TensorFold DFlash2 drafter) land in a subdirectory.
            for extra in entry.get("extra_downloads") or []:
                dest = local / extra.get("subdir", "extra")
                dest.mkdir(parents=True, exist_ok=True)
                self.log(f"[store] {entry['id']}: also downloading {extra['repo']} → {dest.name}/")
                self.downloader(extra["repo"], extra.get("files") or ["*"], dest, self.token)
        finally:
            stop.set()
        write_marker(local, entry["repo"], marker_for(entry))
        if entry.get("model_file") and not (local / entry["model_file"]).is_file():
            raise StoreError(f"{entry['model_file']} was not found in {entry['repo']}")
        self._set(entry, "ready", entry["size_gb"] * 1e9)

    def save_to_drive(self, entry):
        """Copy a complete local model to Drive (no-op when Drive already has it)."""
        local, drive = self.local_path(entry), self.drive_path(entry)
        if entry_complete(drive, entry) or not entry_complete(local, entry):
            return
        if any(p.is_symlink() for p in local.rglob("*")):
            return                                         # local files point into Drive: nothing to save
        # Never remove the Drive folder: a marker that reads empty through a broken mount once sent a complete
        # 132 GB model there to the Trash (2026-12-06). _copy_tree overwrites what differs and keeps the rest.
        self._copy_tree(entry, local, drive, "saving to Drive")

    def _drive_copy_async(self, entry):
        self._copying.add(weights_dir(entry))

        def run():
            try:
                self.save_to_drive(entry)
                self.log(f"[store] {entry['id']}: saved to Drive")
            except Exception as e:                      # keep serving from local disk; Drive copy retried next time
                self.log(f"[store] {entry['id']}: saving to Drive failed: {e}")
            finally:
                self._copying.discard(weights_dir(entry))
        t = threading.Thread(target=run, name=f"drive-copy-{entry['id']}", daemon=True)
        t.start()
        self._threads.append(t)

    @property
    def copying(self):
        return bool(self._copying)

    def wait_for_drive_copies(self):
        for t in self._threads:
            t.join()

    def download_to_drive(self, entry, staging=None, lister=hf_list_files, fetch=None, copier=None, dest=None,
                          fast=False):
        """Download a model straight to Drive one file at a time; local disk only holds two files at once.

        For preparing models on a small CPU runtime. Files already on Drive with the right size are skipped,
        so an interrupted run (or Drive's daily upload limit) resumes where it stopped.
        `dest`: another folder to fill the same way (a GPU runtime's local disk). `fast`: on a GPU runtime, retry
        a Hugging Face rate limit once, briefly, instead of waiting it out (the caller has a fallback or stops)."""
        fetch = fetch or (gpu_fetch if fast else hf_fetch_file)
        to_drive = dest is None
        drive = self.drive_path(entry) if to_drive else Path(dest)
        if entry_complete(drive, entry):
            self.log(f"[store] {entry['id']}: already {'on Drive' if to_drive else 'downloaded'}")
            return drive
        if entry.get("engine_download"):
            raise StoreError(f"{entry['id']} is downloaded by {entry['backend']} itself on first start; "
                             "prepare it on the GPU runtime")
        if self.downloader is not hf_download and lister is hf_list_files:
            # A custom whole-repo downloader (tests, mirrors): fetch locally, save to Drive, drop the local copy.
            if not to_drive:
                self._download(entry, drive)
                return drive
            self._download(entry, self.local_path(entry))
            self.save_to_drive(entry)
            shutil.rmtree(self.local_path(entry), ignore_errors=True)
            return drive
        sources = [(entry["repo"], entry["files"], entry.get("exclude"), "")]
        sources += [(x["repo"], x.get("files") or ["*"], x.get("exclude"), x.get("subdir", "extra"))
                    for x in entry.get("extra_downloads") or []]
        jobs = []
        for repo, allow, exclude, sub in sources:
            files = select_files(lister(repo, self.token), allow, exclude)
            if not files:
                raise StoreError(f"no files in {repo} match {allow}")
            jobs += [(repo, path, size, f"{sub}/{path}" if sub else path) for path, size in files]
        total = sum(size or 0 for *_, size, _ in jobs)
        self.progress[entry["id"]] = {"phase": "downloading to Drive", "done_bytes": 0, "total_bytes": total}
        self.log(f"[store] {entry['id']}: {len(jobs)} files, {total / 1e9:.1f} GB, straight to {drive}")
        if (drive / marker_for(entry)).exists():
            (drive / marker_for(entry)).unlink()                     # incomplete: rebuild the file list at the end
        staging = Path(staging or self.local_root / ".staging" / weights_dir(entry))
        staging.mkdir(parents=True, exist_ok=True)
        # At most two files are local at once (one copying to Drive, the next downloading). Files not yet on
        # Drive need that room, less whatever an interrupted run already left in staging (it is reused).
        pending = sorted(((size or 0) for _, path, size, rel in jobs
                          if not ((drive / rel).is_file() and size is not None and (drive / rel).stat().st_size == size)),
                         reverse=True)
        staged = sum(p.stat().st_size for p in staging.rglob("*") if p.is_file())
        free_bytes = shutil.disk_usage(staging).free
        # Up to three copies of a file size are local at once: the next file downloading, the staged one being
        # copied, and the Drive client's cache of that copy (two with a single file). A larger file is
        # downloaded straight into the Drive folder instead (measured: 2 x 80.6 GB staged + the cache filled 225 GB).
        direct_over = max(0, free_bytes - 20e9) / (3 if len(pending) > 1 else 2)   # one file: no overlap
        local_pending = [n for n in pending if n <= direct_over]
        need = max(0, sum(local_pending[:2]) - staged) / 1e9 + 1
        if free_bytes / 1e9 < need:
            raise StoreError(f"{entry['id']}: local disk needs {need:.0f} GB free for the next files")
        copier = copier or (copy_file_atomic if to_drive else link_or_copy)
        pending = None                                    # (thread, local file): copy overlaps the next download

        def finish(job):
            if job:
                job[0].join()
                if job[2]:
                    raise job[2][0]
        try:
            for repo, path, size, rel in jobs:
                dst = drive / rel
                if dst.is_file() and size is not None and dst.stat().st_size == size:
                    self._add(entry, size)
                    continue
                if size and size > direct_over:
                    finish(pending)
                    pending = None
                    self._fetch_direct(entry, repo, path, size, drive, rel, fetch, copier)
                    continue
                local = fetch_checked(fetch, repo, path, staging, size, self.token, self.log)
                finish(pending)
                errors = []

                def copy(local=local, dst=dst, errors=errors):
                    try:
                        copier(local, dst, lambda n: self._add(entry, n))
                        os.remove(local)
                    except Exception as e:                # surfaced by finish()
                        errors.append(e)
                t = threading.Thread(target=copy, daemon=True)
                t.start()
                pending = (t, local, errors)
            finish(pending)
        finally:
            if pending:
                pending[0].join()
        shutil.rmtree(staging, ignore_errors=True)
        # Mark complete only when every file on Drive has the size the source lists: a copy cut off midway
        # (a killed process, a stuck Drive client) must never be recorded as a finished model.
        expected = {rel: size for _, _, size, rel in jobs}
        wrong = [f"{rel} ({(drive / rel).stat().st_size if (drive / rel).is_file() else 'missing'} != {n})"
                 for rel, n in expected.items()
                 if n is not None and not ((drive / rel).is_file() and (drive / rel).stat().st_size == n)]
        if wrong:
            raise StoreError(f"{entry['id']}: files on Drive do not match the source: {', '.join(wrong[:3])}")
        files = {rel: (n if n is not None else (drive / rel).stat().st_size) for rel, n in expected.items()}
        (drive / marker_for(entry)).write_text(json.dumps({"repo": entry["repo"], "files": files}))
        if entry.get("model_file") and not (drive / entry["model_file"]).is_file():
            raise StoreError(f"{entry['model_file']} was not found in {entry['repo']}")
        self.progress[entry["id"]]["phase"] = "on Drive" if to_drive else "ready"
        self.log(f"[store] {entry['id']}: " + ("saved to Drive" if to_drive else f"downloaded to {drive}"))
        return drive

    def _fetch_direct(self, entry, repo, path, size, drive, rel, fetch, copier):
        """Download one large file into the model's Drive folder, then wait for its upload (paced copiers)."""
        tx = getattr(copier, "tx", None)
        start = tx() if tx else 0
        self.log(f"[store] {entry['id']}: {rel} ({size / 1e9:.1f} GB) is larger than the local staging room; "
                 "downloading it straight into the Drive folder")
        base = drive / (rel[: -len(path)] if rel != path and rel.endswith(path) else "")
        got = fetch_checked(fetch, repo, path, base, size, self.token, self.log)
        if got.resolve() != (drive / rel).resolve():
            (drive / rel).parent.mkdir(parents=True, exist_ok=True)
            os.replace(got, drive / rel)
        shutil.rmtree(base / ".cache", ignore_errors=True)     # hf_hub_download's local_dir metadata
        self._add(entry, size)
        wait = getattr(copier, "wait_uploaded", None)
        if wait:
            wait(size, start, os.path.basename(rel))

    def resolve(self, entry, protect=()):
        """Where the engine reads the model this session: always the runtime's local disk.

        Hugging Face and Drive are each other's fallback. Drive goes first when it holds the complete model
        (COLAB_LLM_WEIGHTS_FIRST=huggingface: Hugging Face first), and the other route is tried at once when the
        first fails. A rate limit is retried once, briefly (GPU_RATE_LIMIT_WAITS), never waited out.
        SSD-streamed models saved on Drive: their streamed files (`stream_files`, default all) are copied to local
        disk, the rest linked from Drive, so the engine still sees one directory."""
        from . import catalog
        if entry.get("engine_download"):
            return self.ensure_local(entry, protect=protect)     # the engine fetches these itself
        drive = self.drive_path(entry)
        if os.environ.get("COLAB_LLM_NO_DRIVE") == "1":
            # No Drive (the notebook fell back to a local folder): download into it and read the files in place.
            if not entry_complete(drive, entry):
                try:
                    self.download_to_drive(entry, staging=self.local_root / ".staging" / weights_dir(entry), fast=True)
                except Exception as e:
                    raise StoreError(f"{entry['id']}: the Hugging Face download failed ({e}). The model may already "
                                     "be saved on Drive (notebooks/cpu/prepare_cpu.ipynb puts it there): tick "
                                     "USE_DRIVE in cell 1 and run all again; Drive asks for your consent once.") from e
            self._set(entry, "on local disk", entry["size_gb"] * 1e9)
            return self.model_path(entry, base=drive)
        local = self.local_path(entry)
        if entry_complete(local, entry):
            self.touch(entry)
            return self.model_path(entry)
        on_drive = entry_complete(drive, entry)
        if on_drive and catalog.streams_from_disk(entry) and entry.get("weights_first") != "huggingface":
            return self._stage_streamed(entry, drive, protect)

        def from_drive():
            if not entry_complete(drive, entry):
                raise StoreError("not saved on Drive")
            self.evict_for(entry, protect)
            self._copy_tree(entry, drive, local, "copying from Drive to local disk")

        def from_hf():
            self.evict_for(entry, protect)
            self.download_to_drive(entry, staging=self.local_root / ".staging" / weights_dir(entry), dest=local,
                                   fast=True)
        # A model too big to copy through the Drive client (its cache keeps everything read, so the disk would
        # need the model twice: DeepSeek on the G4) says weights_first: huggingface; Drive is then only the fallback.
        hf_first = (os.environ.get("COLAB_LLM_WEIGHTS_FIRST", "").lower() in ("huggingface", "hf")
                    or entry.get("weights_first") == "huggingface")
        routes = [from_hf, from_drive] if (hf_first or not on_drive) else [from_drive, from_hf]
        lock = self._lock(entry)
        try:
            try:
                routes[0]()
            except Exception as first:
                name = routes[0].__name__[5:]
                if routes[1] is from_drive and not entry_complete(drive, entry):
                    raise StoreError(f"{entry['id']}: the Hugging Face download failed ({first}) and Drive has no "
                                     "saved copy (notebooks/cpu/prepare_cpu.ipynb puts one there)") from first
                self.log(f"[store] {entry['id']}: {name} failed ({first}); trying {routes[1].__name__[5:]} instead")
                try:
                    routes[1]()
                except Exception as second:
                    raise StoreError(f"{entry['id']}: no weights: {first}; then {second}") from second
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
        if not entry_complete(drive, entry) and self.free_gb() >= entry["size_gb"] + self.min_free_gb + 10:
            # Fetched from Hugging Face: keep a Drive copy for later sessions, in the background, only when the
            # local disk has room for the Drive client's cache of it (the engine is never kept waiting).
            self._drive_copy_async(entry)
        self.touch(entry)
        return self.model_path(entry)

    def warm_read(self, entry, drive, chunk=64 * 1024 * 1024, workers=4):
        """Read the model's files once, start to finish, before the engine starts.

        Engines that memory-map their weights (Basalt, the Strata NVFP4 fork) then read them in small scattered
        pieces, which the Drive mount serves at a few MB/s (measured: 9 of 68 GiB in 15 min). A sequential pass
        runs at the mount's full speed and leaves the data in the Drive client's local cache and the page cache,
        where the engine's own reads then find it. Files are read in parallel slices."""
        import concurrent.futures
        try:                                               # this model's files only (a folder can be shared)
            files = [Path(drive) / rel for rel in json.loads((Path(drive) / marker_for(entry)).read_text())["files"]]
        except (OSError, ValueError, KeyError):
            files = [p for p in Path(drive).rglob("*") if p.is_file() and not p.name.startswith(".complete")]
        total = sum(p.stat().st_size for p in files)
        self.progress[entry["id"]] = {"phase": "reading from Drive (warming the cache)", "done_bytes": 0,
                                      "total_bytes": total}
        jobs = []
        for p in files:
            size = p.stat().st_size
            step = max(chunk, -(-size // workers))
            jobs += [(p, off, min(step, size - off)) for off in range(0, size, step)]
        t0 = time.time()

        def read(job):
            path, off, length = job
            with open(path, "rb", buffering=0) as f:
                f.seek(off)
                left = length
                while left > 0:
                    got = f.read(min(chunk, left))
                    if not got:
                        break
                    left -= len(got)
                    self._add(entry, len(got))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(read, jobs))
        dt = max(time.time() - t0, 1e-6)
        self.log(f"[store] {entry['id']}: read {total / 1e9:.1f} GB from Drive in {dt / 60:.1f} min "
                 f"({total / dt / 1e6:.0f} MB/s) before starting the engine")

    def _stage_streamed(self, entry, drive, protect):
        lock = self._lock(entry)
        try:
            local = self.local_path(entry)
            if entry_complete(local, entry):
                self.touch(entry)
                return self.model_path(entry)
            marker = json.loads((drive / marker_for(entry)).read_text())
            patterns = entry.get("stream_files") or ["*"]
            streamed = {rel: n for rel, n in marker["files"].items()
                        if any(fnmatch.fnmatchcase(rel, p) for p in patterns)}
            need = sum(streamed.values()) / 1e9
            self.evict_for(dict(entry, size_gb=need), protect)
            self._set(entry, "copying streamed files to local disk")
            self.progress[entry["id"]]["total_bytes"] = int(need * 1e9)
            self.log(f"[store] {entry['id']}: copying {len(streamed)} streamed files ({need:.1f} GB) to {local}")
            for rel, n in marker["files"].items():
                dst = local / rel
                if rel in streamed:
                    if not (dst.is_file() and not dst.is_symlink() and dst.stat().st_size == n):
                        copy_file_atomic(drive / rel, dst, lambda b: self._add(entry, b))
                    else:
                        self._add(entry, n)
                elif not dst.is_symlink():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if dst.exists():
                        dst.unlink()
                    dst.symlink_to(drive / rel)                 # read from Drive like any other model
            shutil.copyfile(drive / marker_for(entry), local / marker_for(entry))     # marker last
            self._set(entry, "ready", entry["size_gb"] * 1e9)
            self.touch(entry)
            return self.model_path(entry)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()

    def verify_against_source(self, entry, lister=hf_list_files):
        """Problems with a model marked complete on Drive, checked against the source's file list and sizes
        (empty = good). Catches files truncated before the marker was written."""
        drive = self.drive_path(entry)
        problems = []
        sources = [(entry["repo"], entry["files"], entry.get("exclude"), "")]
        sources += [(x["repo"], x.get("files") or ["*"], x.get("exclude"), x.get("subdir", "extra"))
                    for x in entry.get("extra_downloads") or []]
        for repo, allow, exclude, sub in sources:
            for path, size in select_files(lister(repo, self.token), allow, exclude):
                p = drive / (f"{sub}/{path}" if sub else path)
                if not p.is_file():
                    problems.append(f"{p.name} missing")
                elif size is not None and p.stat().st_size != size:
                    problems.append(f"{p.name} is {p.stat().st_size} bytes, source has {size}")
        return problems

    def prefetch(self, entry, protect=()):
        """Make sure the model is saved on Drive (downloading it if needed) without keeping the hub waiting on it."""
        if entry_complete(self.drive_path(entry), entry) or entry.get("engine_download"):
            return
        self.download_to_drive(entry, staging=self.local_root / ".staging" / weights_dir(entry))
