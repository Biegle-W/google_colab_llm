# Stage model weights without altering the shared DriveFS cache.
# Allow space for both the local copy and DriveFS's cached copy of each file.
#   python3 -u drivestage.py <model id> [...]      (writes the marker last, so the store treats it as complete)
import json, os, shutil, sys, time, tempfile
from pathlib import Path
sys.path.insert(0, "/content/repo_main")
from notebook_code import catalog  # noqa: E402
from notebook_code.store import weights_dir, marker_for  # noqa: E402

DRIVE = "/content/drive/MyDrive/colab_model_server/models"
LOCAL = "/content/models"
CHUNK = 16 << 20
LOG_EVERY = 4 << 30


def free_gb():
    return shutil.disk_usage("/content").free / 1e9


def stage(e):
    wd = weights_dir(e)
    src, dst = f"{DRIVE}/{wd}", f"{LOCAL}/{wd}"
    with open(f"{src}/{marker_for(e)}") as stream:
        marker = json.load(stream)
    files = marker["files"]
    for rel, size in files.items():
        if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts or not isinstance(size, int) or size < 0:
            raise ValueError("Invalid weight manifest")
        for base in (src, dst):
            if (Path(base) / rel).resolve() != Path(base) / rel:
                raise ValueError("Unexpected link in weight path")
    need = sum(n for rel, n in files.items()
               if not (os.path.isfile(f"{dst}/{rel}") and os.path.getsize(f"{dst}/{rel}") == n))
    print(f"[drivestage] {e['id']}: {len(files)} files, {need / 1e9:.1f} GB to copy, {free_gb():.0f} GB free", flush=True)
    if 2 * need / 1e9 + 8 > free_gb():
        raise RuntimeError(f"Allow {2 * need / 1e9 + 8:.0f} GB for weights, DriveFS cache and headroom")
    os.makedirs(dst, exist_ok=True)
    t0, done, since = time.time(), 0, 0
    for rel, n in files.items():
        out = f"{dst}/{rel}"
        if os.path.isfile(out) and os.path.getsize(out) == n:
            continue
        if 2 * n / 1e9 + 8 > free_gb():   # the copy plus DriveFS's cached copy of it
            raise RuntimeError(f"{rel}: {n / 1e9:.0f} GB needs twice that, only {free_gb():.0f} GB free")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dst) as scratch:
            tmp = Path(scratch) / "weight"
            with open(f"{src}/{rel}", "rb") as fi, tmp.open("wb") as fo:
                while True:
                    b = fi.read(CHUNK)
                    if not b:
                        break
                    fo.write(b)
                    done += len(b); since += len(b)
                    if since >= LOG_EVERY:
                        since = 0
                        print(f"[drivestage] {e['id']}: {done / 1e9:.0f}/{need / 1e9:.0f} GB, "
                              f"{done / max(time.time() - t0, 1) / 1e6:.0f} MB/s, {free_gb():.0f} GB free", flush=True)
                fo.flush(); os.fsync(fo.fileno())
            if os.path.getsize(tmp) != n:
                raise RuntimeError(f"{rel}: copied {os.path.getsize(tmp)} bytes, expected {n}")
            os.replace(tmp, out)
    with tempfile.TemporaryDirectory(dir=dst) as scratch:
        record = Path(scratch) / "marker"
        record.write_text(json.dumps(marker))
        os.replace(record, os.path.join(dst, marker_for(e)))
    print(f"[drivestage] {e['id']}: done in {time.time() - t0:.0f} s, {free_gb():.0f} GB free", flush=True)


if __name__ == "__main__":
    by = catalog.by_id(catalog.load())
    for m in sys.argv[1:]:
        stage(by[m])
