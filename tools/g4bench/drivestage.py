# Copy models' weights from the mounted Drive to local disk without filling the disk with DriveFS's own cache.
# DriveFS keeps every byte it serves in /root/.config/Google/DriveFS/*/content_cache on the same disk, so a plain
# copy of an N GB model needs about 2N GB (Basalt Flash-Next 132 GB hit ENOSPC on a 236 GB G4 on 2026-12-06).
# This copies file by file and empties that cache between files (never during one: emptying it under an open
# read truncated the read at 30 of 89 GB), so the disk needs room for the model plus its largest file.
#   python3 -u drivestage.py <model id> [...]      (writes the marker last, so the store treats it as complete)
import glob, json, os, shutil, sys, time
sys.path.insert(0, "/content/repo_main")
from notebook_code import catalog  # noqa: E402
from notebook_code.store import weights_dir, marker_for  # noqa: E402

DRIVE = "/content/drive/MyDrive/colab_model_server/models"
LOCAL = "/content/models"
CACHES = glob.glob("/root/.config/Google/DriveFS/*/content_cache")
CHUNK = 1 << 30
CLEAR_EVERY = 4 << 30


def clear_cache():
    for c in CACHES:
        for root, _d, files in os.walk(c):
            for f in files:
                try:
                    os.unlink(os.path.join(root, f))
                except OSError:
                    pass


def free_gb():
    return shutil.disk_usage("/content").free / 1e9


def stage(e):
    wd = weights_dir(e)
    src, dst = f"{DRIVE}/{wd}", f"{LOCAL}/{wd}"
    marker = json.load(open(f"{src}/{marker_for(e)}"))
    files = marker["files"]
    need = sum(n for rel, n in files.items()
               if not (os.path.isfile(f"{dst}/{rel}") and os.path.getsize(f"{dst}/{rel}") == n))
    print(f"[drivestage] {e['id']}: {len(files)} files, {need / 1e9:.1f} GB to copy, {free_gb():.0f} GB free", flush=True)
    biggest = max(files.values()) / 1e9
    clear_cache()
    if need / 1e9 + biggest + 8 > free_gb():
        raise RuntimeError(f"needs {need / 1e9 + biggest:.0f} GB (model + largest file for DriveFS's cache), "
                           f"{free_gb():.0f} GB free")
    t0, done, since = time.time(), 0, 0
    for rel, n in files.items():
        out = f"{dst}/{rel}"
        if os.path.isfile(out) and os.path.getsize(out) == n:
            continue
        if 2 * n / 1e9 + 8 > free_gb():   # the copy plus DriveFS's cached copy of it
            raise RuntimeError(f"{rel}: {n / 1e9:.0f} GB needs twice that, only {free_gb():.0f} GB free")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + ".part"
        with open(f"{src}/{rel}", "rb") as fi, open(tmp, "wb") as fo:
            while True:
                b = fi.read(CHUNK)
                if not b:
                    break
                fo.write(b)
                done += len(b); since += len(b)
                if since >= CLEAR_EVERY:
                    since = 0
                    print(f"[drivestage] {e['id']}: {done / 1e9:.0f}/{need / 1e9:.0f} GB, "
                          f"{done / max(time.time() - t0, 1) / 1e6:.0f} MB/s, {free_gb():.0f} GB free", flush=True)
            fo.flush(); os.fsync(fo.fileno())
        if os.path.getsize(tmp) != n:
            raise RuntimeError(f"{rel}: copied {os.path.getsize(tmp)} bytes, expected {n}")
        os.replace(tmp, out)
        clear_cache()   # the file is closed: its cached copy can go
    clear_cache()
    shutil.copyfile(f"{src}/{marker_for(e)}", f"{dst}/{marker_for(e)}")   # marker last
    print(f"[drivestage] {e['id']}: done in {time.time() - t0:.0f} s, {free_gb():.0f} GB free", flush=True)


if __name__ == "__main__":
    by = catalog.by_id(catalog.load())
    for m in sys.argv[1:]:
        stage(by[m])
