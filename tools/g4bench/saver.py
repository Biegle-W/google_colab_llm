"""Save each benchmark result the moment it is measured, in more than one place.

Every record goes to the runtime's local jsonl AND to Google Drive (when mounted), each write
flushed and fsynced, so a runtime that Colab releases never takes finished results with it.
The Drive copy is then committed to results/runs/ in the repo.
"""
import json, os, time

DRIVE_RESULTS = os.environ.get("G4BENCH_DRIVE_RESULTS",
                                "/content/drive/MyDrive/colab_model_server/bench_results")


def _append(path, line):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def save(rec, local_path):
    rec.setdefault("saved_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    line = json.dumps(rec) + "\n"
    _append(local_path, line)
    where = [local_path]
    if os.path.isdir(os.path.dirname(DRIVE_RESULTS)):
        drive_path = f"{DRIVE_RESULTS}/{time.strftime('%Y-%m-%d', time.gmtime())}-{os.path.basename(local_path)}"
        try:
            _append(drive_path, line)
            where.append(drive_path)
        except OSError as ex:
            print(f"[saver] Drive copy failed: {ex!r}", flush=True)
    print(f"[saver] saved {rec.get('model')} to {', '.join(where)}", flush=True)
    print("[result] " + line.strip(), flush=True)   # also in the cell output, readable from the browser
