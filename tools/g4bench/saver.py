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
    from notebook_code.privacy import clean

    def safe(value):
        if isinstance(value, dict):
            return {k: safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [safe(v) for v in value]
        return clean(value) if isinstance(value, str) else value

    line = json.dumps(safe(rec)) + "\n"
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


def save_sample(resp_json, rt, model, local_dir="/content/bench_samples"):
    """Keep the first image/video of a run as the results-table sample (results/samples/<rt>_<model>.jpg|mp4).

    Written locally and to Drive bench_results/samples/ (when mounted). Returns the local path, or None.
    Never raises: a missing sample must not cost a measured result.
    """
    import base64, io
    try:
        item = (resp_json.get("data") or [{}])[0]
        if item.get("b64_mp4"):
            data, ext = base64.b64decode(item["b64_mp4"]), "mp4"
        elif item.get("b64_json"):
            data, ext = base64.b64decode(item["b64_json"]), "jpg"
            try:   # the table's samples are JPEGs, at most 1024 px
                from PIL import Image
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im.thumbnail((1024, 1024))
                buf = io.BytesIO(); im.save(buf, "JPEG", quality=85); data = buf.getvalue()
            except Exception:
                ext = "png"
        else:
            print(f"[saver] no image/video in the response for {model}", flush=True)
            return None
        name = f"{rt}_{model}.{ext}"
        where = []
        for d in (local_dir, f"{DRIVE_RESULTS}/samples" if os.path.isdir(os.path.dirname(DRIVE_RESULTS)) else None):
            if not d:
                continue
            try:
                os.makedirs(d, exist_ok=True)
                with open(f"{d}/{name}", "wb") as f:
                    f.write(data); f.flush(); os.fsync(f.fileno())
                where.append(f"{d}/{name}")
            except OSError as ex:
                print(f"[saver] sample copy to {d} failed: {ex!r}", flush=True)
        print(f"[saver] sample {name} ({len(data) // 1024} KB) saved to {', '.join(where)}", flush=True)
        return where[0] if where else None
    except Exception as ex:
        print(f"[saver] sample for {model} not saved: {ex!r}", flush=True)
        return None
