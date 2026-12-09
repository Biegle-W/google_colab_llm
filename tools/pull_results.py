#!/usr/bin/env python3
"""Copy GPU test results off a Colab runtime as they land, without mounting Drive (no consent click).

Runs on the user's Mac (or any machine with the Colab CLI signed in) while a test runs on the GPU:

    python3 tools/pull_results.py --session g4            # every 60 s until the runtime is gone

Every cycle runs a small script on the runtime with `colab exec`, which prints the benchmark result files
(`/content/*results*.jsonl`) and the sample images / clips (`/content/bench_samples/`), and writes any file that
grew into `results/runs/raw/` and `results/samples/incoming/` here. Result files are append-only, so a local copy
is only ever replaced by a longer one. After three failed cycles in a row (the runtime was stopped or reclaimed)
it stops. Commit what it pulled the usual way (README, "Recording results").
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time

BEGIN, END = "<<<PULL_RESULTS_BEGIN>>>", "<<<PULL_RESULTS_END>>>"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REMOTE = r'''
import base64, glob, json, os
out = {}
for pattern, limit in %(patterns)r:
    for p in sorted(glob.glob(pattern)):
        if os.path.isfile(p) and os.path.getsize(p) <= limit:
            out[p] = base64.b64encode(open(p, "rb").read()).decode()
print(%(begin)r + json.dumps(out) + %(end)r)
'''

PATTERNS = [("/content/*results*.jsonl", 50 * 2**20),
            ("/content/bench_samples/*", 60 * 2**20)]


def remote_script(patterns=PATTERNS):
    return REMOTE % {"patterns": patterns, "begin": BEGIN, "end": END}


def parse(output):
    """{remote path: bytes} from one `colab exec` run's output; None if the markers are missing."""
    if BEGIN not in output or END not in output:
        return None
    body = output[output.rindex(BEGIN) + len(BEGIN):output.rindex(END)]
    return {p: base64.b64decode(b) for p, b in json.loads(body).items()}


def local_path(remote, results_dir, samples_dir):
    name = os.path.basename(remote)
    return os.path.join(samples_dir if "/bench_samples/" in remote else results_dir, name)


def store(files, results_dir, samples_dir, log=print):
    """Write each file that is new or longer than the local copy. Returns the paths written."""
    written = []
    for remote, data in files.items():
        dst = local_path(remote, results_dir, samples_dir)
        if os.path.exists(dst) and os.path.getsize(dst) >= len(data):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
        written.append(dst)
        log(f"[pull] {remote} -> {dst} ({len(data)} bytes)")
    return written


def pull_once(session, colab="colab", timeout=120, run=subprocess.run):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(remote_script())
        script = f.name
    try:
        r = run([colab, "exec", "-s", session, "-f", script, "--timeout", str(timeout)],
                capture_output=True, text=True, timeout=timeout + 60)
        return parse((r.stdout or "") + (r.stderr or ""))
    finally:
        os.unlink(script)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", required=True, help="the runtime's name in `colab sessions`")
    ap.add_argument("--every", type=int, default=60, help="seconds between pulls")
    ap.add_argument("--colab", default=os.path.expanduser("~/.local/bin/colab"))
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results", "runs", "raw"))
    ap.add_argument("--samples-dir", default=os.path.join(ROOT, "results", "samples", "incoming"))
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    failures = 0
    while True:
        try:
            files = pull_once(a.session, a.colab)
        except Exception as e:                     # CLI missing, timeout, runtime gone
            print(f"[pull] {e!r}", file=sys.stderr)
            files = None
        if files is None:
            failures += 1
            print(f"[pull] no answer from {a.session} ({failures} in a row)", file=sys.stderr)
            if failures >= 3:
                print("[pull] stopping: the runtime looks gone", file=sys.stderr)
                return 1
        else:
            failures = 0
            store(files, a.results_dir, a.samples_dir)
        if a.once:
            return 0 if files is not None else 1
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
