"""Run the installed DeepSeek Harness against a running local Colab gateway."""
import argparse
import getpass
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_code.dsh_web import write_patch

MAC_DSH = "/Applications/AI/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh"


def discover(port, key):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=150)
    try:
        conn.request("GET", "/v1/models", headers={"Authorization": "Bearer " + key})
        response = conn.getresponse()
        if response.status != 200:
            raise SystemExit(f"Gateway returned HTTP {response.status}. Check cell 6 and the hub key.")
        return json.load(response)["data"]
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--dsh", default=shutil.which("dsh") or MAC_DSH)
    parser.add_argument("--profile", default="tui", choices=("tui", "headless", "web"))
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments for dsh after --")
    args = parser.parse_args()
    if not shutil.which(args.dsh):
        parser.error("Specify the installed dsh executable with --dsh.")
    key = (os.getenv("COLAB_LLM_API_KEY") or getpass.getpass("Notebook hub API key: ")).strip()
    if not key:
        parser.error("Enter the full hub key from access/api_key.txt.")
    try:
        models = discover(args.port, key)
    except OSError as exc:
        parser.error(f"Cannot reach the local gateway on port {args.port} ({exc}).")
    with tempfile.TemporaryDirectory(prefix="colab-dsh-") as directory:
        patch = Path(directory) / "provider.yml"
        model = write_patch(patch, models, args.port)
        print(f"Using Colab model {model} on 127.0.0.1:{args.port}", file=sys.stderr)
        extra = args.args[1:] if args.args[:1] == ["--"] else args.args
        return subprocess.call([args.dsh, "--profile", args.profile, "--patch", str(patch), *extra],
                               env=dict(os.environ, COLAB_LLM_API_KEY=key))


if __name__ == "__main__":
    raise SystemExit(main())
