# /// script
# requires-python = ">=3.12"
# dependencies = ["google-colab-cli==0.8.0", "requests>=2.32", "websocket-client>=1.8"]
# ///
"""Run the installed DeepSeek Harness with an automatic local Colab gateway."""
import argparse
import contextlib
import getpass
import http.client
import json
import os
from pathlib import Path
import shutil
import secrets
import signal
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.colab_client.dsh_web import write_patch
from tools.colab_gateway import Colab, dsh_gateway

MAC_DSH = "/Applications/AI/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh"


def discover(port, key):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=150)
    try:
        conn.request("GET", "/v1/models", headers={"Authorization": "Bearer " + key})
        response = conn.getresponse()
        if response.status != 200:
            hint = "Check the runtime and notebook cell 6."
            if response.status == 502:
                try:
                    hint = json.load(response)["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    pass
            raise SystemExit(f"Gateway returned HTTP {response.status}. {hint}")
        return json.load(response)["data"]
    finally:
        conn.close()


def default_project():
    config = Path.home() / ".config/colab-gateway/project"
    return (os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("COLAB_QUOTA_PROJECT")
            or (config.read_text().strip() if config.is_file() else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=default_project())
    parser.add_argument("--runtime", help="Select runtimes/... when several notebooks are running")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--existing", action="store_true", help="Use a separately started gateway and hub key")
    parser.add_argument("--port", type=int, help="Local port (automatic for dsh, 8080 with --existing)")
    parser.add_argument("--dsh", default=shutil.which("dsh") or MAC_DSH)
    parser.add_argument("--validate", action="store_true", help="Test chat, real dsh read, cancellation and cleanup")
    parser.add_argument("--model", help="Chat model for --validate")
    parser.add_argument("--profile", default="web", choices=("web", "headless", "tui"))
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments for dsh after --")
    args = parser.parse_args()
    if not shutil.which(args.dsh):
        parser.error("Specify the installed dsh executable with --dsh.")
    if args.model and not args.validate:
        parser.error("--model requires --validate.")
    if args.validate and (args.existing or args.workers < 2):
        parser.error("Validation needs the managed gateway with at least two workers.")
    owner = secrets.token_hex(16) if args.validate else None
    if args.existing:
        key = (os.getenv("COLAB_LLM_API_KEY") or getpass.getpass("Notebook hub API key: ")).strip()
        if not key:
            parser.error("Enter the full hub key from access/api_key.txt.")
        connection = contextlib.nullcontext((args.port or 8080, key))
    else:
        if not args.project:
            parser.error("Pass --project YOUR_PROJECT_ID or set COLAB_QUOTA_PROJECT.")
        connection = dsh_gateway(Colab(args.project, args.runtime), args.port or 0, args.workers, validation=owner)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with connection as (port, key):
            if args.validate:
                from tools.colab_client.validation import validate
                print(json.dumps(validate(port, key, [args.dsh], args.model, owner=owner), indent=2))
                return 0
            return launch(args, port, key)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, http.client.HTTPException) as exc:
        parser.error(str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__)


def launch(args, port, key):
    models = discover(port, key)
    with tempfile.TemporaryDirectory(prefix="colab-dsh-") as directory:
        patch = Path(directory) / "provider.yml"
        model = write_patch(patch, models, port)
        print(f"Using Colab model {model} on 127.0.0.1:{port}", file=sys.stderr)
        extra = args.args[1:] if args.args[:1] == ["--"] else args.args
        if args.profile == "web":
            extra = ["--host", "127.0.0.1", "--port", "0", *extra]
        return subprocess.call([args.dsh, "--profile", args.profile, "--patch", str(patch), *extra],
                               env=dict(os.environ, COLAB_LLM_API_KEY=key))


if __name__ == "__main__":
    raise SystemExit(main())
