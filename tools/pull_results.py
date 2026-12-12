#!/usr/bin/env python3
"""Copy GPU test results off a Colab runtime as they land, without mounting Drive (no consent click).

Runs on the user's Mac (or any machine signed into Google Colab) while a test runs on the GPU:

    python3 tools/pull_results.py                         # Colab MCP default (auto-discovers the active runtime)
    python3 tools/pull_results.py --runtime runtimes/...  # pin a specific MCP runtime
    python3 tools/pull_results.py --session g4            # Colab CLI fallback (`colab exec`)

By default, every cycle resolves the runtime's Jupyter proxy URL and token via Google's Colab MCP server
(`https://colaboratory.googleapis.com/mcp`) and downloads new or grown benchmark result files
(`/content/*results*.jsonl`) and sample images / clips (`/content/bench_samples/`) over authenticated Jupyter
HTTP — without starting a kernel or touching the GPU job. With `--session`, it falls back to running a small
script via `colab exec`. Result files are append-only, so a local copy is only ever replaced by a longer one.
After three failed cycles in a row (the runtime was stopped or reclaimed) it stops. Commit what it pulled the
usual way (README, "Recording results").
"""
import argparse
import base64
import fnmatch
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

BEGIN, END = "<<<PULL_RESULTS_BEGIN>>>", "<<<PULL_RESULTS_END>>>"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MCP_URL = "https://colaboratory.googleapis.com/mcp"
DEFAULT_HEADERS_HELPER = os.path.expanduser("~/.local/bin/colab-mcp-headers")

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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "Redirects are not allowed", headers, fp)


def _opener():
    return urllib.request.build_opener(_NoRedirect())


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


def mcp_headers(project=None, headers_helper=None, run=subprocess.run):
    """Return HTTP auth headers for Google's hosted Colab MCP server."""
    project = project or os.getenv("COLAB_QUOTA_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
    helper = headers_helper or (DEFAULT_HEADERS_HELPER if os.path.isfile(DEFAULT_HEADERS_HELPER) else None)
    if helper:
        env = dict(os.environ)
        if project:
            env["COLAB_QUOTA_PROJECT"] = project
        r = run([helper], capture_output=True, text=True, timeout=30, env=env)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout or "colab-mcp-headers failed").strip())
        headers = json.loads(r.stdout)
        if project and "x-goog-user-project" not in {k.lower() for k in headers}:
            headers["x-goog-user-project"] = project
        return headers
    try:
        from colab_cli.auth import get_credentials
        session = get_credentials()
        creds = getattr(session, "credentials", None)
        if creds is not None:
            if not creds.valid:
                from google.auth.transport.requests import Request
                creds.refresh(Request())
            headers = {"Authorization": f"Bearer {creds.token}"}
            if project:
                headers["x-goog-user-project"] = project
            return headers
    except ImportError:
        pass
    raise RuntimeError(
        "Colab MCP auth unavailable: install colab-mcp-headers (tools/colab_mcp_headers.py), "
        "run with `uv run`, or pass --session <name> to use the Colab CLI."
    )


def mcp_call(tool, args, headers, timeout=60, opener=None):
    """Call a tool on Google's hosted Colab MCP endpoint and return structuredContent."""
    payload = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": args},
    }).encode()
    req_headers = {
        **headers,
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    req = urllib.request.Request(MCP_URL, data=payload, headers=req_headers, method="POST")
    with (opener or _opener()).open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    body = raw.strip()
    if body.startswith("data:") or "\ndata:" in body:
        data_lines = [line[5:].strip() for line in body.splitlines() if line.startswith("data:")]
        reply = json.loads(data_lines[-1])
    else:
        reply = json.loads(body)
    result = reply.get("result", {})
    if result.get("isError") or "structuredContent" not in result:
        raise RuntimeError(f"Colab MCP {tool} failed. Check Colab login and quota project.")
    return result["structuredContent"]


def _validate_proxy_url(url):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not (parsed.hostname or "").endswith(
        (".colab.dev", ".googleusercontent.com")
    ):
        raise RuntimeError(f"Unexpected Colab proxy URL: {url}")
    return url.rstrip("/")


def mcp_connection(runtime=None, project=None, headers_helper=None, call=None):
    """Resolve (base_url, proxy_headers, runtime_name) via Colab MCP, or None if no runtime exists."""
    if call is None:
        headers = mcp_headers(project=project, headers_helper=headers_helper)
        call = lambda tool, args: mcp_call(tool, args, headers)
    if runtime:
        rt = call("get_runtime", {"name": runtime})
    else:
        available = call("list_runtimes", {}).get("runtimes", [])
        if not available:
            return None
        if len(available) > 1:
            names = ", ".join(r.get("name", "?") for r in available)
            raise RuntimeError(f"Multiple runtimes active ({names}); pick one with --runtime.")
        rt = available[0]
    info = rt["connectionInfo"]
    url = _validate_proxy_url(info["url"])
    return url, {"X-Colab-Runtime-Proxy-Token": info["token"]}, rt["name"]


def _http_get(url, headers, timeout=120, opener=None):
    req = urllib.request.Request(url, headers=headers, method="GET")
    with (opener or _opener()).open(req, timeout=timeout) as resp:
        return resp.read()


def pull_once_mcp(runtime=None, project=None, headers_helper=None, results_dir=None, samples_dir=None,
                  patterns=PATTERNS, timeout=120, call=None, fetch=None):
    """Pull matching result files via Colab MCP + Jupyter HTTP. Returns {remote: bytes} or None if gone."""
    conn = mcp_connection(runtime=runtime, project=project, headers_helper=headers_helper, call=call)
    if conn is None:
        return None
    base_url, proxy_headers, _ = conn
    if fetch is None:
        opener = _opener()
        fetch = lambda url, hdrs: _http_get(url, hdrs, timeout=timeout, opener=opener)

    out = {}
    dir_cache = {}
    for pattern, limit in patterns:
        remote_dir = os.path.dirname(pattern)
        name_glob = os.path.basename(pattern)
        jdir = remote_dir.lstrip("/")
        if jdir not in dir_cache:
            list_url = f"{base_url}/api/contents/{urllib.parse.quote(jdir, safe='/')}?content=1"
            try:
                dir_cache[jdir] = json.loads(fetch(list_url, proxy_headers).decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 404 and remote_dir != "/content":
                    dir_cache[jdir] = {"content": []}
                else:
                    return None
        listing = dir_cache[jdir]
        for item in sorted(listing.get("content") or [], key=lambda x: x.get("name", "")):
            if item.get("type") != "file":
                continue
            name = item.get("name", "")
            if not fnmatch.fnmatch(name, name_glob):
                continue
            size = item.get("size")
            if size is not None and size > limit:
                continue
            jpath = item.get("path", f"{jdir}/{name}").lstrip("/")
            remote = "/" + jpath
            if results_dir and samples_dir and size is not None:
                dst = local_path(remote, results_dir, samples_dir)
                if os.path.exists(dst) and os.path.getsize(dst) >= size:
                    continue
            file_url = f"{base_url}/files/{urllib.parse.quote(jpath, safe='/')}"
            data = fetch(file_url, proxy_headers)
            if len(data) <= limit:
                out[remote] = data
    return out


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
    ap.add_argument("--runtime", help="Colab MCP runtime name (runtimes/...); omit to auto-discover")
    ap.add_argument("--project", default=os.getenv("COLAB_QUOTA_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT"),
                    help="Google Cloud quota project for Colab MCP")
    ap.add_argument("--headers-helper", help="Path to colab-mcp-headers script")
    ap.add_argument("--session", help="Colab CLI fallback: runtime name in `colab sessions`")
    ap.add_argument("--every", type=int, default=60, help="seconds between pulls")
    ap.add_argument("--colab", default=os.path.expanduser("~/.local/bin/colab"))
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results", "runs", "raw"))
    ap.add_argument("--samples-dir", default=os.path.join(ROOT, "results", "samples", "incoming"))
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    if a.session and a.runtime:
        ap.error("Use either --runtime (Colab MCP) or --session (Colab CLI), not both.")
    target = a.session or a.runtime or "active Colab MCP runtime"
    failures = 0
    while True:
        try:
            if a.session:
                files = pull_once(a.session, a.colab)
            else:
                files = pull_once_mcp(
                    runtime=a.runtime,
                    project=a.project,
                    headers_helper=a.headers_helper,
                    results_dir=a.results_dir,
                    samples_dir=a.samples_dir,
                )
        except Exception as e:                     # auth/CLI missing, timeout, runtime gone
            print(f"[pull] {e!r}", file=sys.stderr)
            files = None
        if files is None:
            failures += 1
            print(f"[pull] no answer from {target} ({failures} in a row)", file=sys.stderr)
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
