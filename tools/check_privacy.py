"""Inspect the Git index, including generated notebook payloads. Never echo matches."""
import base64
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_code.privacy import PATTERNS, clean


# Literal dummy hosts used by the URL parsers. Still scan paths, queries and all other hosts.
FIXTURES = {
    "notebook_code/tests/test_gateway.py": ("example.colab.dev",),
    "notebook_code/tests/test_units.py": (
        "x.tailnet.ts.net", "colab-vllm.tailnet.ts.net", "x-3080.colab.dev", "abc-3080.colab.dev",
        "r1.colab.dev", "r2.googleusercontent.com",
        *(name + ".trycloudflare.com" for name in ("brave-mint-otter", "api", "calm-sea", "slow-dns", "abc-def")),
    ),
}


def inspect_file(path, data, seen):
    text = data.decode("utf-8", "replace")
    for host in FIXTURES.get(path, ()):
        text = text.replace("https://" + host, "https://example.invalid")
    if Path(path).name in {"api_key.txt", "hf_token.txt", "credentials.json", "authorized_user.json", ".env"}:
        yield "private configuration"
    if path.endswith(".ipynb"):
        notebook = json.loads(text)
        for cell in notebook["cells"]:
            if cell.get("outputs") or cell.get("execution_count") is not None:
                yield "saved notebook output"
            source = "".join(cell["source"])
            match = re.search(r'HUB_ZIP = """(.*?)"""', source, re.S)
            if match:
                payload = match[1]
                if payload not in seen:
                    seen.add(payload)
                    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
                        for name in archive.namelist():
                            yield from inspect_file(name, archive.read(name), seen)
                source = source.replace(payload, "")
            cell["source"] = source
        text = json.dumps(notebook, ensure_ascii=False).replace(r'\"', '"')
    for category, pattern in PATTERNS.items():
        if pattern.search(text):
            yield category


def main():
    seen = set()
    failed = False
    files = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    for path in filter(None, files):
        data = subprocess.check_output(["git", "show", ":" + path])
        try:
            findings = set(inspect_file(path, data, seen))
        except (ValueError, KeyError, zipfile.BadZipFile):
            findings = {"invalid notebook or payload"}
        if findings:
            failed = True
            print(clean(path), ", ".join(sorted(findings)))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
