#!/usr/bin/env python3
"""Print MCP auth headers for Google's hosted Colab MCP server (https://colaboratory.googleapis.com/mcp).

Claude Code calls this as the server's `headersHelper`. It reuses the Colab CLI's OAuth sign-in (kept in the OS
keychain under service `google-colab-cli`), refreshes the access token in memory and prints
{"Authorization": "Bearer ...", "x-goog-user-project": ...}. It never starts a sign-in: if the token is missing,
run `colab sessions` once. The endpoint needs a quota project with colaboratory.googleapis.com enabled: set
COLAB_QUOTA_PROJECT. Run it with the Colab CLI's own Python (it has keyring and google-auth), for example
~/.local/share/uv/tools/google-colab-cli/bin/python.
"""
import json
import os
import sys

import keyring
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

SCOPE = "https://www.googleapis.com/auth/colaboratory"

raw = keyring.get_password("google-colab-cli", "oauth_token")
if not raw:
    sys.exit("No Colab CLI token in the keychain: run `colab sessions` once to sign in.")
creds = Credentials.from_authorized_user_info(json.loads(raw))
if SCOPE not in (creds.scopes or []):
    sys.exit("The Colab CLI token lacks the colaboratory scope: sign in again with `colab sessions`.")
if not creds.valid:
    creds.refresh(Request())
headers = {"Authorization": f"Bearer {creds.token}"}
project = os.environ.get("COLAB_QUOTA_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
if project:
    headers["x-goog-user-project"] = project
print(json.dumps(headers))
