#!/bin/sh
# Finder does not inherit the interactive shell's PATH.
set -eu
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$(dirname "$0")"
exec uv run tools/colab_dsh.py "$@"
