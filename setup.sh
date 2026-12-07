#!/bin/sh
set -eu
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo 'Install uv first (brew install uv).'; exit 1; }
uv venv --allow-existing --python 3.12 .venv
uv pip sync requirements.lock
if [ "${1:-}" = models ]; then HF_HUB_DISABLE_XET=1 .venv/bin/python -m lab.registry; fi
