#!/bin/sh
set -eu
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || ./setup.sh
exec .venv/bin/python -m uvicorn lab.api:app --host 127.0.0.1 --port "${PORT:-8741}"
