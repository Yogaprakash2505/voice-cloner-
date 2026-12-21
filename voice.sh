#!/bin/sh
here=$(cd "$(dirname "$0")" && pwd)
PYTHONUTF8=1 PYTHONPATH="$here" exec "$here/.venv/bin/python" -m voicecloner "$@"
