#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi

./.venv/bin/pip install -q --disable-pip-version-check -r demo/requirements.txt

export OHP_MODEL="${OHP_MODEL:-unsloth/gemma-3-270m-it}"
export PORT="${PORT:-7860}"

exec ./.venv/bin/python demo/ohp_demo.py
