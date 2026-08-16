#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
PYTHON_BIN="${PYTHON_BIN:-/home/czb-temp/CAM-MoE/.venv/bin/python}"
"$PYTHON_BIN" -m unittest discover -s tests -p 'test_*.py' -v
