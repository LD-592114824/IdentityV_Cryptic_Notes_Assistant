#!/bin/bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BASE_DIR"
PYTHON_BIN=""
if command -v python3 >/dev/null 2>&1; then PYTHON_BIN="$(command -v python3)"; fi
if [ -z "$PYTHON_BIN" ] && command -v brew >/dev/null 2>&1; then brew install python; PYTHON_BIN="$(command -v python3)"; fi
if [ -z "$PYTHON_BIN" ]; then
  echo "未找到 Python 3。请安装 Homebrew 后重新运行，或从 https://www.python.org/downloads/macos/ 安装 Python 3。"
  exit 1
fi
if [ ! -d .venv ]; then "$PYTHON_BIN" -m venv .venv; fi
"$BASE_DIR/.venv/bin/python" -m pip install --upgrade pip
"$BASE_DIR/.venv/bin/python" -m pip install -r annotation_tool/requirements-annotation.txt
exec "$BASE_DIR/.venv/bin/python" annotation_tool/main.py --samples-root "$BASE_DIR/samples_precropped" --dataset-root "$BASE_DIR/dataset"
