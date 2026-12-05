#!/usr/bin/env bash
# Chạy từ thư mục bất kỳ bằng Git Bash, Bash trên Linux hoặc macOS.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${PYTHON:-}" ]]; then
    interpreter="$PYTHON"
elif [[ -x .venv/Scripts/python.exe ]]; then
    interpreter=.venv/Scripts/python.exe
elif [[ -x .venv/bin/python ]]; then
    interpreter=.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then
    interpreter=python3
else
    interpreter=python
fi
if [[ $# -eq 0 ]]; then
    set -- all
fi
exec "$interpreter" -m src.source "$@"
