#!/bin/bash
# macOS/Linux shortcut for:  python3 run.py
# (run.py does everything: first-time setup, starting the server, opening the browser)
cd "$(dirname "$0")" || exit 1
PY=$(command -v python3 || command -v python) || { echo "Python 3.11+ not found – install it from python.org"; exit 1; }
exec "$PY" run.py "$@"
