"""One-command launcher – the same on macOS, Windows and Linux.

    python run.py        (on macOS/Linux the command may be called python3)

First run: creates a private Python environment in .venv and installs
requirements.txt into it (one time, a few minutes). Every run: starts the
backend, opens the app in Chrome (or your default browser), and stops the server
automatically a few seconds after the last tab is closed. If the server is
already running, it just opens the browser.

Options:  --no-browser   don't open a browser
          --keep-alive   don't stop when the tab closes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser


ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")
VENV_PY = os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")
REQS = os.path.join(ROOT, "requirements.txt")
STAMP = os.path.join(VENV, ".requirements.sha256")
MIN_PY = (3, 11)


def _fail(msg: str) -> None:
    print(f"\n  ✗ {msg}\n")
    sys.exit(1)


def ensure_environment() -> None:
    """Make sure we run inside .venv with requirements installed; re-launch there if not."""
    if sys.version_info < MIN_PY:
        _fail(f"Python {MIN_PY[0]}.{MIN_PY[1]}+ is needed (this is {sys.version.split()[0]}). "
              "Install it from https://www.python.org/downloads/")
    if os.path.abspath(sys.prefix) == os.path.abspath(VENV):
        return  # already inside the project environment

    try:
        with open(REQS, "rb") as f:
            want = hashlib.sha256(f.read()).hexdigest()
    except PermissionError:
        _fail("Cannot read the project files. On macOS run this from the VS Code terminal, or allow "
              "Terminal under System Settings → Privacy & Security → Files and Folders → Documents.")

    if not os.path.exists(VENV_PY):
        print("First run: creating the Python environment in .venv …")
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    have = open(STAMP).read().strip() if os.path.exists(STAMP) else ""
    if have != want:
        print("Installing dependencies (one time, a few minutes) …")
        subprocess.run([VENV_PY, "-m", "pip", "install", "-q", "--upgrade", "pip"], check=False)
        if subprocess.run([VENV_PY, "-m", "pip", "install", "-q", "-r", REQS]).returncode != 0:
            _fail("Installing dependencies failed – see the error above.")
        with open(STAMP, "w") as f:
            f.write(want)

    # Re-run this script with the environment's Python.
    proc = subprocess.Popen([VENV_PY, os.path.abspath(__file__), *sys.argv[1:]], cwd=ROOT)
    while True:
        try:
            sys.exit(proc.wait())
        except KeyboardInterrupt:
            pass  # Ctrl+C reaches the server too; wait for it to shut down cleanly


def server_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=0.5) as r:
            return json.load(r).get("app") == "real-time-voice-agent"
    except Exception:
        return False


def open_browser(url: str) -> None:
    chrome = "/Applications/Google Chrome.app"
    if sys.platform == "darwin" and os.path.isdir(chrome):
        subprocess.run(["open", "-a", chrome, url], check=False)
    elif shutil.which("google-chrome"):
        subprocess.Popen(["google-chrome", url])
    else:
        webbrowser.open(url)


def open_when_ready(url: str) -> None:
    for i in range(3000):  # up to 10 min: the very first start downloads the speech models
        if i == 50:
            print("Starting… (the first start downloads speech models, ~110 MB – this can take a few minutes)")
        if server_running(url):
            print(f"\n  ➜  App running at {url}\n")
            open_browser(f"{url}/?new=1")
            return
        time.sleep(0.2)
    print(f"Server did not become ready – open {url} manually.")


def main() -> None:
    os.chdir(ROOT)
    ensure_environment()
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--keep-alive", action="store_true")
    args = ap.parse_args()

    if not args.keep_alive:
        os.environ.setdefault("AUTO_SHUTDOWN", "1")

    from backend.config import settings  # after env vars are set

    url = f"http://{settings.host}:{settings.port}"
    if server_running(url):
        print(f"Server already running at {url} – opening browser.")
        open_browser(f"{url}/?new=1")
        return

    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    if settings.auto_shutdown:
        print("The server will stop automatically when you close the browser tab.")

    from backend.main import serve

    serve(settings.host, settings.port)


if __name__ == "__main__":
    main()
