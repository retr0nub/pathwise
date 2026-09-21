#!/usr/bin/env python3
"""
run.py — one-command launcher for Pathwise.

What it does, in order:
  1. Checks whether Ollama is installed. If not, prints install instructions
     and continues anyway (the Search tab works fine without it).
  2. Starts `ollama serve` in the background if it isn't already running.
  3. Pulls the two required models (nomic-embed-text, llama3.2) if they're
     not already present — only if Ollama is installed.
  4. Starts the Pathwise API server (uvicorn).
  5. Opens your browser at http://localhost:8080 automatically.

Usage:
    python run.py
    python run.py --no-browser      # skip auto-opening the browser
    python run.py --port 9000       # run on a different port
    python run.py --skip-ollama     # don't touch Ollama at all
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

HOST = "0.0.0.0"
DISPLAY_HOST = "localhost"
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "llama3.2"

ROOT = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[run] {msg}", flush=True)


def ollama_installed() -> bool:
    return shutil.which("ollama") is not None


def ollama_running() -> bool:
    try:
        import requests
        r = requests.get("http://127.0.0.1:11434/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def ollama_models() -> set[str]:
    try:
        import requests
        r = requests.get("http://127.0.0.1:11434/api/tags", timeout=3)
        if r.status_code != 200:
            return set()
        return {m["name"].split(":")[0] for m in r.json().get("models", [])}
    except Exception:
        return set()


def start_ollama_server() -> subprocess.Popen | None:
    log("Starting `ollama serve` in the background...")
    try:
        proc = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return None

    for _ in range(15):
        if ollama_running():
            log("Ollama is up.")
            return proc
        time.sleep(1)

    log("Ollama didn't come up in time — continuing without it.")
    return proc


def ensure_models() -> None:
    have = ollama_models()
    for model in (EMBED_MODEL, GEN_MODEL):
        if model in have:
            log(f"Model '{model}' already pulled.")
            continue
        log(f"Pulling '{model}' (first time only, may take a few minutes)...")
        try:
            subprocess.run(["ollama", "pull", model], check=True)
        except subprocess.CalledProcessError:
            log(f"Failed to pull '{model}' — Documents/Ask AI tabs may not work until you run "
                f"`ollama pull {model}` manually.")


def setup_ollama() -> None:
    if not ollama_installed():
        log("Ollama is not installed — skipping. The Search tab will still work fine.")
        log("To enable Documents/Ask AI: install from https://ollama.com, then re-run this script.")
        return

    if ollama_running():
        log("Ollama is already running.")
    else:
        start_ollama_server()

    if ollama_running():
        ensure_models()


def ensure_deps() -> None:
    try:
        import fastapi, uvicorn, numpy, requests, pydantic  # noqa: F401
    except ImportError:
        log("Installing Python dependencies from requirements.txt...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
            check=True,
        )


def start_pathwise(port: int, open_browser: bool) -> None:
    log(f"Starting Pathwise on http://{DISPLAY_HOST}:{port} ...")
    if open_browser:
        def _open():
            time.sleep(2)
            webbrowser.open(f"http://{DISPLAY_HOST}:{port}")

        import threading
        threading.Thread(target=_open, daemon=True).start()

    # Runs in the foreground so Ctrl+C stops everything cleanly.
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", HOST, "--port", str(port)],
        cwd=str(ROOT),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Pathwise (and Ollama, if installed).")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-browser", action="store_true", help="Don't auto-open the browser.")
    ap.add_argument("--skip-ollama", action="store_true", help="Don't start or check Ollama.")
    args = ap.parse_args()

    log("=== Pathwise launcher ===")
    ensure_deps()

    if not args.skip_ollama:
        setup_ollama()
    else:
        log("Skipping Ollama setup (--skip-ollama).")

    start_pathwise(port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Stopped.")
