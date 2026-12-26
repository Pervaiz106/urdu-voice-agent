#!/usr/bin/env bash
# One-click setup and run for macOS / Linux.  Usage:  bash run_mac_linux.sh
set -e
cd "$(dirname "$0")"

PY=$(command -v python3 || command -v python || true)
if [ -z "$PY" ]; then
  echo "Python is not installed. Install Python 3.10+ from https://www.python.org/downloads/"
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  "$PY" -m venv .venv
fi
source .venv/bin/activate

echo "Installing dependencies (first run takes a few minutes)..."
python -m pip install --upgrade pip >/dev/null
pip install -r requirements.txt

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo
  echo "A .env file was created. Paste your Groq API key after GROQ_API_KEY=, save, then run this script again."
  exit 0
fi

echo "Starting the app. Open http://127.0.0.1:8000  (API docs: http://127.0.0.1:8000/docs)"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
