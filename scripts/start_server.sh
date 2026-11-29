#!/bin/bash
# Starts IME Copilot for the always-on service (used by install_service.sh; can also be run by hand).
# Listens on this computer only (127.0.0.1); other people reach it through Tailscale ('tailscale serve').
set -u
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${IME_VENV:-$HOME/modus_llm/.venv}"
export PATH="$PATH:$HOME/miniforge3/bin:/opt/homebrew/bin:/usr/local/bin"   # Tesseract, Poppler, Ollama
cd "$APP_DIR"

KEY="$(grep '^IME_API_KEY=' .env 2>/dev/null | head -1 | cut -d= -f2- | sed 's/#.*//' | tr -d '[:space:]')"
if [ -z "$KEY" ]; then
  echo "$(date) IME_API_KEY is empty in $APP_DIR/.env. Set an access key before sharing the app." >&2
  exit 1
fi

# Wait for Ollama (it starts with the Ollama app at login), then load the answer model so the first
# question doesn't wait for it.
for i in $(seq 1 60); do
  curl -s http://localhost:11434/api/tags >/dev/null && break
  sleep 5
done
MODEL="$(grep '^IME_MODEL_ANSWER=' .env | cut -d= -f2 | awk '{print $1}')"
if [ -n "$MODEL" ]; then
  curl -s http://localhost:11434/api/generate -d "{\"model\": \"$MODEL\", \"keep_alive\": -1}" >/dev/null &
fi

exec "$VENV/bin/python" -m ime_copilot serve --host 127.0.0.1 --port "${IME_PORT:-8000}"
