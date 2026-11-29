#!/bin/bash
# Makes IME Copilot start at login and restart by itself if it stops (macOS launchd).
#   bash scripts/install_service.sh            install / reinstall and start
#   bash scripts/install_service.sh remove     stop and remove
# Logs: ~/modus_llm/logs/ime-copilot.log
set -eu
LABEL=com.modus.imecopilot
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOGS="$HOME/modus_llm/logs"
UID_NOW="$(id -u)"

launchctl bootout "gui/$UID_NOW/$LABEL" 2>/dev/null || true
if [ "${1:-}" = "remove" ]; then
  rm -f "$PLIST"
  echo "Removed. IME Copilot no longer starts by itself."
  exit 0
fi

chmod +x "$APP_DIR/scripts/start_server.sh"
mkdir -p "$LOGS" "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$APP_DIR/scripts/start_server.sh</string></array>
  <key>WorkingDirectory</key><string>$APP_DIR</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>20</integer>
  <key>StandardOutPath</key><string>$LOGS/ime-copilot.log</string>
  <key>StandardErrorPath</key><string>$LOGS/ime-copilot.log</string>
</dict></plist>
PL
launchctl bootstrap "gui/$UID_NOW" "$PLIST"
sleep 5
if curl -s http://127.0.0.1:${IME_PORT:-8000}/health >/dev/null; then
  echo "IME Copilot is running: http://127.0.0.1:${IME_PORT:-8000}"
else
  echo "Started; it may need a few more seconds. If it doesn't come up, see $LOGS/ime-copilot.log"
fi
echo "After updating the code (git pull), restart it with:  launchctl kickstart -k gui/$UID_NOW/$LABEL"
