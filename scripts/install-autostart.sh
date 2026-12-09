#!/usr/bin/env bash
# Install autostart entries for the engine + dashboard.
#   scripts/install-autostart.sh systemd   # Linux (systemd --user)
#   scripts/install-autostart.sh launchd   # macOS (launchd --user)
#   scripts/install-autostart.sh show      # print status
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
LA_DIR="$HOME/Library/LaunchAgents"

case "${1:-}" in
  systemd)
    mkdir -p "$UNIT_DIR"
    sed -e "s|%h/qwen4-gfx1151-engine|$ROOT|g" \
        "$ROOT/deploy/systemd/qwen4-engine.service" > "$UNIT_DIR/qwen4-engine.service"
    sed -e "s|%h/qwen4-gfx1151-engine|$ROOT|g" \
        "$ROOT/deploy/systemd/qwen4-dashboard.service" > "$UNIT_DIR/qwen4-dashboard.service"
    systemctl --user daemon-reload
    systemctl --user enable --now qwen4-engine.service qwen4-dashboard.service
    systemctl --user --no-pager status qwen4-engine.service | head -5
    echo "dashboard: http://127.0.0.1:8090"
    command -v loginctl >/dev/null && loginctl enable-linger "$USER" 2>/dev/null || true
    ;;
  launchd)
    mkdir -p "$LA_DIR"
    sed -e "s|/Users/CHANGE_ME/qwen4-gfx1151-engine|$ROOT|g" \
        "$ROOT/deploy/launchd/com.qwen4.engine.plist" > "$LA_DIR/com.qwen4.engine.plist"
    launchctl unload "$LA_DIR/com.qwen4.engine.plist" 2>/dev/null || true
    launchctl load "$LA_DIR/com.qwen4.engine.plist"
    echo "loaded $LA_DIR/com.qwen4.engine.plist"
    ;;
  show)
    systemctl --user --no-pager status qwen4-engine qwen4-dashboard 2>/dev/null \
      || launchctl list | grep qwen4 || true
    ;;
  *)
    echo "usage: $0 {systemd|launchd|show}" >&2; exit 2;;
esac
