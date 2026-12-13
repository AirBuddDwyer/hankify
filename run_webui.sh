#!/usr/bin/env bash
# Launch Hankify Web, the network web UI (see webui/server.py):  ./run_webui.sh [--host 0.0.0.0] [--port 7860]
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# install_linux.sh keeps its settings in config.json next to this script; the manual setup uses ~/.config/hankifier/.
if [ -z "${HANKIFIER_CONFIG:-}" ] && [ -f "$HERE/config.json" ]; then export HANKIFIER_CONFIG="$HERE/config.json"; fi
CFGPY=python3; [ -x "$HERE/.venv/bin/python" ] && CFGPY="$HERE/.venv/bin/python"
PY="$("$CFGPY" "$HERE/song-pipeline/hankify_config.py" get uvr_python)"
[ -x "$PY" ] || { echo "Python for Hankify not found: $PY (run ./install_linux.sh, or see SETUP.md, 'Config')" >&2; exit 1; }
exec "$PY" "$HERE/webui/server.py" "$@"
