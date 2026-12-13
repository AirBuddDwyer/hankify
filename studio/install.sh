#!/usr/bin/env bash
# Create (or update) Song Studio's venv next to Hankify's own: ./studio/install.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
command -v uv >/dev/null || { echo "needs uv (https://docs.astral.sh/uv/)" >&2; exit 1; }
[ -x "$REPO/.venv-studio/bin/python" ] || uv venv "$REPO/.venv-studio" --python 3.12
uv pip install --python "$REPO/.venv-studio/bin/python" -r "$HERE/requirements.txt"
"$REPO/.venv-studio/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
echo "Song Studio venv ready. Restart Hankify Web to enable the Studio tab."
