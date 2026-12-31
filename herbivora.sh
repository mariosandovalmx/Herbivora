#!/usr/bin/env bash
# Launch Herbivora GUI (macOS / Linux)
set -euo pipefail
cd "$(dirname "$0")"

if [[ -x ".venv/bin/python" ]]; then
  .venv/bin/python torch_device.py --ensure || true
  exec .venv/bin/python -m gui.main
fi

echo "The .venv folder does not exist or startup failed."
echo "Please run ./install.sh first."
exit 1
