#!/usr/bin/env bash
# Herbivora installer for macOS / Linux
# - macOS: installs default PyTorch (CPU + Metal/MPS when available)
# - Linux: CUDA wheels matched to the NVIDIA driver if nvidia-smi works, otherwise CPU
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================"
echo "  Herbivora - Dependency Installation"
echo "============================================"
echo

PY=""
if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
elif command -v python >/dev/null 2>&1; then
  PY="python"
else
  echo "ERROR: Python 3 not found."
  echo "Install Python 3.10+ and re-run this script."
  exit 1
fi

echo "Using: $PY"
"$PY" --version

if [[ ! -x ".venv/bin/python" ]]; then
  echo
  echo "Creating virtual environment .venv ..."
  "$PY" -m venv .venv
fi

echo
echo "Upgrading pip..."
.venv/bin/python -m pip install --upgrade pip

OS="$(uname -s)"

echo
echo "Installing PyTorch for this computer (GPU auto-detect)..."
.venv/bin/python torch_device.py --flavor auto

echo
echo "Installing Herbivora packages from requirements.txt..."
.venv/bin/python -m pip install -r requirements.txt

echo
echo "Restoring the PyTorch build that matches this computer..."
.venv/bin/python torch_device.py --flavor auto --force

echo
echo "Downloading model weights (~226 MB, first time only)..."
if ! .venv/bin/python download_models.py; then
  echo "WARNING: Model download failed. Retry with:"
  echo "  .venv/bin/python download_models.py"
  echo "Or place files manually in models/ — see models/README.md"
fi

echo
echo "============================================"
echo "  Installation completed"
echo "============================================"
echo
if [[ "$OS" == "Darwin" ]]; then
  echo "On Apple Silicon / modern Macs, Metal (MPS) is used automatically when available."
fi
echo "Open the application with: ./herbivora.sh"
if [[ "$OS" == "Darwin" ]]; then
  echo
  echo "Creating Herbivora.app with the leaf icon..."
  if [[ -x "packaging/create_macos_app.sh" ]] || [[ -f "packaging/create_macos_app.sh" ]]; then
    chmod +x packaging/create_macos_app.sh 2>/dev/null || true
    bash packaging/create_macos_app.sh || echo "  (app shortcut skipped — run packaging/create_macos_app.sh later)"
  fi
fi
echo
