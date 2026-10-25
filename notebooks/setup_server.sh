#!/usr/bin/env bash
# Run explicitly on the REMOTE Linux server. Nothing invokes this automatically.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Run this script on your remote Linux server." >&2
  exit 1
fi
SETUP_MODE="${1:-train}"
if [[ "$SETUP_MODE" != "train" && "$SETUP_MODE" != "--data-only" ]]; then
  echo "Usage: bash notebooks/setup_server.sh [--data-only]" >&2
  exit 1
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3.10 >/dev/null; then PYTHON_BIN=python3.10
  elif command -v python3.11 >/dev/null; then PYTHON_BIN=python3.11
  else echo "Python 3.10/3.11 is required. Set PYTHON_BIN to its executable." >&2; exit 1
  fi
fi
"$PYTHON_BIN" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,11), "Use Python 3.10 or 3.11"'
command -v git >/dev/null
if [[ "$SETUP_MODE" == "train" ]]; then
  command -v nvidia-smi >/dev/null
  nvidia-smi
fi
"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if [[ "$SETUP_MODE" == "train" ]]; then
  # RTX 3060 supports this stack; the installed driver must support CUDA 12.1.
  TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
  .venv/bin/python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url "$TORCH_INDEX_URL"
  .venv/bin/python -m pip install -r requirements-train.txt
  .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable: check driver/PyTorch installation"; print(torch.__version__, torch.cuda.get_device_name(0))'
else
  .venv/bin/python -m pip install -r requirements-data.txt
fi
.venv/bin/python -m pip install jupyterlab==4.3.1
.venv/bin/python -m pip check
echo 'Setup complete. From the repository root: source notebooks/.venv/bin/activate'
echo 'Use notebooks/REMOTE_RUNBOOK.md for the ordered baseline commands.'
