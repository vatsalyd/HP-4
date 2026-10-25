#!/usr/bin/env bash
# Run explicitly on the REMOTE Linux server. Nothing invokes this automatically.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Run this script on your remote Linux server." >&2
  exit 1
fi
SETUP_MODE="${1:-data}"
if [[ "$SETUP_MODE" == "--data-only" ]]; then SETUP_MODE=data; fi
if [[ "$SETUP_MODE" != "train" && "$SETUP_MODE" != "data" ]]; then
  echo "Usage: bash notebooks/setup_server.sh [data|train] (default: data only)" >&2
  exit 1
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
  for candidate in python3.10 python3.11 python3 python; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,11) else 1)' 2>/dev/null; then
      PYTHON_BIN="$(command -v "$candidate")"
      break
    fi
  done
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
  # uv-managed Python may exist without a versioned executable on PATH.
  rime_uv_bin="$(command -v uv || true)"
  if [[ -z "$rime_uv_bin" && -x "${HOME}/.local/bin/uv" ]]; then
    rime_uv_bin="${HOME}/.local/bin/uv"
  fi
  if [[ -n "$rime_uv_bin" ]]; then
    PYTHON_BIN="$("$rime_uv_bin" python find 3.11 2>/dev/null || true)"
  fi
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
  echo 'No compatible Python 3.10/3.11 found. Install Python 3.11 on THIS SERVER:' >&2
  echo '  curl -LsSf https://astral.sh/uv/install.sh | sh' >&2
  echo '  "$HOME/.local/bin/uv" python install 3.11' >&2
  echo 'Then rerun from the repository root:' >&2
  echo '  PYTHON_BIN="$("$HOME/.local/bin/uv" python find 3.11)" bash notebooks/setup_server.sh' >&2
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,11), "Use Python 3.10 or 3.11"'
command -v git >/dev/null
if [[ "$SETUP_MODE" == "train" ]]; then
  command -v nvidia-smi >/dev/null
  nvidia-smi
fi
if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON_BIN" -m venv .venv
else
  .venv/bin/python -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,11), "Existing environment must use Python 3.10 or 3.11"'
fi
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
if [[ "$SETUP_MODE" == "train" ]]; then
  .venv/bin/python -m pip install jupyterlab==4.3.1
fi
.venv/bin/python -m pip check
echo 'Setup complete. From the repository root: source notebooks/.venv/bin/activate'
echo 'Use notebooks/REMOTE_RUNBOOK.md for the ordered baseline commands.'
