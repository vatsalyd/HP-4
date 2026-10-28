#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ "$(uname -s)" == "Linux" ]] || { echo 'Run on the SSH Linux server'; exit 1; }
# The already-working Part 1 Python supplies the interpreter, not its packages.
RIME_BASE_PYTHON="$PWD/.venv/bin/python"
"$RIME_BASE_PYTHON" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,11)'
if [[ ! -x .venv-seedvc/bin/python ]]; then
  "$RIME_BASE_PYTHON" -m venv .venv-seedvc
fi
.venv-seedvc/bin/python -m pip install --upgrade pip
.venv-seedvc/bin/python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv-seedvc/bin/python -m pip install -r requirements-seedvc-inference.txt
.venv-seedvc/bin/python -m pip check
.venv-seedvc/bin/python -c 'import torch, transformers, yaml, librosa, munch, einops, dac; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))'
echo 'Seed-VC inference environment ready. Keep using the Part 1 environment for TTS and metrics.'
