#!/usr/bin/env bash
# One-time setup on a Mac with Apple Silicon. Run from the repo folder: bash scripts/setup_mac.sh
set -euo pipefail
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ needed (brew install python@3.12)"'
"$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
python -c 'import torch, lerobot; print("PyTorch", torch.__version__, "| LeRobot", lerobot.__version__, "| Apple GPU:", torch.backends.mps.is_available())'
pytest -q
echo "Setup done. Next: source .venv/bin/activate && python scripts/run_sweep.py --only baseline --episodes 10"
