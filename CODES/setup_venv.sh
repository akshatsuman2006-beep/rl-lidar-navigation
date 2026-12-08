#!/usr/bin/env bash
# Ubuntu 24.04 blocks system-wide pip (PEP 668), so everything goes into a venv.
# Creates <project>/.venv (one level above CODES/) and installs the training stack.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/../.venv"
sudo_hint="sudo apt install python3-venv python3-pip"
python3 -m venv "$VENV" || { echo "venv failed; try: $sudo_hint"; exit 1; }
"$VENV/bin/pip" install --upgrade pip
# CPU wheel (~200 MB). For CUDA use: pip install torch --index-url https://download.pytorch.org/whl/cu128
"$VENV/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install -r "$HERE/requirements.txt"
echo "Done. Activate with: source $VENV/bin/activate"
