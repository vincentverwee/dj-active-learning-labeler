#!/usr/bin/env bash
# One-time setup: Python env for the sorter in WSL Ubuntu 22.04 (Python 3.10, like the Claude VM). Run via setup-wsl.bat.
set -euo pipefail
cd "$(dirname "$0")"
sudo apt-get update -q && sudo apt-get install -y -q ffmpeg python3.10-venv
VENV="$HOME/djsorter"                    # in the Linux file system: much faster than on C:
[ -x "$VENV/bin/python" ] || python3.10 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -r requirements.txt
"$VENV/bin/pip" install --no-deps musicnn==0.1.0
"$VENV/bin/python" -c "import musicnn, librosa, sklearn, tensorflow, essentia, numpy; print('OK: numpy', numpy.__version__, '| tensorflow', tensorflow.__version__, '| scikit-learn', sklearn.__version__)"
