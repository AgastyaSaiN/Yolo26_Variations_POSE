#!/bin/bash
# Starts the conversion of every .pt file in put_pt_files_here (Linux).   Usage:  ./RUN.sh            or   ./RUN.sh --quick
cd "$(dirname "$0")" || exit 1
PY=python
command -v python >/dev/null 2>&1 || PY=python3
"$PY" run.py "$@"
