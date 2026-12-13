#!/bin/bash
cd "$(dirname "$0")" || exit 1
PY=python
command -v python >/dev/null 2>&1 || PY=python3
"$PY" check_setup.py
