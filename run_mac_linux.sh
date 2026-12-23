#!/bin/sh
# Needs Python 3.10+ with tkinter. First time: python3 -m pip install -r requirements.txt
cd "$(dirname "$0")" && exec python3 run_gui.py "$@"
