#!/usr/bin/env python
"""Double-click launcher. Opens this folder if it holds Bruker experiments."""

import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))

from nmrpipeline.app import launch  # noqa: E402
from nmrpipeline.bruker import expnos  # noqa: E402

# The guard keeps the spawned worker processes from opening windows of their own.
if __name__ == "__main__":
    launch(str(here) if expnos(here) else None)
