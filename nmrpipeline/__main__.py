"""Open the window, or run every step on one folder without it:

    python -m nmrpipeline [folder]
    python -m nmrpipeline --run folder [--settings file.json] [--procno 1]

Without --settings, a nmrpipeline.json saved in the folder is used if there is one.
"""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    if "--run" not in sys.argv:
        from .app import launch
        launch(sys.argv[1] if len(sys.argv) > 1 else None)
        sys.exit()
    from .settings import PipelineSettings, load
    from .steps import run_all
    from .varian import open_folder

    ap = argparse.ArgumentParser(prog="nmrpipeline")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--settings", type=Path)
    ap.add_argument("--procno", default="1")
    a = ap.parse_args()
    folder = open_folder(a.run)
    own = folder / "nmrpipeline.json"
    s = load(a.settings) if a.settings else load(own) if own.is_file() else PipelineSettings()
    res = run_all(folder, s, a.procno, progress=lambda i, n, msg: print(f"\r{msg} ({i}/{n})".ljust(50), end="",
                                                                        file=sys.stderr, flush=True))
    print(file=sys.stderr)
    print(f"{folder}", *res.lines, *[f"FAILED {e}: {m}" for e, m in res.failed], sep="\n")
