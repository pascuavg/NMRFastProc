"""One spectrum per core."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

_pool: ProcessPoolExecutor | None = None


def label(path: Path) -> str:
    """The experiment number of an expno or procno folder."""
    return path.parent.parent.name if path.parent.name == "pdata" else path.name


def pmap(fn, paths: list[Path], progress, verb: str) -> dict:
    """Return {path: fn(path) or the exception it raised}, in input order.

    Processes rather than threads, because the phase search is thousands of
    small NumPy calls that hold the GIL. For 65 spectra on 8 cores a full run
    went from 75 s to 12 s. Fewer than four spectra are processed in place.

    One pool is shared by all steps: starting a pool costs about 1 s on
    Windows. Each worker is limited to one BLAS thread; with eight threads per
    worker the phase step was slower (12.1 s against 11.1 s).
    """
    global _pool
    out = {}
    if len(paths) < 4 or (os.cpu_count() or 1) < 4:
        for n, p in enumerate(paths, 1):
            progress(n, len(paths), f"{verb} {label(p)}")
            try:
                out[p] = fn(p)
            except Exception as exc:  # noqa: BLE001
                out[p] = exc
        return out
    if _pool is None:
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(key, "1")
        _pool = ProcessPoolExecutor(os.cpu_count())
    futures = {_pool.submit(fn, p): p for p in paths}
    for n, f in enumerate(as_completed(futures), 1):
        p = futures[f]
        progress(n, len(paths), f"{verb} {label(p)}")
        try:
            out[p] = f.result()
        except Exception as exc:  # noqa: BLE001
            out[p] = exc
    if any(isinstance(v, BrokenProcessPool) for v in out.values()):
        _pool = None
    return {p: out[p] for p in paths}
