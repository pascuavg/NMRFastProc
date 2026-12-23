"""The processing steps, each run over a whole study folder.

Each step works in place on one procno per experiment and skips spectra its own
marker shows are already done. Otherwise a second baseline would be fitted to
already flattened data and silently subtracted as well.

With `force`, a step redoes its work from the original rather than on top of
it: the baseline this program subtracted is restored first, and a new transform
clears what later steps recorded about the old spectrum. With `only` (an
experiment number), a single spectrum is processed, still using the whole study
where a step needs it. `skip` lists experiment numbers that an earlier step of
the same run failed on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np

from . import qc, transform
from .baseline import BaselineParams, correct
from .bruker import (BASELINE_MARKER, PHASE_MARKER, TRANSFORM_MARKER, expnos, find_datasets, fingerprint, load,
                     marker, own_baseline, read_real, update_procs, water_ppm, write_pair, write_real)
from .parallel import label, pmap
from .phase import phase_study
from .reference import COMPOUNDS, STRAY_PPM, corrected_axis, find_reference, find_tsp
from .settings import PipelineSettings, TransformSettings

Progress = Callable[[int, int, str], None]


@dataclass
class Result:
    done: int = 0
    skipped: int = 0
    failed: list = field(default_factory=list)
    lines: list = field(default_factory=list)

    def summary(self, verb: str) -> str:
        bits = [f"{verb} {self.done}"]
        if self.skipped:
            bits.append(f"{self.skipped} already done")
        if self.failed:
            bits.append(f"{len(self.failed)} failed")
        return ", ".join(bits)

    def attempt(self, name: str, fn: Callable) -> None:
        try:
            fn()
            self.done += 1
        except Exception as exc:  # noqa: BLE001
            self.failed.append((name, f"{type(exc).__name__}: {exc}"))

    def tally(self, results: dict) -> None:
        for path, out in results.items():
            if isinstance(out, Exception):
                self.failed.append((label(path), f"{type(out).__name__}: {out}"))
            else:
                self.done += 1


def _pick(paths: list[Path], only: str | None, skip: frozenset = frozenset()) -> list[Path]:
    return [p for p in paths if (only is None or label(p) == only) and label(p) not in skip]


def _todo(paths: list[Path], marker: str, force: bool, res: Result) -> list[Path]:
    todo = [p for p in paths if force or not (p / marker).is_file()]
    res.skipped = len(paths) - len(todo)
    return todo


def undo_baseline(path: Path) -> bool:
    """Restore the baseline this program subtracted. Return whether there was one."""
    b = own_baseline(path)
    if b is None:
        return False
    write_real(path, read_real(path)[1] + b)
    for name in (BASELINE_MARKER, "baseline.txt"):
        (path / name).unlink()
    return True


def _transform(expno: Path, t: TransformSettings, procno: str) -> None:
    dest = transform.write(transform.load_fid(expno, t.si, t.window, t.lb), procno)
    # This is a new spectrum. The later steps' records describe the old one and
    # would make those steps skip it.
    for name in (PHASE_MARKER, BASELINE_MARKER, "baseline.txt"):
        (dest / name).unlink(missing_ok=True)


def run_transform(root, settings: PipelineSettings, procno: str = "1", *, force: bool = False,
                  progress: Progress = lambda *_: None, only: str | None = None,
                  skip: frozenset = frozenset()) -> Result:
    res = Result()
    fids = [e for e in expnos(root) if (e / "fid").is_file()]
    if not fids:
        res.lines.append("no raw FIDs found; the data is already transformed")
    todo = _todo(_pick(fids, only, skip), str(Path("pdata") / procno / TRANSFORM_MARKER), force, res)
    res.tally(pmap(partial(_transform, t=settings.transform, procno=procno), todo, progress, "transforming"))
    return res


def run_phase(root, settings: PipelineSettings, procno: str = "1", *, force: bool = False,
              progress: Progress = lambda *_: None, only: str | None = None,
              skip: frozenset = frozenset()) -> Result:
    res = Result()
    study = find_datasets(root, procno)
    todo, restored = [], []
    for path in _todo(_pick(study, only, skip), PHASE_MARKER, force, res):
        try:
            if undo_baseline(path):   # 1r without its baseline no longer matches 1i, so phase without it
                restored.append(path)
            todo.append(path)
        except (OSError, ValueError) as exc:
            res.failed.append((label(path), f"{type(exc).__name__}: {exc}"))
    if not todo:
        return res
    p = settings.phase
    phases, res.lines, failed = phase_study(todo, p.preset, p.strategy, p.gamma, progress, study)
    res.failed += failed

    def save(path: Path, ph) -> None:
        spec = load(path)
        nc = write_pair(path, spec.apply(ph), spec.nc_proc)
        update_procs(path, {"PHC0": float(ph.p0), "PHC1": float(ph.p1), "PH_mod": 1,
                            "NC_proc": int(nc), "BYTORDP": 0, "DTYPP": 0})
        marker(path, PHASE_MARKER, {"phc0": float(ph.p0), "phc1": float(ph.p1),
                                           "origin_phc0": float(spec.origin.p0),
                                           "origin_phc1": float(spec.origin.p1)})

    for n, (path, ph) in enumerate(phases.items(), 1):
        progress(n, len(phases), f"saving {label(path)}")
        res.attempt(label(path), lambda: save(path, ph))

    # A spectrum that failed here has already had its baseline restored above. Without
    # a report line, a Phase run on its own would leave it uncorrected silently.
    bad = {name for name, _ in res.failed}
    for path in restored:
        if label(path) in bad:
            try:
                _flatten(path, settings.baseline)
                res.lines.append(f"{label(path)} kept its old phase; baseline fitted again")
            except Exception as exc:  # noqa: BLE001
                res.lines.append(f"{label(path)} kept its old phase but is now without a baseline "
                                 f"correction ({type(exc).__name__}: {exc}); run Baseline on it")
    return res


def _flatten(path: Path, params: BaselineParams) -> None:
    undo_baseline(path)
    ppm, y = read_real(path)
    b = correct(ppm, y, params, water_ppm(path))
    write_real(path, y - b)
    np.savetxt(path / "baseline.txt", b, fmt="%.6e",
               header="baseline subtracted from the source spectrum, one value per point")
    phased = marker(path, PHASE_MARKER)
    marker(path, BASELINE_MARKER, {"params": params.to_dict(), "phase_correction": phased or None,
                                   "reference": phased.get("reference"), "written": fingerprint(path)})


def run_baseline(root, settings: PipelineSettings, procno: str = "1", *, force: bool = False,
                 progress: Progress = lambda *_: None, only: str | None = None,
                 skip: frozenset = frozenset()) -> Result:
    res = Result()
    todo = _todo(_pick(find_datasets(root, procno), only, skip), BASELINE_MARKER, force, res)
    res.tally(pmap(partial(_flatten, params=settings.baseline), todo, progress, "baseline"))
    return res


def run_reference(root, settings: PipelineSettings, procno: str = "1", *, force: bool = False,
                  progress: Progress = lambda *_: None, only: str | None = None,
                  skip: frozenset = frozenset()) -> Result:
    """Measure the reference line in every spectrum, then set each axis (or only `only`'s).

    A spectrum with no reference line close to the study's gets the study median.
    """
    res = Result()
    compound, target = settings.reference.compound, float(settings.reference.ppm)
    split = COMPOUNDS.get(compound, (0.0, 0.0))[1]
    paths, axes, found = find_datasets(root, procno), {}, {}
    for n, path in enumerate(paths, 1):
        progress(n, len(paths), f"measuring {label(path)}")
        try:
            spec = load(path)
        except Exception as exc:  # noqa: BLE001
            res.failed.append((label(path), f"{type(exc).__name__}: {exc}"))
            continue
        axes[path] = (spec.sf, spec.offset)
        pos = (find_tsp(spec.ppm, spec.real(), spec.sf, target) if compound == "TSP/DSS"
               else find_reference(spec.ppm, spec.real(), spec.sf, target, split))
        if pos is not None:
            found[path] = pos
    if not found:
        res.lines.append(f"no {compound} line found in any spectrum; nothing applied")
        return res
    # A sample without TSP still has some small sharp line near 0 ppm. In one study,
    # three such samples locked onto a 7-sigma impurity 0.17 ppm away, while the real
    # TSP lines of the other 62 were within 0.004 ppm of their median. Lines are
    # compared as frequencies, not ppm: in another study the files came with stored
    # references of -90, 0 and +48 Hz, so TSP moved 0.17 ppm between spectra on their
    # own axes, yet was within 5.6 Hz in frequency in all 119 where it was found.
    hz = {p: axes[p][0] * (1e6 + v) for p, v in found.items()}
    f0 = float(np.median(list(hz.values())))
    found = {p: v for p, v in found.items() if abs(hz[p] - f0) <= STRAY_PPM * axes[p][0]}

    def center(path: Path) -> None:
        pos = found.get(path, f0 / axes[path][0] - 1e6)
        sf, offset = corrected_axis(*axes[path], pos, target)
        update_procs(path, {"SF": sf, "OFFSET": offset})
        if (path / PHASE_MARKER).is_file():
            marker(path, PHASE_MARKER, {"reference": {
                "compound": compound, "ppm": target, "observed_ppm": pos, "measured": path in found,
                "sf": sf, "offset": offset}})

    moved = _pick(list(axes), only, skip)
    for n, path in enumerate(moved, 1):
        progress(n, len(moved), f"centering {label(path)}")
        res.attempt(label(path), lambda: center(path))
    shifts = np.abs(np.array([v for p, v in found.items() if p in moved]) - target)
    if shifts.size:
        res.lines.append(f"{compound} set to {target:g} ppm; axis moved by median {np.median(shifts):.4f} ppm, "
                         f"max {shifts.max():.4f}")
    stray = [label(p) for p in moved if p not in found]
    if stray:
        res.lines.append(f"{len(stray)} spectra had no {compound} line near the study's and took "
                         f"the study median: {', '.join(stray)}")
    return res


def run_checks(root, settings: PipelineSettings, procno: str = "1", *, force: bool = False,
               progress: Progress = lambda *_: None, only: str | None = None,
               skip: frozenset = frozenset()) -> Result:
    res = Result()
    results = pmap(qc.check, _pick(find_datasets(root, procno), only, skip), progress, "checking")
    res.tally(results)
    flagged = {label(p): f for p, f in results.items() if f and not isinstance(f, Exception)}
    res.lines.append(f"{len(flagged)} flagged" + (":" if flagged else ""))
    res.lines += [f"  {name}: {'; '.join(f)}" for name, f in flagged.items()]
    return res


# Referencing runs before the baseline step, whose water and broad-signal regions are in ppm.
STEPS = (("Fourier transform", run_transform), ("Phase", run_phase), ("Reference", run_reference),
         ("Baseline", run_baseline), ("Check", run_checks))


def run_all(root, settings: PipelineSettings, procno: str = "1", *, force: bool = False,
            progress: Progress = lambda *_: None, only: str | None = None,
            skip: frozenset = frozenset()) -> Result:
    """Run every step in order.

    A spectrum that fails one step is skipped by the later steps, which would
    otherwise work on unfinished data and report the same failure repeatedly.
    """
    res, skip = Result(), frozenset()
    for verb, fn in STEPS:
        r = fn(root, settings, procno, force=force, progress=progress, only=only, skip=skip)
        res.lines += [r.summary(verb)] + [f"  {x}" for x in r.lines]
        res.failed += [(name, f"{verb}: {err}") for name, err in r.failed]
        skip |= {name for name, _ in r.failed}
    if skip:
        res.lines.append(f"left out after failing a step: {', '.join(sorted(skip))}")
    res.done = r.done
    return res
