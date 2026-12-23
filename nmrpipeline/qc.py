"""Step 5: flag spectra that need a manual look.

The checks measure the finished spectrum rather than trusting each step's own
log, so they also catch errors a step could not detect itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

from .baseline import estimate_sigma
from .bruker import BASELINE_MARKER, PHASE_MARKER, marker, read_real, water_ppm
from .phase import _lines, line_phase

QC_MARKER = "qc.json"
PHASE_LIMIT = 30.0        # degrees off absorption
NEGATIVE_LIMIT = 0.5      # percent of points below -5 SD


def noise(ppm: np.ndarray, y: np.ndarray) -> float:
    """Noise SD of the quieter spectrum edge.

    Not estimate_sigma: first differences underestimate
    zero-filled, line-broadened noise about fourfold (1.9e5 against a true SD
    of 8.2e5 on plasma extracts), which made the -5 SD test flag nearly every
    spectrum. The median absolute deviation also ignores an ERETIC signal
    placed at one edge.
    """
    step = abs(float(ppm[1] - ppm[0]))
    sds = []
    for edge in (ppm > ppm.max() - 1.2, ppm < ppm.min() + 1.2):
        seg = y[edge][int(0.3 / step):] if edge[0] else y[edge][:-int(0.3 / step)]
        seg = seg - uniform_filter1d(seg, size=max(3, int(0.05 / step)), mode="nearest")
        sds.append(1.4826 * float(np.median(np.abs(seg - np.median(seg)))))
    return min(sds) or 1.0


def measure(ppm: np.ndarray, y: np.ndarray, reference_ppm: float = 0.0, lines: bool = True,
            water: float = 4.70) -> dict:
    """Whether a spectrum is inverted, the phase error of its resolved lines and
    of its reference line, and the percentage of its points below -5 SD.

    The line figure is the median |phase| of the clean resolved lines, so a
    first-order error, which tilts lines in both directions, does not average
    out. On broad serum or plasma signal (`lines` False) line fits mistake
    background for phase, so only the reference line is used. A reference line
    more than 90 degrees off has negative absorption, which the fit rejects, so
    it is fitted inverted instead.
    """
    sd = noise(ppm, y)
    big = np.abs(y) > 20.0 * sd
    # The reference line is checked separately below, so it is kept out of the metabolite lines.
    fits = [line_phase(y, ppm, x) for x in _lines(y, ppm, float(estimate_sigma(y) or 1.0))
            if abs(x - reference_ppm) >= 0.25] if lines else []
    degrees = [abs(d) for d, q in fits if np.isfinite(d) and q <= 0.05]
    d, q = line_phase(y, ppm, reference_ppm)
    if not np.isfinite(d):
        d, q = line_phase(-y, ppm, reference_ppm)
        d = 180.0 - abs(d)
    inside = (ppm > ppm.min() + 0.3) & (ppm < ppm.max() - 0.3) & (np.abs(ppm - water) > 0.3)
    return {"inverted": bool(big.any() and y[big].sum() < 0),
            "lines": len(degrees), "lines_phase": float(np.median(degrees)) if len(degrees) >= 3 else None,
            "reference_phase": abs(float(d)) if np.isfinite(d) and q <= 0.05 else None,
            "negative_pct": float(100.0 * np.mean(y[inside] < -5.0 * sd))}


def flags(m: dict) -> list[str]:
    out = []
    if m["inverted"]:
        out.append("inverted")
    elif (m["lines_phase"] or 0.0) > PHASE_LIMIT:
        out.append(f"lines {m['lines_phase']:.0f} deg from absorption (median of {m['lines']})")
    elif (m["reference_phase"] or 0.0) > PHASE_LIMIT:
        out.append(f"reference line {m['reference_phase']:.0f} deg from absorption")
    if m["negative_pct"] > NEGATIVE_LIMIT:
        out.append(f"{m['negative_pct']:.1f}% of points below -5 SD")
    return out


def check(path: Path) -> list[str]:
    """Flag one procno, saving the flags to its qc.json."""
    ref = marker(path, PHASE_MARKER).get("reference") or {}
    broad = (marker(path, BASELINE_MARKER).get("params") or {}).get("keep_broad", False)
    m = measure(*read_real(path), ref.get("ppm", 0.0), not broad, water_ppm(path))
    found = flags(m)
    if ref and not ref.get("measured", True):
        found.append(f"no {ref.get('compound', 'reference')} line found; took the study median")
    marker(path, QC_MARKER, {**m, "flags": found})
    return found
