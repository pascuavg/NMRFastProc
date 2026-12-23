"""Step 3: set the ppm axis from a reference line (TSP at 0 ppm by default).

Like TopSpin's sref, only SF and OFFSET change; intensities are untouched.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, peak_widths

SEARCH_PPM = 0.5
# Free TSP is about 2 Hz wide, but about 12 Hz when bound to serum protein. With an
# 8 Hz limit, all 116 spectra of an intact serum study locked onto a noise spike
# 0.47 ppm away. 20 Hz still excludes the broad hump near 0.43 ppm (no
# misassignments in 361 red blood cell and medium spectra).
MAX_WIDTH_HZ = 20.0
MIN_SNR = 3.0         # 90 uM TSP is 4-20 sigma; the width limit keeps this low threshold safe
STRAY_PPM = 0.02      # further than this from the study median, it is not the reference
TSP_SNR, SATELLITE_HZ, SATELLITE_RATIO = 8.0, 70.0, 1.5   # see find_tsp

# Shift (ppm) and doublet splitting (Hz; 0 for a singlet). In intact serum and
# plasma TSP binds protein, which shifts and broadens it, so glucose H1 alpha is
# the usual reference there.
COMPOUNDS = {
    "TSP/DSS": (0.0, 0.0),
    "glucose H1 alpha": (5.233, 3.8),
    "formate": (8.452, 0.0),
    "maleic acid": (6.006, 0.0),
}


def rolling_baseline(y: np.ndarray, window: int, quantile: float = 0.12) -> np.ndarray:
    """A rough baseline: low quantiles of fixed blocks, linearly interpolated."""
    n = len(y)
    if window < 4 or n < 4 * window:
        return np.full(n, float(np.quantile(y, quantile)))
    edges = np.arange(0, n + window, window)
    edges[-1] = n
    centers, levels = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            centers.append(0.5 * (a + b - 1))
            levels.append(float(np.quantile(y[a:b], quantile)))
    if len(centers) < 2:
        return np.full(n, float(np.quantile(y, quantile)))
    return np.interp(np.arange(n, dtype=float), np.asarray(centers), np.asarray(levels))


def _apex(seg: np.ndarray, seg_ppm: np.ndarray, j: int) -> float:
    pos = float(seg_ppm[j])
    if 0 < j < len(seg) - 1:
        a, b, c = float(seg[j - 1]), float(seg[j]), float(seg[j + 1])
        denom = a - 2.0 * b + c
        if denom != 0 and abs(0.5 * (a - c) / denom) <= 1.0:
            pos += 0.5 * (a - c) / denom * (seg_ppm[1] - seg_ppm[0])
    return pos


def _sharp_peaks(ppm: np.ndarray, y: np.ndarray, sf: float, shift: float):
    """Return (segment, segment ppm, sharp peak indices, {index: prominence}) near `shift`, or None.

    The baseline roll is removed first. This step runs before baseline
    correction, and the roll would otherwise inflate the noise estimate enough
    to hide a TSP line of 16 sigma. Blocks of 0.5% of the spectrum follow a
    steep offset while staying about twenty TSP linewidths wide.
    """
    y = y - rolling_baseline(y, max(16, int(0.005 * len(y))))
    window = np.abs(ppm - shift) <= SEARCH_PPM
    if window.sum() < 16:
        return None
    quiet = ppm > (ppm.max() - 0.9)
    sigma = float(np.std(y[quiet])) if quiet.sum() > 32 else float(np.std(y[window]))
    if not np.isfinite(sigma) or sigma <= 0:
        return None
    seg, seg_ppm = y[window], ppm[window]
    idx, props = find_peaks(seg, height=MIN_SNR * sigma, prominence=MIN_SNR * sigma / 2.0)
    if idx.size == 0:
        return None
    hz = abs(seg_ppm[0] - seg_ppm[1]) * (sf or 1.0) if len(seg_ppm) > 1 else 1.0
    sharp = peak_widths(seg, idx, rel_height=0.5)[0] * hz <= MAX_WIDTH_HZ
    if not sharp.any():
        return None
    return seg, seg_ppm, idx[sharp], dict(zip(idx[sharp], props["prominences"][sharp]))


def find_tsp(ppm: np.ndarray, y: np.ndarray, sf: float, shift: float = 0.0) -> float | None:
    """Observed shift of TSP or DSS: the rightmost sharp peak near `shift`, or None.

    In biofluids nothing
    lies upfield of the TSP/DSS methyl line except its own 13C satellites (60 Hz
    away, 0.5% of its height) and, in some red blood cell medium samples, a
    broad bump 60 Hz upfield, usually under a third of its height (at most
    60%). A peak with a neighbor at least 1.5 times taller within 70 Hz to its
    left is therefore skipped. In ppm the satellites sit 0.075 away at 800 MHz
    but 0.12 at 500 MHz. Choosing the tallest line instead referenced every
    medium spectrum to a sharp impurity 0.170 ppm downfield of TSP.

    Peak heights are compared with the search window's own MAD. Against the
    noise at the spectrum edge, a 3 sigma threshold let noise near -0.45 ppm win
    in most spectra. Against the MAD, noise peaks reach about 6 while TSP lines
    are almost always well above the threshold of 8 (the weakest but one in a
    medium study read 27). A spectrum whose TSP falls below it gets the study
    median instead.
    """
    found = _sharp_peaks(ppm, y, sf, shift)
    if found is None:
        return None
    seg, seg_ppm, narrow, _ = found
    noise = 1.4826 * float(np.median(np.abs(seg - np.median(seg))))
    narrow = narrow[seg[narrow] >= TSP_SNR * noise]
    near_ppm = SATELLITE_HZ / (sf or 1.0)
    for i in narrow[np.argsort(seg_ppm[narrow])]:
        near = [j for j in narrow if 0.0 < seg_ppm[j] - seg_ppm[i] <= near_ppm]
        if not any(seg[j] >= SATELLITE_RATIO * seg[i] for j in near):
            return _apex(seg, seg_ppm, int(i))
    return None


def find_reference(ppm: np.ndarray, y: np.ndarray, sf: float, shift: float = 0.0,
                   split_hz: float = 0.0) -> float | None:
    """Return the observed shift of another reference compound (a doublet's center), or None.

    A singlet is the tallest sharp line. A doublet is the most prominent pair of
    similar height `split_hz` +/- 1 Hz apart. Each apex is refined with a
    parabola. Pairs are ranked by prominence rather than height: by height, two
    spikes on the residual water 0.44 ppm below glucose were chosen in 4 of 20
    serum and 6 of 35 whole-blood spectra; by prominence, in 2 of each.
    """
    found = _sharp_peaks(ppm, y, sf, shift)
    if found is None:
        return None
    seg, seg_ppm, narrow, prominence = found
    hz = abs(seg_ppm[0] - seg_ppm[1]) * (sf or 1.0) if len(seg_ppm) > 1 else 1.0
    if not split_hz:
        return _apex(seg, seg_ppm, int(narrow[int(np.argmax(seg[narrow]))]))
    pairs = [(min(prominence[i], prominence[j]), i, j) for i in narrow for j in narrow
             if i < j and abs((j - i) * hz - split_hz) <= 1.0 and 0.5 <= seg[i] / seg[j] <= 2.0]
    if not pairs:
        return None
    _, i, j = max(pairs)
    return 0.5 * (_apex(seg, seg_ppm, int(i)) + _apex(seg, seg_ppm, int(j)))


def corrected_axis(sf: float, offset: float, observed: float, target: float = 0.0) -> tuple[float, float]:
    """Return (SF, OFFSET) that put `observed` at `target` ppm, keeping the leftmost point's frequency."""
    new_sf = sf * (1e6 + observed) / (1e6 + target)
    new_offset = (sf * 1e6 + offset * sf - new_sf * 1e6) / new_sf
    return new_sf, new_offset
