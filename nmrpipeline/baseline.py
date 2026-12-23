"""Step 4: baseline correction.

Baseline points ("nodes") are found by local flatness, reduced to one median
anchor per block, and joined with PCHIP. Unlike a free spline, PCHIP cannot
overshoot between anchors, which matters across the several ppm of a crowded
spectrum that contain no baseline at all. Each side of a break region is fitted
and leveled separately. Optionally, where there are no nodes for more than
1 ppm, the curve is kept under the data's lower envelope. Two repairs then
handle what node detection cannot see: deep troughs beside tall contaminant
lines, and shallow bowls beside strong peaks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Literal

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import (binary_closing, binary_opening, maximum_filter1d, minimum_filter1d,
                           percentile_filter, uniform_filter1d)

NODE_TRIM_PPM = 0.004
WATER_PPM = (4.70, 0.30)                 # center, width
# Depths and heights in noise SD. They were tuned against a first-difference sigma that
# measured 0.46 of the noise SD, and converted by that factor.
TROUGH = dict(depth=2.7, min_width=0.02, envelope=0.03)
SHOULDER = dict(peak=23.0, core=0.012, span=0.200, depth=1.1, envelope=0.015)
GAP = dict(length=1.0, envelope=1.2, tall=460.0)
FLOOR_SD = 1.4                           # how far a repair may sit below the data's local minimum
OLD_SIGMA = 0.456                        # first-difference sigma / noise SD, for older settings files
BROAD_PPM = (-0.5, 10.0)                 # where intact serum or plasma carries broad signal


@dataclass(frozen=True)
class Region:
    """A ppm range treated specially by the baseline fit.

    `exclude` removes points from the fit and `anchor` forces them in. `break`
    excludes the range and also splits the spectrum there, so each side is
    fitted and leveled separately. That is needed around a contaminant line
    tall enough to lift the baseline on one side only.
    """

    low: float
    high: float
    kind: Literal["exclude", "anchor", "break"] = "exclude"
    note: str = ""

    def __post_init__(self) -> None:
        if self.low > self.high:
            object.__setattr__(self, "low", self.high)
            object.__setattr__(self, "high", self.low)


@dataclass
class BaselineParams:
    # flatness_sd is in noise SD. It was originally 3.2 in first-difference sigma, which
    # underestimates the noise of zero-filled data: that meant 1.5 noise SD on the data it
    # was tuned on, but 0.5 on 4x zero-filled standards, where no pure-noise point passed.
    # At 1.1, signal-free regions of the standards sit a median 0.06 SD from zero (p90 0.18)
    # instead of 0.46 (1.24), and plasma extracts 0.05 (0.19) instead of 0.22 (0.76), with
    # 0.011% of points below -5 SD instead of 0.009%. 1.46 left 0.066% below.
    # Do not shrink node_window_ppm below 0.022 to reach into crowded regions: with only a
    # few points, the top of a broad peak looks flat and the baseline runs over it.
    flatness_sd: float = 1.1
    node_window_ppm: float = 0.022
    fine_knot_ppm: float = 0.25
    edge_trim_ppm: float = 0.30
    water_exclude: bool = True
    repair_troughs: bool = True
    repair_shoulders: bool = True
    envelope_cap: bool = False
    keep_broad: bool = False
    regions: list[Region] = field(default_factory=list)

    def copy(self, **changes) -> "BaselineParams":
        return BaselineParams(**{**asdict(self), "regions": list(self.regions), **changes})

    def to_dict(self) -> dict:
        return {**asdict(self), "regions": [asdict(r) for r in self.regions]}

    @classmethod
    def from_dict(cls, data: dict) -> "BaselineParams":
        data = dict(data)
        # Older settings files give the threshold as node_threshold, in first-difference sigma.
        if "node_threshold" in data and "flatness_sd" not in data:
            data["flatness_sd"] = OLD_SIGMA * float(data["node_threshold"])
        known = {f.name for f in fields(cls)} - {"regions"}
        return cls(**{k: v for k, v in data.items() if k in known},
                   regions=[Region(**r) for r in data.get("regions", [])])


# -- noise -------------------------------------------------------------------

def estimate_sigma(y: np.ndarray, window: int = 256, quantile: float = 0.10,
                   mask: np.ndarray | None = None) -> float:
    """Noise SD from first differences, over the quietest tenth of windows."""
    y = np.asarray(y, dtype=float)
    if mask is not None:
        y = y[np.asarray(mask, dtype=bool)]
    n = y.size
    if n < 8:
        return float(np.std(y)) if n else 0.0
    window = int(np.clip(window, 8, max(8, n // 4)))
    n_windows = n // window
    if n_windows < 2:
        d = np.diff(y)
        return float(1.4826 * np.median(np.abs(d - np.median(d)))) / np.sqrt(2.0) if d.size else 0.0
    diffs = np.diff(y[: n_windows * window].reshape(n_windows, window), axis=1)
    med = np.median(diffs, axis=1, keepdims=True)
    per = 1.4826 * np.median(np.abs(diffs - med), axis=1) / np.sqrt(2.0)
    per = per[np.isfinite(per) & (per > 0)]
    if per.size == 0:
        return float(np.std(np.diff(y)) / np.sqrt(2.0))
    sigma = float(np.quantile(per, quantile))
    return sigma if sigma > 0 else float(per.min())


def noise_sd(y: np.ndarray, mask: np.ndarray | None = None, window: int = 1024) -> float:
    """Noise SD as the robust SD about a local quadratic, over the quietest tenth of blocks.

    First differences (estimate_sigma) take zero-filled, line-broadened noise
    for smoother than it is. They read 0.16 of the true SD on standards and
    0.49 on whole blood; this reads 0.89-1.03 of the SD of signal-free regions
    in every test dataset.
    """
    y = np.asarray(y, dtype=float)
    if mask is not None:
        y = y[np.asarray(mask, dtype=bool)]
    window = int(min(window, max(32, y.size // 4)))
    n = y.size // window
    if n < 1:
        return float(np.std(y))
    blocks = y[: n * window].reshape(n, window)
    v = np.vander(np.arange(window) - window / 2.0, 3)
    coef, *_ = np.linalg.lstsq(v, blocks.T, rcond=None)
    r = blocks - (v @ coef).T
    mad = 1.4826 * np.median(np.abs(r - np.median(r, axis=1, keepdims=True)), axis=1)
    mad = mad[mad > 0]
    return float(np.quantile(mad, 0.10)) if mad.size else float(np.std(y))


def local_scatter(y: np.ndarray, window: int) -> np.ndarray:
    # Rolling SD rather than peak-to-peak range: it reads about 1 sigma on pure noise
    # at any window length, so a threshold in sigma means the same at any resolution.
    y = np.asarray(y, dtype=float)
    window = int(np.clip(window, 3, max(3, y.size)))
    mean = uniform_filter1d(y, size=window, mode="nearest")
    var = np.maximum(uniform_filter1d(y * y, size=window, mode="nearest") - mean * mean, 0.0)
    if window > 1:
        var *= window / (window - 1.0)
    return np.sqrt(var)


# -- nodes and the curve through them ----------------------------------------

def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    edges = np.diff(mask.astype(np.int8))
    starts = list(np.flatnonzero(edges == 1) + 1)
    stops = list(np.flatnonzero(edges == -1) + 1)
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        stops.append(mask.size)
    return list(zip(starts, stops))


def detect_nodes(y: np.ndarray, sigma: float, window: int, threshold: float,
                 allow: np.ndarray, trim: int) -> np.ndarray:
    """Mark the points whose neighborhood is as flat as noise, at any level."""
    if sigma <= 0 or y.size == 0:
        return np.zeros(y.size, dtype=bool)
    min_run = max(4, window // 4)
    nodes = (local_scatter(y, window) < threshold * float(sigma)) & allow
    nodes = binary_opening(nodes, structure=np.ones(min_run, dtype=bool))
    nodes = binary_closing(nodes, structure=np.ones(max(2, min_run // 2), bool)) & allow
    # Peak tails fade into the baseline, so the ends of each run are trimmed.
    if trim > 0 and nodes.any():
        trimmed = nodes.copy()
        for a, b in runs(nodes):
            if b - a <= 2 * trim:
                trimmed[a:b] = False
            else:
                trimmed[a:a + trim] = False
                trimmed[b - trim:b] = False
        if trimmed.sum() >= 16:
            nodes = trimmed
    return nodes


def anchor_curve(y: np.ndarray, nodes: np.ndarray, block: int) -> np.ndarray:
    """PCHIP through one median anchor per ~`block` points of each node run."""
    n, block = y.size, int(max(3, block))
    xs, ys = [], []
    for start, stop in runs(nodes):
        if stop - start < 3:
            continue
        edges = np.linspace(start, stop, max(1, int(round((stop - start) / block))) + 1).astype(int)
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi - lo >= 3:
                xs.append(0.5 * (lo + hi - 1))
                ys.append(float(np.median(y[lo:hi])))
    if not xs:
        return np.zeros(n)
    if len(xs) == 1:
        return np.full(n, ys[0])
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    grid = np.arange(n, dtype=float)
    curve = PchipInterpolator(xs, ys, extrapolate=False)(grid)
    # Flat beyond the outer anchors; extrapolating the local trend was worse at break
    # edges (19.8 against 18.8 sigma peak error).
    curve[: int(np.floor(xs[0])) + 1] = ys[0]
    curve[int(np.ceil(xs[-1])):] = ys[-1]
    bad = np.isnan(curve)
    if bad.any():
        curve[bad] = np.interp(grid[bad], grid[~bad], curve[~bad])
    return curve


# -- the correction ----------------------------------------------------------

def correct(ppm: np.ndarray, y: np.ndarray, params: BaselineParams, water: float = WATER_PPM[0]) -> np.ndarray:
    """Return the baseline to subtract from `y`, whose residual water is at `water` ppm."""
    y = np.asarray(y, dtype=float)
    n = y.size
    step = abs(float(ppm[1] - ppm[0]))

    def pts(width: float) -> int:
        return max(1, int(round(width / step)))

    def inside(lo: float, hi: float) -> np.ndarray:
        lo, hi = min(lo, hi), max(lo, hi)
        return (ppm >= lo) & (ppm <= hi)

    usable = np.ones(n, dtype=bool)
    if params.edge_trim_ppm > 0:
        usable &= ppm >= float(ppm.min()) + params.edge_trim_ppm
        usable &= ppm <= float(ppm.max()) - params.edge_trim_ppm
    regions = list(params.regions)
    if params.water_exclude:
        width = WATER_PPM[1]
        regions.append(Region(water - width / 2.0, water + width / 2.0))
    anchor = np.zeros(n, dtype=bool)
    for r in regions:
        if r.kind == "anchor":
            anchor |= inside(r.low, r.high)
        else:
            usable &= ~inside(r.low, r.high)
    if params.keep_broad:
        usable &= (ppm < BROAD_PPM[0]) | (ppm > BROAD_PPM[1])
    anchor &= usable
    if not usable.any():
        usable = np.ones(n, dtype=bool)

    sigma = noise_sd(y, mask=usable)
    if sigma <= 0:
        sigma = float(np.std(y)) or 1.0

    baseline = np.zeros_like(y)
    covered, found = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    window = pts(params.node_window_ppm)
    for lo, hi in _segments(params, inside, n):
        covered[lo:hi] = True
        ok = usable[lo:hi]
        if not ok.any():
            continue
        seg = y[lo:hi]
        nodes = detect_nodes(seg, sigma, window, params.flatness_sd, ok, pts(NODE_TRIM_PPM))
        nodes = (nodes | anchor[lo:hi]) & ok
        curve = anchor_curve(seg, nodes, pts(params.fine_knot_ppm))
        if nodes.sum() >= 8:
            curve = curve + float(np.median((seg - curve)[nodes]))
        baseline[lo:hi], found[lo:hi] = curve, nodes
    if not covered.all():
        idx = np.arange(n)
        baseline[~covered] = np.interp(idx[~covered], idx[covered], baseline[covered])

    if params.envelope_cap and found.sum() >= 8:
        baseline = _cap_gaps(y, baseline, found, usable, sigma, pts)
    if params.repair_troughs:
        baseline = _repair_troughs(y, baseline, sigma, pts)
    if params.repair_shoulders:
        baseline = _repair_shoulders(y, baseline, sigma, pts, usable)
    return baseline


def _segments(params: BaselineParams, inside, n: int) -> list[tuple[int, int]]:
    """Index ranges fitted on their own, split at every break region."""
    cuts = []
    for r in params.regions:
        if r.kind == "break":
            idx = np.flatnonzero(inside(r.low, r.high))
            if idx.size:
                cuts.append((int(idx[0]), int(idx[-1]) + 1))
    if not cuts:
        return [(0, n)]
    merged: list[tuple[int, int]] = []
    for a, b in sorted(cuts):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    segments, pos = [], 0
    for a, b in merged:
        if a > pos:
            segments.append((pos, a))
        pos = b
    if pos < n:
        segments.append((pos, n))
    return [(a, b) for a, b in segments if b - a >= 16] or [(0, n)]


def _cap_gaps(y: np.ndarray, baseline: np.ndarray, nodes: np.ndarray, usable: np.ndarray,
              sigma: float, pts) -> np.ndarray:
    """Keep the baseline under the data's lower envelope across long node-free stretches.

    Plasma extracts have no baseline from about 0.7 to 4.5 ppm, so PCHIP
    bridges that region from the anchors on either side. Under a residual
    water hump the bridge rises into the signal, 43 sigma too high on
    semi-synthetic test spectra. This cap lowered the median error under signal
    there from 7.5 to 5.0 SD (8.9 to 3.9 on held-out cases). The envelope is a
    smoothed 1.2 ppm rolling minimum, offset by its median distance below the
    curve at the nodes (its bias on noise), and it can only lower the curve.

    Off by default, since well-suppressed extracts do not need it: after
    PCHIP the lowest valleys of their crowded region already sit at -0.4 SD
    (median), and the cap lifts them to +3.7 SD. Dispersive lobes up to 350 SD
    deep beside methanol and lactate mislead the minimum, so points within
    0.05 ppm of lines over 1000 sigma are left out (without that, the valleys
    rose to +6.1 SD). Excluded regions such as water are left out too: the water
    dip pulled the curve 3000 sigma under the sugars in whole blood. Also
    raising the curve up to the envelope fixed a roll peaking inside the gap,
    but removed 3-10 sigma of real signal where lines are crowded.
    """
    w = pts(GAP["envelope"])
    tall = maximum_filter1d((y - baseline > GAP["tall"] * sigma).astype(np.uint8), size=2 * pts(0.05) + 1)
    lowest = minimum_filter1d(np.where(usable & ~tall.astype(bool), y, y.max()), size=w, mode="nearest")
    envelope = uniform_filter1d(lowest, size=w, mode="nearest")
    envelope += float(np.median((baseline - envelope)[nodes]))
    gaps = np.zeros(y.size, dtype=bool)
    for a, b in runs(~nodes & usable):
        if b - a >= pts(GAP["length"]):
            gaps[a:b] = True
    weight = uniform_filter1d(gaps.astype(float), size=pts(0.05), mode="nearest")
    return baseline + weight * np.minimum(envelope - baseline, 0.0)


def _repair_troughs(y: np.ndarray, baseline: np.ndarray, sigma: float, pts) -> np.ndarray:
    """Refit sustained deep dips to the data's lower envelope.

    Inside a dispersive trough beside a tall contaminant line there is no flat
    noise, so there are no nodes and the fit bridges over the trough. A rolling
    low percentile cannot overshoot the way a penalized fit does next to a
    60,000 sigma line. Patches are blended in rather than shifted to meet the
    fit: a shift is unbounded, and near a break it pulled patches hundreds of
    sigma below the data. An envelope wider than 0.03 ppm smoothed over the
    deepest lobes (-126 sigma left).

    The baseline is only ever lowered, and the floor is tapered in with the
    rest. Applying the floor after the blend instead raised the curve into the
    lines beside the trough in 244 of 344 spectra from five studies: by up to
    13,000 SD under sugars in a cell medium (lines 60,000-80,000 SD tall), 1000
    under methanol in plasma extracts, and 400 under creatinine in urine.
    Flatness and negative-point scores did not reveal this; only line heights did.
    """
    if sigma <= 0:
        return baseline
    width = max(5, pts(TROUGH["envelope"]))
    structure = np.ones(max(3, pts(TROUGH["min_width"])), dtype=bool)
    pad = pts(0.03)
    envelope = uniform_filter1d(percentile_filter(y, 10, size=width, mode="nearest"),
                                size=width, mode="nearest")
    floor = minimum_filter1d(y, size=width, mode="nearest") - FLOOR_SD * sigma
    baseline = baseline.copy()
    for _ in range(2):
        level = percentile_filter(y - baseline, 40, size=width, mode="nearest")
        deep = binary_opening(binary_closing(level < -TROUGH["depth"] * sigma, structure), structure)
        if not deep.any():
            break
        for start, stop in runs(deep):
            start, stop = max(0, start - pad), min(y.size, stop + pad)
            if stop - start < 8:
                continue
            span = stop - start
            taper = np.ones(span)
            ramp = max(3, min(span // 4, pts(0.02)))
            edge = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp)))
            taper[:ramp], taper[-ramp:] = edge, edge[::-1]
            target = np.minimum(np.maximum(envelope[start:stop], floor[start:stop]), baseline[start:stop])
            baseline[start:stop] = (1.0 - taper) * baseline[start:stop] + taper * target
    return baseline


def _repair_shoulders(y: np.ndarray, baseline: np.ndarray, sigma: float, pts,
                      usable: np.ndarray) -> np.ndarray:
    """Remove the shallow bowls either side of strong peaks.

    A strong peak's tails pull nearby nodes up, so the curve over-subtracts
    just beyond them, and the result is flat enough to pass as baseline. The
    repair is confined to the peak flanks and never raises the baseline, so no
    peak can lose intensity. A global 2.5 sigma trough threshold instead ran
    the envelope over the peaks.
    """
    if sigma <= 0:
        return baseline
    corrected = y - baseline
    width = max(5, pts(SHOULDER["envelope"]))
    core = max(1, pts(SHOULDER["core"]))
    span = max(core + 1, pts(SHOULDER["span"]))
    tall = corrected > SHOULDER["peak"] * sigma
    if not tall.any():
        return baseline
    peaks = tall & (corrected == maximum_filter1d(corrected, size=max(3, core)))
    if not peaks.any():
        return baseline

    def dilate(mask: np.ndarray, k: int) -> np.ndarray:
        return maximum_filter1d(mask.astype(np.uint8), size=2 * k + 1).astype(bool)

    band = dilate(peaks, span) & ~dilate(peaks, core) & usable
    if not band.any():
        return baseline
    level = percentile_filter(corrected, 40, size=width, mode="nearest")
    deep = binary_opening(band & (level < -SHOULDER["depth"] * sigma), structure=np.ones(width, dtype=bool))
    if not deep.any():
        return baseline
    envelope = uniform_filter1d(percentile_filter(y, 25, size=width, mode="nearest"),
                                size=width, mode="nearest")
    floor = minimum_filter1d(y, size=width, mode="nearest") - FLOOR_SD * sigma
    target = np.minimum(np.maximum(envelope, floor), baseline)
    weight = uniform_filter1d(deep.astype(float), size=max(3, pts(0.008)), mode="constant")
    weight[~band] = 0.0
    return (1.0 - weight) * baseline + weight * target
