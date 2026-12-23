"""Step 2: phase correction.

The zero-order phase uses ACME (Chen et al., J. Magn. Reson. 158, 164 (2002)):
the entropy of the absolute derivative plus a penalty on negative intensity,
minimized by a coarse grid search and Nelder-Mead refinement of the best few
minima. Fitting lineshapes to individual peaks was tried on 239 hand-phased
blood spectra and failed: peaks overlap, crowd between 3 and 4.2 ppm, and the
fit was 60-170 degrees off at the spectrum edges.

The first-order phase is shared by the whole study and is taken from the phases
of isolated lines when there are enough of them (`line_phases`). ACME's own P1
depends on its background removal and leaves every tall line visibly tilted,
which is the first thing a person phasing by hand notices.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from scipy.signal import find_peaks, peak_widths

from .baseline import noise_sd
from .bruker import Phase, Spectrum, carrier_ppm, load, own_baseline
from .parallel import label, pmap

_TINY = 1e-12
P1_LIMIT = 220.0      # first-order search half-range, degrees
SURVEY = 24           # spectra sampled when the first-order phase falls back to ACME
LINE_HEIGHT = 100.0   # noise SD a line must reach to set the first-order phase
MULTIPLET_HZ = 16.0   # magnitude peaks closer than this are one multiplet


@dataclass(frozen=True)
class Regions:
    """ppm ranges the phase criterion may use (`include`) and must ignore (`exclude`)."""

    include: tuple = ()
    exclude: tuple = ()
    edge_fraction: float = 0.02

    def mask(self, ppm: np.ndarray) -> np.ndarray:
        keep = np.zeros(ppm.shape, dtype=bool) if self.include else np.ones(ppm.shape, dtype=bool)
        for lo, hi in self.include:
            keep |= (ppm >= min(lo, hi)) & (ppm <= max(lo, hi))
        for lo, hi in self.exclude:
            keep &= ~((ppm >= min(lo, hi)) & (ppm <= max(lo, hi)))
        n = len(ppm)
        cut = int(round(self.edge_fraction * n))

        def trim(k):
            if cut > 0:
                k[:cut] = False
                k[-cut:] = False
            return k

        keep = trim(keep)
        return keep if keep.sum() >= max(64, n // 100) else trim(np.ones(ppm.shape, dtype=bool))


PRESETS = {
    "blood-rbc": Regions(include=((0.2, 9.6),), exclude=((4.35, 5.15),)),
    "blood-plasma": Regions(include=((0.2, 9.6),), exclude=((4.40, 5.25), (5.50, 6.20))),
    "blood-whole": Regions(include=((0.2, 9.6),), exclude=((4.35, 5.20),)),
    "aqueous": Regions(include=((0.2, 9.8),), exclude=((4.50, 5.05),)),
    "full": Regions(),
}


def adapt_water(spec: Spectrum, regions: Regions, max_half: float = 1.3,
                min_half: float = 0.20, relative_floor: float = 0.6) -> Regions:
    """Widen the water exclusion in `regions` until the residual's tail has decayed.

    A fixed 0.4 ppm exclusion is not enough: with a water residual 25 times the
    metabolite height, the phase error went from about 2 degrees to over 100.

    The threshold comes from the tallest ordinary peaks across the whole usable
    range. Measured only far from water, it missed the sugar region and let the
    exclusion grow to 2.6 ppm; that is also why the search stops at the first
    sustained drop below it, not the last. Narrowing an exclusion cost a
    consistent couple of degrees, so it is only ever widened, and not at all if
    that would remove more than a third of the spectrum.
    """
    # The water sits at the transmitter, which is SFO1 alone. Adding O1 as well puts it near
    # 9.5 ppm; a fixed 4.70 is 0.13 ppm off the water in some datasets.
    center = carrier_ppm(spec.acqus, spec.sf)
    mag = np.abs(spec.raw)
    n = spec.size
    base = regions.mask(spec.ppm)
    outside = base & (np.abs(spec.ppm - center) > min_half)
    if outside.sum() < 64:
        return regions
    reference = float(np.quantile(mag[outside], 0.9999))
    if reference <= 0:
        return regions
    floor = relative_floor * reference
    center_idx = int(np.clip(np.abs(spec.ppm - center).argmin(), 0, n - 1))
    per_point = abs(spec.ppm[0] - spec.ppm[1]) or 1e-9
    max_pts, min_pts = int(max_half / per_point), max(1, int(min_half / per_point))
    settle = max(4, int(0.02 / per_point))

    def reach(direction: int) -> int:
        below = 0
        for step in range(1, max_pts + 1):
            j = center_idx + direction * step
            if not (0 <= j < n):
                break
            below = 0 if mag[j] > floor else below + 1
            if below >= settle:
                return step - below
        return max_pts

    half = min(max(reach(+1), reach(-1), min_pts) * per_point, max_half)
    for lo, hi in regions.exclude:
        if lo < center < hi:
            half = max(half, (hi - lo) / 2.0)
    keep = tuple(r for r in regions.exclude if not (r[0] < center < r[1]))
    widened = replace(regions, exclude=keep + ((center - half, center + half),))
    return regions if widened.mask(spec.ppm).sum() < 0.65 * base.sum() else widened


class _Scorer:
    """ACME's criterion, with everything that does not depend on phase precomputed.

    The background is removed with a running mean, not a lower envelope. An
    envelope follows the negative lobes the penalty depends on, and it raised
    the median error on 239 reference spectra from 2.0 to 7.1 degrees.
    """

    def __init__(self, spec: Spectrum, mask: np.ndarray, gamma: float, decimate: int = 1):
        n = spec.size
        raw, x = spec.raw, np.arange(n, dtype=float) / n
        # Blocks are summed, not sampled, so lines broaden instead of being skipped.
        if decimate > 1:
            m = (n // decimate) * decimate
            raw = raw[:m].reshape(-1, decimate).sum(axis=1)
            x = x[:m].reshape(-1, decimate).mean(axis=1)
            keep = mask[:m].reshape(-1, decimate).mean(axis=1) > 0.5
        else:
            keep = mask.copy()
        self.re, self.im = np.ascontiguousarray(raw.real), np.ascontiguousarray(raw.imag)
        self.x, self.keep, self.gamma = x, keep, gamma
        # The derivative is masked, not the data cut: a cut makes the water gap one huge edge.
        self.pair = keep[:-1] & keep[1:]
        self.width = int(max(3, round(0.06 * len(raw))))
        self._log_norm = np.log(max(int(self.pair.sum()), 2))

    def real(self, p0: float, p1: float) -> np.ndarray:
        theta = np.deg2rad(p0 + p1 * self.x)
        y = self.re * np.cos(theta) - self.im * np.sin(theta)
        return y - uniform_filter1d(y, size=self.width, mode="nearest")

    def score(self, p0: float, p1: float) -> float:
        y = self.real(p0, p1)
        d = np.abs(np.diff(y))[self.pair]
        total = d.sum()
        if total <= _TINY:
            return 1e6
        h = d / total
        entropy = -float(np.sum(h * np.log(h + _TINY))) / self._log_norm
        ym = y[self.keep]
        power = float(np.dot(ym, ym))
        if power <= _TINY:
            return 1e6
        neg = np.minimum(ym, 0.0)
        return entropy + self.gamma * (float(np.dot(neg, neg)) / power)


def _refine(scorer: _Scorer, start: Phase, p0_only: bool) -> tuple[Phase, float]:
    """Nelder-Mead from `start`; gives the phase and its score.

    P1 stays inside the search range. Beyond it, a ramp that wraps several
    times scrambles lineshapes into noise, and noise can outscore the right
    answer.
    """
    opts = {"xatol": 1e-3, "fatol": 1e-11, "maxiter": 900}
    if p0_only:
        res = minimize(lambda v: scorer.score(float(v[0]), start.p1), [start.p0], method="Nelder-Mead",
                       options=opts, bounds=[(start.p0 - 360.0, start.p0 + 360.0)])
        return Phase(float(res.x[0]), start.p1), float(res.fun)
    res = minimize(lambda v: scorer.score(float(v[0]), float(v[1])), [start.p0, start.p1],
                   method="Nelder-Mead", options=opts,
                   bounds=[(start.p0 - 360.0, start.p0 + 360.0), (-P1_LIMIT, P1_LIMIT)])
    return Phase(float(res.x[0]), float(res.x[1])), float(res.fun)


def autophase(spec: Spectrum, regions: Regions, gamma: float = 6.0, p1: float | None = None) -> Phase:
    """Absolute PHC0/PHC1 for one spectrum. With `p1` given, only PHC0 is searched."""
    mask = adapt_water(spec, regions).mask(spec.ppm)
    coarse, fine = _Scorer(spec, mask, gamma, decimate=4), _Scorer(spec, mask, gamma)
    if p1 is not None:
        scan = sorted((coarse.score(float(p0), p1), float(p0)) for p0 in np.arange(0.0, 360.0, 6.0))
        starts = [Phase(p0, p1) for _, p0 in scan[:2]]
    else:
        p0s, p1s = np.arange(0.0, 360.0, 6.0), np.arange(-P1_LIMIT, P1_LIMIT + 1e-9, 10.0)
        grid = np.array([[coarse.score(float(a), float(b)) for a in p0s] for b in p1s])
        starts = []
        for f in np.argsort(grid, axis=None):
            i, j = np.unravel_index(f, grid.shape)
            a, b = float(p0s[j]), float(p1s[i])
            if any(abs((a - q.p0 + 180.0) % 360.0 - 180.0) < 25.0 and abs(b - q.p1) < 40.0 for q in starts):
                continue
            starts.append(Phase(a, b))
            if len(starts) >= 5:
                break
    best, best_score = Phase(), np.inf
    for start in starts:
        cand, _ = _refine(coarse, start, p1 is not None)
        cand, val = _refine(fine, cand, p1 is not None)
        if val < best_score:
            best, best_score = cand, val
    # Entropy cannot detect a 180 degree flip, and the negative penalty can be outweighed.
    # In a standard with a large water residual and few small lines, the water tail outside
    # the exclusion carried most of the power, and the penalty preferred every line inverted
    # (score 1.7 against 6.0 upright). So orientation is decided from the narrow lines only:
    # the tallest 0.1% of excursions from a 0.02 ppm running mean, negative against
    # positive. A flip is exactly 180 degrees and is not refined again, since refinement
    # would drift back toward what the penalty preferred. Correctly phased spectra in six
    # studies give ratios of 0.37-0.46 (median per study) and at most 0.88; the inverted
    # standard gave 1.93, and 0.52 once flipped; pure noise gives about 1.
    # Two simpler tests failed. The plain sum is zero over the whole spectrum by
    # construction and called correctly phased spectra inverted in all 82 standards and
    # 40 urines. The tallest 0.5% of points picked up the water tail.
    y = fine.real(best.p0, best.p1)
    narrow = max(3, int(round(0.02 / abs(spec.ppm[1] - spec.ppm[0]))))
    d = np.sort((y - uniform_filter1d(y, size=narrow, mode="nearest"))[fine.keep])
    k = max(10, d.size // 1000)
    if -d[:k].sum() > 1.5 * d[-k:].sum():
        best = Phase(best.p0 + 180.0, best.p1)
    return best.near(spec.origin.p0)


# -- the check's line measure -------------------------------------------------

def line_phase(y: np.ndarray, ppm: np.ndarray, center: float, half: float = 0.05) -> tuple[float, float]:
    """Phase of the line at `center` in degrees, and the fit residual relative to its height.

    Absorption and dispersion Lorentzians are fitted on a cubic background,
    using the real channel only. The cubic matters: dispersion is odd, so with a
    linear background any odd curvature under the line is read as phase. 1i is
    not usable because the dispersive tail of the residual water dominates it
    and every apex reads near +/-90 degrees. The residual separates single
    lines from multiplets, whose asymmetry would otherwise be read as phase.

    The fit is centered on the apex sample, which a phase error shifts from the
    true line center by w*tan(phase/2). On synthetic Lorentzians (0.8-3 Hz at
    800 MHz) this reads 30 degrees as 20-22 and a correctly phased line as 1-3:
    unbiased at zero, but about a third low for a pure phase error. Also fitting
    the center recovered 30.0 and 0.0 on synthetic lines, but was unstable on
    real ones (widths below one point, amplitudes of 1e10 passing the residual
    test). With bounds, it changed per-dataset medians by at most 1.5 degrees,
    so the simpler fit was kept.
    """
    m = np.abs(ppm - center) <= half
    x, seg = ppm[m], y[m]
    if x.size < 20:
        return float("nan"), float("inf")
    d = x - float(x[int(np.argmax(seg))])
    base = [d ** k for k in range(4)]
    best = None
    for w in np.linspace(0.0008, 0.020, 45):
        M = np.column_stack([w * w / (w * w + d * d), w * d / (w * w + d * d)] + base)
        coef, *_ = np.linalg.lstsq(M, seg, rcond=None)
        resid = float(np.sum((M @ coef - seg) ** 2))
        if best is None or resid < best[0]:
            best = (resid, coef)
    resid, coef = best
    a, b = float(coef[0]), float(coef[1])
    if a <= 0:
        return float("nan"), float("inf")
    return float(np.degrees(np.arctan2(b, a))), float(np.sqrt(resid / seg.size)) / max(float(np.hypot(a, b)), 1e-9)


def _lines(y: np.ndarray, ppm: np.ndarray, sigma: float, limit: int = 60) -> list[float]:
    """ppm of the tall, narrow, well-separated lines away from water and the edges, tallest first."""
    step = abs(float(ppm[1] - ppm[0]))
    idx, _ = find_peaks(y, height=40.0 * sigma, distance=max(1, int(0.03 / step)))
    if idx.size == 0:
        return []
    # Widths in Hz at a nominal 600 MHz; the limit only needs to separate lines from multiplets.
    widths = peak_widths(y, idx, rel_height=0.5)[0] * step * 600.0
    keep = [(float(y[j]), float(ppm[j])) for j, w in zip(idx, widths)
            if not 4.3 <= ppm[j] <= 5.3 and ppm.min() + 0.4 < ppm[j] < ppm.max() - 0.4 and w <= 12.0]
    return [x for _, x in sorted(keep, reverse=True)[:limit]]


# -- the first-order phase, from isolated lines --------------------------------

def _at(y: np.ndarray, pos: np.ndarray) -> np.ndarray:
    i = np.floor(pos).astype(int)
    f = pos - i
    return y[i] * (1.0 - f) + y[i + 1] * f


def line_phases(spec: Spectrum, mask: np.ndarray) -> list[tuple[float, float, float]]:
    """Read each isolated line's phase straight off the unphased spectrum, with no search.

    Gives (index / n, phase in degrees, height in noise SD) per line or
    multiplet, the phase being the absolute PHC that puts it in absorption. A line's
    magnitude is independent of phase and symmetric about its center, which
    locates the center. Summed over a window symmetric about that center, the
    dispersion cancels and the argument of the sum is the line's phase.
    Subtracting the mean of the two window edges removes the local background
    (the water tail, neighboring lines, baseline roll); without it the water
    tail dominates.

    A line is kept only if its magnitude is symmetric and a window half as wide
    gives the same phase within 1 degree; a neighbor or a curved background
    affects the two windows differently. On 65 hand-phased plasma extracts the
    91 lines kept were a median 1.0 degree from the manual phase (89% within
    5); without the second window 909 lines passed, at a median of 30. Lines
    below 0.5 ppm are excluded: TSP and DSS bind protein and can differ from all
    other lines (by a median 10 degrees in one cell medium).

    A line must also be at least twice as tall as its window edges. A clean
    line's edges are about 0.09 of its height (its own dispersion at ten
    linewidths). A line on a background nearly its own height passes both tests
    above but still measures that background. In a red blood cell medium, every
    line except lactate sat on such a background (a protein and sugar envelope
    at 2.1-4.1 ppm, an aromatic hump at 6.9-7.5 ppm), and together they set the
    study P1 to +3.4 against a manual median of -29. Lines with edges above half
    their height were a median 8-26 degrees from manual phases; below it,
    0.4-1.0 degrees in all four hand-phased datasets. Thresholds of 0.3 or 0.7
    give nearly the same P1.
    """
    z, n = spec.raw, spec.size
    mag = np.abs(z)
    sd = noise_sd(z.real)
    idx, _ = find_peaks(mag, prominence=20.0 * sd)
    idx = idx[mask[idx] & (spec.ppm[idx] > 0.5)]
    if idx.size == 0:
        return []
    hw = peak_widths(mag, idx, rel_height=0.5)[0] / 2.0
    out = []
    for g in np.split(np.arange(idx.size), np.nonzero(np.diff(idx) * spec.sw_p / n > MULTIPLET_HZ)[0] + 1):
        top = float(mag[idx[g]].max())
        if top < LINE_HEIGHT * sd:
            continue
        half, w = (idx[g[-1]] - idx[g[0]]) / 2.0, float(np.median(hw[g]))
        mid, reach = (idx[g[-1]] + idx[g[0]]) / 2.0, half + 10.0 * w
        if mid - reach < 3 or mid + reach > n - 4:
            continue
        d = np.arange(0.0, reach, 0.25)

        def asymmetry(c: float) -> float:
            a, b = _at(mag, c + d), _at(mag, c - d)
            return float(np.abs(a - b).sum() / (a + b).sum())

        mismatch, c = min((asymmetry(c), c) for c in mid + np.linspace(-1.5, 1.5, 61))
        if mismatch > 0.1:
            continue
        rim = c + np.array([-reach, reach])
        if np.abs(_at(z.real, rim) + 1j * _at(z.imag, rim)).mean() > 0.5 * top:
            continue

        def phase(r: float) -> float:
            at = c + np.arange(-r, r + 1e-9, 0.25)
            zz = _at(z.real, at) + 1j * _at(z.imag, at)
            return -float(np.degrees(np.angle(np.sum(zz - 0.5 * (zz[0] + zz[-1])))))

        p = phase(reach)
        if abs((p - phase(half + 5.0 * w) + 180.0) % 360.0 - 180.0) <= 1.0:
            out.append((c / n, p, top / sd))
    return out


def study_p1(found: list[list[tuple[float, float, float]]]) -> tuple[float | None, int]:
    """Fit the study's first-order phase to the line phases of every spectrum; gives (P1 or None, spectra used).

    One straight line is fitted through all line phases, with a separate
    intercept per spectrum and each line weighted by its height, the way a
    person phasing by hand watches the tall lines. A spectrum contributes if
    its lines span a tenth of the spectral width, but a result is returned only
    if at least four spectra span a fifth. Whole-blood extracts, for example,
    have only lactate and a 3.27 ppm singlet, 13% of the width apart, and their
    2 degree difference would have set P1 35 degrees away from ACME's. On 65
    hand-phased plasma extracts exactly four spectra qualify, giving -32.7
    against -32.6 by hand; requiring five fell back to ACME's -42.
    """
    num = den = 0.0
    used = wide = 0
    for lines in found:
        if len(lines) < 2:
            continue
        x, p, w = (np.array(v) for v in zip(*lines))
        if np.ptp(x) < 0.1:
            continue
        p = p[w.argmax()] + (p - p[w.argmax()] + 180.0) % 360.0 - 180.0
        x, p = x - np.average(x, weights=w), p - np.average(p, weights=w)
        num, den = num + float(np.sum(w * x * p)), den + float(np.sum(w * x * x))
        used, wide = used + 1, wide + (np.ptp(x) >= 0.2)
    return (num / den if wide >= 4 else None), used


# -- a whole study -----------------------------------------------------------

def _given(path: Path) -> Spectrum:
    """The spectrum as the phase step first saw it, with this program's baseline added back in memory.

    The baseline step changes 1r only, so after it 1r and 1i no longer match.
    Rephasing one spectrum of a finished study gave P1 -32.6 that way, against
    -32.0 on the freshly transformed study; with baselines restored, -31.974 in
    both cases. A 1r modified since (for example in TopSpin) is used as it is.
    """
    spec = load(path)
    try:
        b = own_baseline(path)
    except ValueError:
        b = None
    if b is not None:
        spec.raw = spec.raw + b / 2.0 ** spec.nc_proc * np.conj(spec.origin.vector(spec.size))
    return spec


def _measure(path: Path, regions: Regions) -> tuple[str, list]:
    spec = _given(path)
    return spec.setup, line_phases(spec, adapt_water(spec, regions).mask(spec.ppm))


def _survey(path: Path, regions: Regions, gamma: float) -> tuple[str, float]:
    spec = _given(path)
    return spec.setup, autophase(spec, regions, gamma).p1


def _phase(path: Path, regions: Regions, gamma: float, locked: dict) -> Phase:
    spec = load(path)
    return autophase(spec, regions, gamma, locked.get(spec.setup))


def phase_study(paths: list[Path], preset: str, strategy: str, gamma: float, progress=lambda *_: None,
                study: list[Path] | None = None) -> tuple[dict, list[str], list]:
    """Phase `paths`. Return ({path: Phase}, report lines, [(name, error)]).

    The first-order phase is determined from `study` (all of `paths` if not
    given), so a spectrum phased on its own gets the same P1 a full run would.

    With "consensus", the first-order phase is set once per acquisition setup,
    since it depends on the pulse program and probe rather than the sample, and
    each spectrum's zero-order phase is then optimized with it held fixed. The
    setup's P1 comes from its isolated lines, or, where too few spectra have
    them, from the median of ACME's P1 over an evenly spaced sample of spectra.

    On 65 hand-phased plasma extracts ACME's P1 was -42 against -33 by hand,
    and it depended on ACME's background removal: running means 0.72, 0.24 and
    0.06 ppm wide gave -42, -30 and -23. Every tall line was then tilted (worst
    error over 0.5-9.5 ppm: median 6.2 degrees, at most 22). ACME's P0 with the
    manual P1 was within 1.2 degrees of the manual phase (median), about as
    close as two people phasing the same spectra (1.6). Re-centering P0 on
    resolved lines made that worse at every P1 tried (1.2 to 3.5 degrees).

    P1 from isolated lines came to -32.7 (manual -32.6) on the plasma extracts
    and -59.2 (-58.6) on 82 standards, a median 1.2 and 0.8 degrees from manual
    phasing, 9 and 20 at worst (the worst case had lines distorted by poor
    shimming). On 239 hand-phased red blood cell spectra the RMS difference fell
    from 1.9 to 1.1 degrees and the worst case from 30 to 8. A sample type with
    no line clear of background except lactate falls back to ACME's median P1,
    which in one such study matched the manual phases as well as their own
    median P1 did (7.13 against 7.06 degrees worst-case median error).
    """
    regions = PRESETS.get(preset, PRESETS["blood-rbc"])
    notes, locked = [], {}
    if strategy == "consensus":
        setup_of, found = {}, {}
        for path, out in pmap(partial(_measure, regions=regions), study or paths, progress, "measuring lines").items():
            if not isinstance(out, Exception):
                setup_of[path] = out[0]
                found.setdefault(out[0], []).append(out[1])
        for setup, lines in found.items():
            p1, used = study_p1(lines)
            if p1 is not None:
                locked[setup] = p1
                notes.append(f"first-order phase {p1:+.1f} deg from the isolated lines of {used} spectra")
        rest = [p for p in study or paths if setup_of.get(p) not in locked]
        survey = rest if SURVEY >= len(rest) else [
            rest[i] for i in sorted(set(np.linspace(0, len(rest) - 1, SURVEY).round().astype(int).tolist()))]
        pool: dict[str, list[float]] = {}
        for out in pmap(partial(_survey, regions=regions, gamma=gamma), survey, progress, "surveying").values():
            if not isinstance(out, Exception):
                pool.setdefault(out[0], []).append(out[1])
        for setup, values in pool.items():
            v = np.asarray([x for x in values if np.isfinite(x)])
            if v.size >= 3:
                locked[setup] = float(np.median(v))
                notes.append(f"first-order phase {locked[setup]:+.1f} deg across {v.size} spectra "
                             f"(too few isolated lines; entropy optimum)")

    results = pmap(partial(_phase, regions=regions, gamma=gamma, locked=locked), paths, progress, "phasing")
    phases = {p: out for p, out in results.items() if not isinstance(out, Exception)}
    failed = [(label(p), f"{type(out).__name__}: {out}") for p, out in results.items() if isinstance(out, Exception)]
    return phases, notes, failed
