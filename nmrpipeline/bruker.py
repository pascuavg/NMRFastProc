"""Reading and writing Bruker data: parameter files, spectra and procnos."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PHASE_MARKER = "phase_correction.json"
BASELINE_MARKER = "baseline_correction.json"
TRANSFORM_MARKER = "transform.json"

_PARAM = re.compile(r"^##\$?([A-Za-z0-9_]+)= *(.*)$")


# -- parameter files ---------------------------------------------------------

def _coerce(val: str) -> Any:
    val = val.strip()
    if val.startswith("<") and val.endswith(">"):
        return val[1:-1]
    for kind in (int, float):
        try:
            return kind(val)
        except ValueError:
            pass
    return val


def read_jcamp(path: Path) -> dict[str, Any]:
    """Return an acqus or procs file as a dict; array parameters become lists."""
    lines = Path(path).read_text(encoding="latin-1", errors="replace").splitlines()
    out: dict[str, Any] = {}
    i = 0
    while i < len(lines):
        m = _PARAM.match(lines[i])
        i += 1
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip()
        if val.startswith("(") and ".." in val:
            values: list[str] = []
            while i < len(lines) and not lines[i].startswith("##"):
                values.extend(lines[i].split())
                i += 1
            out[key] = [_coerce(v) for v in values]
        else:
            out[key] = _coerce(val)
    return out


def num(params: dict, key: str, default: float = 0.0) -> float:
    return float(params.get(key, default) or default)


def write_jcamp(src: Path, dst: Path, updates: dict[str, Any]) -> None:
    """Copy a parameter file, replacing only the given keys.

    The file is edited rather than regenerated: TopSpin writes hundreds of
    parameters, and dropping any of them changes how the dataset reprocesses.
    """
    def fmt(v: Any) -> str:
        return repr(float(v)) if isinstance(v, float) else str(v)

    remaining = dict(updates)
    out = []
    for line in Path(src).read_text(encoding="latin-1", errors="replace").splitlines(keepends=True):
        m = _PARAM.match(line.rstrip("\r\n"))
        if m and m.group(1) in remaining:
            out.append(f"##${m.group(1)}= {fmt(remaining.pop(m.group(1)))}\n")
        else:
            out.append(line)
    extra = [f"##${k}= {fmt(v)}\n" for k, v in remaining.items()]
    end = next((i for i in range(len(out) - 1, -1, -1) if out[i].startswith("##END=")), len(out))
    out[end:end] = extra
    Path(dst).write_text("".join(out), encoding="latin-1")


def update_procs(pdata: Path, updates: dict[str, Any], src: Path | None = None) -> None:
    """Apply `updates` to procs (and proc, if present), copying from `src` if given."""
    src = src or pdata
    for name in ("procs", "proc"):
        if (src / name).is_file():
            write_jcamp(src / name, pdata / name, updates)


def marker(pdata: Path, name: str, update: dict | None = None) -> dict:
    """A step's record in the procno. With `update`, it is merged in and saved first."""
    path = pdata / name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if update is not None:
        data.update(update)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return data


# -- spectra -----------------------------------------------------------------

@dataclass(frozen=True)
class Phase:
    """A phase correction in Bruker's convention: p0 + p1 * (index / n), anchored at the left edge."""

    p0: float = 0.0
    p1: float = 0.0

    def vector(self, n: int) -> np.ndarray:
        return np.exp(1j * np.deg2rad(self.p0 + self.p1 * (np.arange(n, dtype=float) / n)))

    def near(self, p0: float) -> "Phase":
        """Same correction, with p0 moved to the 360-degree branch nearest `p0`."""
        return Phase(self.p0 - 360.0 * round((self.p0 - p0) / 360.0), self.p1)


def carrier_ppm(acqus: dict, sf: float) -> float:
    """ppm of the transmitter, and so of the water, on an axis of frequency `sf`.

    Falls back to 4.70 if the transmitter is not near water. Presaturation is applied
    at the transmitter: in five datasets with visible water (395 spectra, 4.69
    to 4.83 ppm), 95% of residual water apexes were within 11 ppb of it. The
    tallest line near 4.7 ppm is not a substitute: in plasma extracts the
    glucose H1 beta line at 4.64 ppm is typically 15 times taller than the
    water.
    """
    sfo1 = num(acqus, "SFO1")
    c = (sfo1 - sf) * 1e6 / sf if sfo1 and sf else 0.0
    return c if 3.5 < c < 6.0 else 4.70


def water_ppm(pdata: Path) -> float:
    """carrier_ppm, for a procno on disk."""
    pdata = Path(pdata)
    acqus = pdata.parent.parent / "acqus"
    return carrier_ppm(read_jcamp(acqus) if acqus.is_file() else {}, num(read_jcamp(pdata / "procs"), "SF"))


def ppm_axis(si: int, sw_p: float, sf: float, offset: float) -> np.ndarray:
    if si <= 0 or sf <= 0:
        return np.arange(si, dtype=float)
    return offset - np.arange(si, dtype=float) * (sw_p / sf) / si


@dataclass
class Spectrum:
    """An unphased 1D spectrum; `origin` is the phase applied to the stored data."""

    ppm: np.ndarray
    raw: np.ndarray
    path: Path
    sf: float
    sw_p: float
    offset: float
    nc_proc: int = 0
    origin: Phase = field(default_factory=Phase)
    acqus: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.raw.size)

    @property
    def setup(self) -> str:
        # Spectra with the same setup share a first-order phase.
        a = self.acqus
        return f"{a.get('PULPROG', '')}|{a.get('NUC1', '')}|{self.size}|{round(self.sw_p, 1)}"

    def apply(self, phase: Phase) -> np.ndarray:
        return self.raw * phase.vector(self.size)

    def real(self, phase: Phase | None = None) -> np.ndarray:
        return self.apply(self.origin if phase is None else phase).real


def _binary(path: Path, byte_order: Any, data_type: Any) -> np.ndarray:
    dtype = ("<" if int(byte_order or 0) == 0 else ">") + ("i4" if int(data_type or 0) == 0 else "f8")
    return np.frombuffer(path.read_bytes(), dtype=dtype).astype(np.float64)


def load(pdata: Path) -> Spectrum:
    """Return 1r/1i as an unphased spectrum, with the stored PHC0/PHC1 removed."""
    pdata = Path(pdata)
    procs = read_jcamp(pdata / "procs")
    real = _binary(pdata / "1r", procs.get("BYTORDP", 0), procs.get("DTYPP", 0))
    if (pdata / "1i").is_file():
        imag = _binary(pdata / "1i", procs.get("BYTORDP", 0), procs.get("DTYPP", 0))
    else:
        from scipy.signal import hilbert
        # TopSpin's 1i is the negative of this (r = -1.000 against TopSpin-processed data).
        imag = -np.imag(hilbert(real))
    n = min(len(real), len(imag), int(num(procs, "SI")) or len(real))
    z = real[:n] + 1j * imag[:n]
    origin = Phase(num(procs, "PHC0"), num(procs, "PHC1"))
    if procs.get("PH_mod", 1) in (0, "no", "false", "No"):
        origin, raw = Phase(), z
    else:
        raw = z * np.conj(origin.vector(n))
    sf, sw_p, offset = num(procs, "SF", 1.0), num(procs, "SW_p"), num(procs, "OFFSET")
    acqus = pdata.parent.parent / "acqus"
    return Spectrum(ppm_axis(n, sw_p, sf, offset), raw, pdata, sf, sw_p, offset,
                    int(num(procs, "NC_proc")), origin, read_jcamp(acqus) if acqus.is_file() else {})


def fingerprint(pdata: Path) -> str:
    return hashlib.sha1((Path(pdata) / "1r").read_bytes()).hexdigest()


def own_baseline(pdata: Path) -> np.ndarray | None:
    """Return the baseline this program subtracted from 1r, in true intensity, or None.

    Raises ValueError if 1r has changed since (for example by TopSpin's efp, pk
    or abs), because the stored baseline no longer matches it. Records from
    older versions have no fingerprint of 1r; for those, a PHC0/PHC1 different
    from the one the phase step wrote indicates the spectrum was rephased.
    """
    pdata = Path(pdata)
    done = marker(pdata, BASELINE_MARKER)
    if not done:
        return None
    if "written" in done:
        changed = done["written"] != fingerprint(pdata)
    else:
        phased, procs = marker(pdata, PHASE_MARKER), read_jcamp(pdata / "procs")
        changed = bool(phased) and not (np.isclose(num(procs, "PHC0"), phased.get("phc0", 0.0))
                                        and np.isclose(num(procs, "PHC1"), phased.get("phc1", 0.0)))
    if changed:
        raise ValueError("1r was changed after the baseline step, so its baseline cannot be put back; "
                         "transform it again from the FID")
    return np.loadtxt(pdata / "baseline.txt")


def read_real(pdata: Path) -> tuple[np.ndarray, np.ndarray]:
    """(ppm, 1r) in true intensity: the stored integers times 2**NC_proc."""
    pdata = Path(pdata)
    procs = read_jcamp(pdata / "procs")
    y = _binary(pdata / "1r", procs.get("BYTORDP", 0), procs.get("DTYPP", 0))
    y = y / np.power(2.0, -num(procs, "NC_proc"))
    return ppm_axis(y.size, num(procs, "SW_p"), num(procs, "SF", 1.0), num(procs, "OFFSET")), y


def write_real(pdata: Path, y: np.ndarray) -> None:
    """Write a true-intensity 1r at the procno's own NC_proc, truncating as TopSpin does."""
    nc = num(read_jcamp(pdata / "procs"), "NC_proc")
    (pdata / "1r").write_bytes((np.asarray(y) * np.power(2.0, -nc)).astype("<i4").tobytes())


def write_pair(pdata: Path, z: np.ndarray, nc_proc: int) -> int:
    """Write 1r/1i as int32 with the peak under 2**29, raising NC_proc as needed. Return NC_proc.

    The headroom is for the baseline step, which rewrites 1r at the same
    NC_proc. Scaled to just under 2**31, some spectra reached 97% of full
    scale, and a baseline 3% below the tallest point would have wrapped that
    point to -2**31.
    """
    real, imag = z.real, z.imag
    peak = float(max(np.abs(real).max(initial=0.0), np.abs(imag).max(initial=0.0)))
    shift = 0
    while peak > 2.0 ** 29 and shift < 60:
        peak /= 2.0
        shift += 1
    if shift:
        real, imag = real / 2.0 ** shift, imag / 2.0 ** shift
    pdata.mkdir(parents=True, exist_ok=True)
    (pdata / "1r").write_bytes(np.rint(real).astype("<i4").tobytes())
    (pdata / "1i").write_bytes(np.rint(imag).astype("<i4").tobytes())
    return nc_proc + shift


# -- datasets ----------------------------------------------------------------

def expnos(root: Path) -> list[Path]:
    """Experiment folders in numerical order; none if the folder can't be read."""
    try:
        entries = list(Path(root).iterdir())
    except OSError:
        return []
    return sorted((p for p in entries if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))


def find_datasets(root: Path, procno: str = "1") -> list[Path]:
    """Return the procnos that hold a spectrum and its procs, skipping incomplete acquisitions."""
    return [e / "pdata" / procno for e in expnos(root)
            if (e / "pdata" / procno / "1r").is_file() and (e / "pdata" / procno / "procs").is_file()]
