"""Step 1: Fourier transform of the FID into a processed procno."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from .bruker import (TRANSFORM_MARKER, Phase, Spectrum, _binary, marker, num, ppm_axis, read_jcamp,
                     update_procs, write_pair)

#: Digital-filter group delay in complex points by DSPFVS and DECIM, for data
#: from consoles that do not record GRPDLY.
GROUP_DELAY = {
    10: {2: 44.75, 3: 33.5, 4: 66.625, 6: 59.083333333333333, 8: 68.5625,
         12: 60.375, 16: 69.53125, 24: 61.020833333333333, 32: 70.015625,
         48: 61.34375, 64: 70.2578125, 96: 61.505208333333333, 128: 70.37890625,
         192: 61.5859375, 256: 70.439453125, 384: 61.626302083333333,
         512: 70.4697265625, 768: 61.646484375, 1024: 70.48486328125,
         1536: 61.656575520833333, 2048: 70.492431640625},
    11: {2: 46.0, 3: 36.5, 4: 48.0, 6: 50.166666666666667, 8: 53.25,
         12: 69.5, 16: 72.25, 24: 70.166666666666667, 32: 72.75,
         48: 70.5, 64: 73.0, 96: 70.666666666666667, 128: 72.5,
         192: 71.333333333333333, 256: 72.25, 384: 71.666666666666667,
         512: 72.125, 768: 71.833333333333333, 1024: 72.0625,
         1536: 71.916666666666667, 2048: 72.03125},
    12: {2: 46.0, 3: 36.5, 4: 48.0, 6: 50.166666666666667, 8: 53.25,
         12: 69.5, 16: 71.625, 24: 70.166666666666667, 32: 72.125,
         48: 70.5, 64: 72.375, 96: 70.666666666666667, 128: 72.5,
         192: 71.333333333333333, 256: 72.25, 384: 71.666666666666667,
         512: 72.125, 768: 71.833333333333333, 1024: 72.0625,
         1536: 71.916666666666667, 2048: 72.03125},
    13: {2: 2.75, 3: 2.8333333333333333, 4: 2.875, 6: 2.9166666666666667,
         8: 2.9375, 12: 2.9583333333333333, 16: 2.96875, 24: 2.9791666666666667,
         32: 2.984375, 48: 2.9895833333333333, 64: 2.9921875},
}

WINDOWS = {0: "no", 1: "em", 2: "gm", 3: "sine", 4: "qsine", 5: "trap", 6: "user"}


def group_delay(acqus: dict) -> float:
    try:
        g = num(acqus, "GRPDLY")
        return g if g > 0 else GROUP_DELAY.get(int(num(acqus, "DSPFVS")), {}).get(round(num(acqus, "DECIM")), 0.0)
    except (TypeError, ValueError):
        return 0.0


def apodize(fid: np.ndarray, kind: str, lb: float, gb: float, ssb: float, sw_h: float) -> np.ndarray:
    """Apply a Bruker WDW window function to the FID."""
    n = len(fid)
    t = np.arange(n, dtype=float) / sw_h if sw_h else np.arange(n, dtype=float)
    kind = (kind or "em").lower()
    if kind in ("no", "none", ""):
        return fid
    if kind == "gm":
        # exp(-a t - b t^2) with b = -a / (2 GB AQ) and LB negative: a rise until fraction GB
        # of the acquisition time, then a Gaussian decay. With both signs flipped, LB -1 and
        # GB 0.3 left the end of the FID at 35 times its starting height instead of 0.03.
        a = np.pi * lb
        b = -a / (2.0 * gb * (t[-1] if n > 1 else 1.0)) if gb else 0.0
        return fid * np.exp(-a * t - b * t * t)
    if kind in ("sine", "sinm", "qsine", "sqsine"):
        # SSB below 2 means a pure sine, which starts at zero; using pi / SSB with SSB 1 zeroed the whole FID.
        phi = np.pi / ssb if ssb >= 2 else 0.0
        w = np.sin(phi + (np.pi - phi) * np.arange(n, dtype=float) / max(n - 1, 1))
        return fid * (w * w if kind in ("qsine", "sqsine") else w)
    return fid * np.exp(-np.pi * lb * t)


def load_fid(expno: Path, si: int = 0, window: str = "", lb: float | None = None) -> Spectrum:
    """Return the spectrum TopSpin's efp would give with PHC0 = PHC1 = 0.

    Size, window and line broadening default to the dataset's own procs where present.
    """
    expno = Path(expno)
    acqus = read_jcamp(expno / "acqus")
    flat = _binary(expno / "fid", acqus.get("BYTORDA", 0), acqus.get("DTYPA", 0))
    td = int(num(acqus, "TD", len(flat)))
    flat = flat[: (min(td, len(flat)) // 2) * 2]
    fid = flat[0::2] + 1j * flat[1::2]

    procs = read_jcamp(expno / "pdata" / "1" / "procs") if (expno / "pdata" / "1" / "procs").is_file() else {}
    sw_h = num(acqus, "SW_h")
    si = si or int(num(procs, "SI")) or 1 << max(1, len(fid) - 1).bit_length() + 1
    window = window or WINDOWS.get(int(num(procs, "WDW", 1)), "em")
    lb = num(procs, "LB", 0.3) if lb is None else lb
    gb, ssb = num(procs, "GB"), num(procs, "SSB")

    work = np.asarray(fid, dtype=complex).copy()
    g = group_delay(acqus)
    # Follow TopSpin's convention so the PHC0/PHC1 written by the phase step mean the same
    # to efp: ceil(GRPDLY) points are dropped, the remaining fraction (<= 0) becomes a
    # phase ramp that is zero one point past the end, and the spectrum is the complex
    # conjugate of numpy's FFT. Compared with TopSpin processing of four datasets, PHC1
    # then agrees exactly and PHC0 within 0.13 degrees. With int(GRPDLY), a ramp from the
    # first point and no conjugate, TopSpin needed PHC1 = -ours and PHC0 = -ours - 174.3,
    # and efp with our values left some spectra inverted.
    whole = int(np.ceil(g))
    frac = g - whole
    if 0 < whole < len(work):
        # Dropped rather than rotated to the end, where the window would not suppress it.
        work = work[whole:]
    work = apodize(work, window, lb, gb, ssb, sw_h)
    work = np.concatenate([work, np.zeros(si - len(work), dtype=complex)]) if len(work) < si else work[:si]
    # The first point is halved only when no filter delay was removed. TopSpin keeps the
    # t = 0 point of digitally filtered data at full weight regardless of FCOR: its 1i
    # matched full weight within 0.03 SD in six studies, with FCOR 0 and 1 alike. Halving
    # it left signal-free regions of the standards 1.22 SD from zero after the baseline
    # step, against 0.55, and their lines 2.6 degrees from absorption against 1.6.
    if whole == 0:
        work[0] *= 0.5
    spec = np.fft.fftshift(np.fft.fft(work))
    if frac:
        spec = spec * np.exp(2j * np.pi * frac * (np.arange(si, dtype=float) - si) / si)
    # Mirror about zero frequency, not about the array center: a plain [::-1] put every
    # line one point off its axis, 1.00 point away from TopSpin's efp.
    spec = np.conj(np.roll(spec[::-1], 1))

    sfo1 = num(acqus, "SFO1")
    bf1 = num(acqus, "BF1", sfo1) or 1.0
    offset = (sfo1 - bf1) * 1e6 / bf1 + (sw_h / bf1) / 2.0 if bf1 else 0.0
    info = {"si": si, "window": window, "lb": lb, "gb": gb, "ssb": ssb, "group_delay": g}
    return Spectrum(ppm_axis(si, sw_h, bf1, offset), spec, expno, bf1, sw_h, offset,
                    0, Phase(), acqus, info)


_PROCS_TEMPLATE = """##TITLE= Parameter file, created by nmrpipeline
##JCAMPDX= 5.0
##DATATYPE= Parameter Values
##$AXNUC= <{axnuc}>
##$BYTORDP= 0
##$DTYPP= 0
##$FT_mod= 6
##$GB= 0
##$INTBC= 1
##$LB= 0
##$MC2= 0
##$NC_proc= 0
##$OFFSET= 0
##$PHC0= 0.0
##$PHC1= 0.0
##$PH_mod= 1
##$PKNL= yes
##$REVERSE= no
##$SF= 0
##$SI= 0
##$SSB= 0
##$STSI= 0
##$STSR= 0
##$SW_p= 0
##$TDeff= 0
##$TDoff= 0
##$WDW= 1
##$XDIM= 0
##$YMAX_p= 0
##$YMIN_p= 0
##END=
"""


def write(spec: Spectrum, procno: str) -> Path:
    """Write the transformed spectrum as `procno`, unphased.

    The procno's own procs file, or a sibling's, is used as the template where
    one exists, so TopSpin parameters this program does not model are kept.
    Otherwise a minimal procs file is written.
    """
    dest = spec.path / "pdata" / str(procno)
    dest.mkdir(parents=True, exist_ok=True)
    nc = write_pair(dest, spec.raw, 0)
    real = np.frombuffer((dest / "1r").read_bytes(), "<i4")
    i = spec.info
    # Record the window actually applied, not the template's, so efp reproduces this
    # spectrum. TDeff 0 means all points, as used here; setting it to SI truncated efp's
    # FID when TD > SI.
    updates = {"SI": spec.size, "STSI": spec.size, "TDeff": 0, "SF": float(spec.sf),
               "SW_p": float(spec.sw_p), "OFFSET": float(spec.offset), "NC_proc": nc,
               "PHC0": 0.0, "PHC1": 0.0, "PH_mod": 1, "BYTORDP": 0, "DTYPP": 0,
               "WDW": {v: k for k, v in WINDOWS.items()}.get(str(i["window"]).lower(), 1),
               "LB": float(i["lb"]), "GB": float(i["gb"]), "SSB": float(i["ssb"]),
               "YMAX_p": int(real.max(initial=0)), "YMIN_p": int(real.min(initial=0))}
    candidates = [dest] + sorted(p.parent for p in (spec.path / "pdata").glob("*/procs") if p.parent != dest)
    template = next((c for c in candidates if (c / "procs").is_file()), None)
    if template is None:
        (dest / "procs").write_text(_PROCS_TEMPLATE.format(axnuc=spec.acqus.get("NUC1", "") or "1H"),
                                    encoding="latin-1")
        template = dest
    update_procs(dest, updates, src=template)
    for name in ("title", "intrng", "peaklist.xml", "assocs", "outd", "clevels"):
        if (template / name).is_file() and not (dest / name).exists():
            shutil.copy2(template / name, dest / name)
    marker(dest, TRANSFORM_MARKER, {"source": str(spec.path), **spec.info})
    return dest
