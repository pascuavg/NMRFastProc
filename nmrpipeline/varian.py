"""Conversion of Agilent/Varian (VnmrJ) FIDs into Bruker-style experiments.

The source folders are only read. Each `<name>.fid` becomes a numbered
experiment in a sibling folder, `<folder>_bruker`, holding the FID as
little-endian doubles and an acqus file with the parameters the steps use.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

from .bruker import expnos


def read_procpar(path: Path) -> dict:
    """Parse a procpar file into {parameter name: list of values}."""
    lines = Path(path).read_text(encoding="latin-1", errors="replace").splitlines()
    out, i = {}, 0
    while i + 2 < len(lines):
        head = lines[i].split()
        if len(head) != 11:
            i += 1
            continue
        name, real = head[0], head[2] == "1"
        count, _, rest = lines[i + 1].partition(" ")
        if real:
            out[name] = [float(v) for v in rest.split()]
            i += 2
        else:
            n = int(count)
            out[name] = [s.strip().strip('"') for s in [rest] + lines[i + 2:i + 1 + n]]
            i += 1 + n
        i += 1                                  # the enumeration line
    return out


def read_fid(path: Path) -> np.ndarray:
    """First trace of the first block, as complex points.

    The big-endian file header holds six int32 (blocks, traces, points per
    trace, bytes per point, trace bytes, block bytes), two int16 (version,
    status) and an int32 count of 28-byte block headers. Status bit 3 means
    float32 data, bit 2 int32, neither int16.
    """
    raw = Path(path).read_bytes()
    _, _, n, _, _, _ = struct.unpack(">6i", raw[:24])
    status = struct.unpack(">h", raw[26:28])[0]
    headers = struct.unpack(">i", raw[28:32])[0]
    dtype = ">f4" if status & 0x8 else ">i4" if status & 0x4 else ">i2"
    data = np.frombuffer(raw, dtype=dtype, count=n, offset=32 + 28 * headers).astype(float)
    return data[0::2] + 1j * data[1::2]


def _acqus(p: dict, td: int, title: str) -> str:
    """An acqus file holding just the keys the steps read.

    BF1 is set to the 0 ppm frequency (VnmrJ's reffrq, or computed from rfl and
    rfp), so the converted spectrum keeps VnmrJ's referencing.
    """
    one = lambda k, d=0.0: p.get(k, [d])[0]
    sfrq, sw = one("sfrq"), one("sw")
    reffrq = one("reffrq") or sfrq - (sw / 2.0 - one("rfl") + one("rfp")) / 1e6
    nucleus = re.sub(r"^([A-Za-z]+)(\d+)$", r"\2\1", str(one("tn", "H1")))
    keys = {"BF1": reffrq, "SFO1": sfrq, "O1": (sfrq - reffrq) * 1e6, "SW_h": sw, "SW": sw / sfrq,
            "TD": td, "NUC1": f"<{nucleus}>", "PULPROG": f"<{one('seqfil', '')}>",
            "DTYPA": 2, "BYTORDA": 0, "GRPDLY": 0}
    return (f"##TITLE= {title}, converted from Agilent/Varian by nmrpipeline\n##JCAMPDX= 5.0\n"
            + "".join(f"##${k}= {v!r}\n" if isinstance(v, float) else f"##${k}= {v}\n" for k, v in keys.items())
            + "##END=\n")


def open_folder(folder: Path) -> Path:
    """Return a folder of Bruker experiments for `folder`.

    That is `folder` itself if it holds Bruker data. Otherwise its VnmrJ FIDs
    are converted once into `<folder>_bruker`, which is returned.
    """
    folder = Path(folder)
    if expnos(folder):
        return folder
    sources = sorted(p.parent for p in folder.rglob("procpar") if (p.parent / "fid").is_file())
    if not sources:
        return folder
    dest = folder.with_name(folder.name + "_bruker")
    if expnos(dest):
        return dest
    for n, src in enumerate(sources, 1):
        fid = read_fid(src / "fid")
        expno = dest / str(n)
        (expno / "pdata" / "1").mkdir(parents=True)
        # Bruker DQD data are reversed after the transform and VnmrJ data are not,
        # so the FID is conjugated to match. On VNMRS 500 serum data, DSS, lactate
        # and glucose then agreed on a common offset within 13 ppb; without the
        # conjugate they disagreed by 0.3-0.6 ppm.
        pair = np.empty(2 * fid.size)
        pair[0::2], pair[1::2] = fid.real, -fid.imag
        (expno / "fid").write_bytes(pair.astype("<f8").tobytes())
        (expno / "acqus").write_text(_acqus(read_procpar(src / "procpar"), pair.size, src.name), encoding="latin-1")
        (expno / "pdata" / "1" / "title").write_text(src.name, encoding="latin-1")
    return dest
