import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from nmrpipeline import qc, steps, transform
from nmrpipeline.baseline import BaselineParams, correct, estimate_sigma, noise_sd
from nmrpipeline.bruker import (Phase, Spectrum, carrier_ppm, expnos, find_datasets, load, read_jcamp, read_real,
                                water_ppm, write_jcamp, write_pair, write_real)
from nmrpipeline.phase import line_phase, line_phases, study_p1
from nmrpipeline.reference import corrected_axis, find_reference, find_tsp
from nmrpipeline.settings import PipelineSettings, load as load_settings, save
from nmrpipeline.varian import open_folder

ROOT = Path(__file__).resolve().parents[1]
BF1 = 800.0
LINES = [(0.05, 3000.0), (1.33, 900.0), (2.14, 700.0), (3.03, 1200.0), (3.24, 800.0),
         (6.36, 600.0), (7.05, 500.0), (8.46, 400.0)]   # (ppm, amplitude); first is "TSP"


def make_expno(folder: Path, expno: int, p0: float = 40.0, seed: int = 0, lines=LINES) -> Path:
    """Create a raw Bruker experiment with the carrier on water, lines at LINES and a zero-order phase error."""
    e = folder / str(expno)
    e.mkdir(parents=True)
    td, sw_h = 4096, 9600.0
    t = np.arange(td // 2) / sw_h
    fid = np.zeros(td // 2, dtype=complex)
    for ppm, amp in lines:
        fid += amp * np.exp(2j * np.pi * (ppm - 4.7) * BF1 * t) * np.exp(-np.pi * 1.5 * t)
    fid *= np.exp(1j * np.radians(p0))
    fid += np.random.default_rng(seed).normal(0, 2.0, fid.size) * (1 + 1j)
    flat = np.empty(td)
    flat[0::2], flat[1::2] = fid.real, fid.imag
    (e / "fid").write_bytes(np.rint(flat * 1e4).astype("<i4").tobytes())
    (e / "acqus").write_text("\n".join([
        "##TITLE= synthetic", f"##$TD= {td}", f"##$SW_h= {sw_h}", f"##$BF1= {BF1}",
        f"##$SFO1= {BF1 * (1 + 4.7e-6)}", f"##$O1= {4.7 * BF1}", "##$GRPDLY= 0",
        "##$BYTORDA= 0", "##$DTYPA= 0", "##$NUC1= <1H>", "##$PULPROG= <cpmgpr>", "##END="]),
        encoding="latin-1")
    return e


@pytest.fixture
def study(tmp_path):
    for i, p0 in enumerate((40.0, 35.0, 45.0), 1):
        make_expno(tmp_path, i, p0, seed=i)
    return tmp_path


def apex(ppm, y, x0):
    # Parabolic apex of the tallest point within 5 points of x0.
    j = int(np.abs(ppm - x0).argmin())
    j += int(np.argmax(y[j - 5:j + 6])) - 5
    l, c, r = y[j - 1:j + 2]
    return ppm[j] + 0.5 * (l - r) / (l - 2 * c + r) * (ppm[1] - ppm[0])


def run_all(folder, s=None):
    s = s or PipelineSettings()
    return [getattr(steps, "run_" + name)(folder, s) for name in ("transform", "phase", "reference", "baseline")]


# -- the whole pipeline ------------------------------------------------------

def test_pipeline_end_to_end(study):
    results = run_all(study)
    assert all(r.done == 3 and not r.failed for r in results), [r.failed for r in results]
    for pdata in find_datasets(study):
        spec = load(pdata)
        tsp = find_tsp(spec.ppm, spec.real(), spec.sf)
        assert tsp is not None and abs(tsp) < 1e-3, "TSP not centered on 0 ppm"
        deg, q = line_phase(spec.real(), spec.ppm, 3.03 - 0.05)
        assert abs(deg) < 5, f"not phased: {deg:.1f} deg"
        assert (pdata / "1i").is_file()


def test_every_step_skips_what_it_has_done(study):
    run_all(study)
    before = {p: (p / "1r").read_bytes() for p in find_datasets(study)}
    again = run_all(study)
    assert [r.skipped for r in again] == [3, 3, 0, 3]
    assert all((p / "1r").read_bytes() == b for p, b in before.items())


def test_one_spectrum_alone_comes_out_as_in_a_run_of_the_whole_study(study, tmp_path_factory):
    whole = tmp_path_factory.mktemp("whole")
    shutil.copytree(study, whole, dirs_exist_ok=True)
    steps.run_all(whole, PipelineSettings())
    steps.run_transform(study, PipelineSettings())
    before = {p.parent.parent.name: (p / "1r").read_bytes() for p in find_datasets(study)}
    assert not steps.run_all(study, PipelineSettings(), only="2").failed
    after = {p.parent.parent.name: (p / "1r").read_bytes() for p in find_datasets(study)}
    assert after["1"] == before["1"] and after["3"] == before["3"]
    assert after["2"] == (whole / "2" / "pdata" / "1" / "1r").read_bytes()


def test_rerunning_overwrites_rather_than_stacking(study):
    s = PipelineSettings()
    steps.run_all(study, s)
    first = {p: read_real(p)[1] for p in find_datasets(study)}
    steps.run_baseline(study, s, force=True)
    for p, y in first.items():
        assert np.abs(read_real(p)[1] - y).max() < 0.01 * noise_sd(y)
    steps.run_phase(study, s, force=True)
    assert not any((p / "baseline_correction.json").exists() for p in first)
    assert not steps.run_all(study, s, force=True).failed
    for p, y in first.items():
        assert np.abs(read_real(p)[1] - y).max() < 0.01 * noise_sd(y)



def test_a_spectrum_that_fails_phasing_keeps_its_baseline(study, monkeypatch):
    s = PipelineSettings()
    steps.run_all(study, s)
    first = {p.parent.parent.name: read_real(p)[1] for p in find_datasets(study)}
    real = steps.phase_study

    def fail_two(todo, *args):
        phases, notes, failed = real(todo, *args)
        bad = next(p for p in phases if p.parent.parent.name == "2")
        del phases[bad]
        return phases, notes, failed + [("2", "RuntimeError: made to fail")]

    monkeypatch.setattr(steps, "phase_study", fail_two)
    res = steps.run_phase(study, s, force=True)
    two = study / "2" / "pdata" / "1"
    assert (two / "baseline_correction.json").is_file()
    assert np.abs(read_real(two)[1] - first["2"]).max() < 0.01 * noise_sd(first["2"])
    assert any(line.startswith("2 kept its old phase") for line in res.lines)


def test_run_all_leaves_out_what_an_earlier_step_failed_on(study, monkeypatch):
    real = steps.phase_study

    def fail_two(todo, *args):
        phases, notes, failed = real(todo, *args)
        del phases[next(p for p in phases if p.parent.parent.name == "2")]
        return phases, notes, failed + [("2", "RuntimeError: made to fail")]

    monkeypatch.setattr(steps, "phase_study", fail_two)
    res = steps.run_all(study, PipelineSettings())
    assert [name for name, _ in res.failed] == ["2"]
    assert not (study / "2" / "pdata" / "1" / "baseline_correction.json").exists()

def test_a_new_transform_clears_what_the_later_steps_recorded(study):
    run_all(study)
    steps.run_transform(study, PipelineSettings(), force=True)
    assert [r.skipped for r in run_all(study)] == [3, 0, 0, 0]


def test_a_baseline_is_not_put_back_into_a_spectrum_changed_since(study):
    run_all(study)
    p = find_datasets(study)[0]
    write_real(p, -read_real(p)[1])                  # as TopSpin's pk might, after the baseline step
    changed = (p / "1r").read_bytes()
    r = steps.run_baseline(study, PipelineSettings(), force=True)
    assert [name for name, _ in r.failed] == [p.parent.parent.name]
    assert (p / "1r").read_bytes() == changed


def test_baseline_leaves_the_imaginary_channel_alone(study):
    s = PipelineSettings()
    for name in ("transform", "phase", "reference"):
        getattr(steps, "run_" + name)(study, s)
    imag = {p: (p / "1i").read_bytes() for p in find_datasets(study)}
    steps.run_baseline(study, s)
    assert all((p / "1i").read_bytes() == b for p, b in imag.items())


def test_a_tube_without_tsp_takes_the_study_reference(study):
    make_expno(study, 4, lines=[(0.25, 60.0)] + LINES[1:])   # a small sharp impurity, no TSP
    run_all(study)
    at = {p.parent.parent.name: apex(*read_real(p), 3.03 - 0.05) for p in find_datasets(study)}
    assert max(at.values()) - min(at.values()) < 1e-3, at
    assert json.loads((study / "4" / "pdata" / "1" / "phase_correction.json").read_text())["reference"]["measured"] is False


def test_missing_folder_yields_nothing(tmp_path):
    assert find_datasets(tmp_path / "gone") == []


# -- pieces ------------------------------------------------------------------

def test_transform_puts_each_line_where_its_axis_says(tmp_path):
    spec = transform.load_fid(make_expno(tmp_path, 1))
    step = abs(spec.ppm[1] - spec.ppm[0])
    for x0, _ in LINES:
        assert abs(apex(spec.ppm, np.abs(spec.raw), x0) - x0) < 0.2 * step


def test_windows_follow_topspin():
    ones, sw = np.ones(4096, dtype=complex), 4096.0          # one second of FID
    gm = transform.apodize(ones, "gm", -1.0, 0.3, 0.0, sw).real
    assert 0.28 < np.argmax(gm) / gm.size < 0.32 and gm[-1] < 0.2
    for ssb, start in ((0, 0.0), (1, 0.0), (2, 1.0)):       # below 2 a pure sine
        w = transform.apodize(ones, "qsine", 0.0, 0.0, ssb, sw).real
        assert w[0] == pytest.approx(start, abs=1e-9) and w.max() == pytest.approx(1.0, abs=1e-3)


def test_spectra_are_stored_with_headroom_for_the_baseline(tmp_path):
    nc = write_pair(tmp_path, np.array([3e9 + 0j, 1e3 - 2e9j]), 0)
    stored = np.frombuffer((tmp_path / "1r").read_bytes(), "<i4")
    assert np.abs(stored).max() <= 2 ** 29 and stored[0] * 2.0 ** nc == pytest.approx(3e9, rel=1e-6)


def test_the_water_cut_sits_on_the_transmitter(study):
    run_all(study)
    # The synthetic TSP sits 0.05 ppm up, so referencing moves the transmitter from 4.70 to 4.65.
    assert water_ppm(study / "1" / "pdata" / "1") == pytest.approx(4.65, abs=1e-3)
    assert carrier_ppm({"SFO1": BF1 * (1 + 12e-6)}, BF1) == 4.70     # a transmitter away from water


def test_write_jcamp_edits_in_place(tmp_path):
    src = tmp_path / "procs"
    src.write_text("##TITLE= x\n##$SF= 800.1\n##$KEEP= <yes>\n##END=\n", encoding="latin-1")
    write_jcamp(src, src, {"SF": 800.2, "NEW": 3})
    text = src.read_text(encoding="latin-1")
    assert "##$KEEP= <yes>" in text and text.index("##$NEW= 3") < text.index("##END=")
    assert read_jcamp(src)["SF"] == 800.2


def test_real_round_trip_is_exact(tmp_path):
    pdata = tmp_path / "1" / "pdata" / "1"
    pdata.mkdir(parents=True)
    ints = np.arange(-50, 50, dtype="<i4") * 1000
    (pdata / "1r").write_bytes(ints.tobytes())
    (pdata / "procs").write_text("##$NC_proc= -2\n##$SF= 800\n##$SW_p= 9600\n##$OFFSET= 10\n##END=\n",
                                 encoding="latin-1")
    ppm, y = read_real(pdata)
    assert np.array_equal(y, ints * 0.25)
    write_real(pdata, y)
    assert (pdata / "1r").read_bytes() == ints.tobytes()


def test_baseline_removes_a_roll_and_keeps_the_peaks():
    ppm = np.linspace(10.0, -1.0, 16384)
    peaks = sum(500.0 * 0.004 ** 2 / (0.004 ** 2 + (ppm - c) ** 2) for c in (1.3, 3.0, 7.0))
    roll = 60.0 * np.sin(ppm / 3.0) + 20.0
    y = peaks + roll + np.random.default_rng(0).normal(0, 1.0, ppm.size)
    flat = y - correct(ppm, y, BaselineParams())
    quiet = (np.abs(ppm - 5.5) < 0.3)
    assert abs(np.median(flat[quiet])) < 3 * estimate_sigma(y)
    for c in (1.3, 3.0, 7.0):
        assert flat[np.abs(ppm - c).argmin()] > 450


def test_zero_filled_noise_reads_at_its_sd():
    fid = np.random.default_rng(5).normal(size=8192) + 1j * np.random.default_rng(6).normal(size=8192)
    y = np.fft.fft(np.concatenate([fid, np.zeros(3 * fid.size)])).real       # zero-filled fourfold
    assert noise_sd(y) == pytest.approx(np.std(y), rel=0.15)
    assert estimate_sigma(y) < 0.6 * np.std(y)                               # why the baseline uses noise_sd instead


def test_tsp_is_found_by_sharpness_not_height():
    ppm = np.linspace(10.0, -1.0, 32768)
    y = (300.0 * 0.0012 ** 2 / (0.0012 ** 2 + (ppm - 0.06) ** 2)          # sharp TSP
         + 2000.0 * 0.05 ** 2 / (0.05 ** 2 + (ppm - 0.43) ** 2)          # broad hump, taller
         + 80.0 * np.sin(ppm) + np.random.default_rng(1).normal(0, 1.0, ppm.size))
    assert abs(find_tsp(ppm, y, BF1) - 0.06) < 5e-4


def test_protein_bound_tsp_is_still_found():
    ppm = np.linspace(19.7, -10.3, 131072)                 # a 30 ppm window at 600 MHz
    w = 6.0 / 600.0                                        # 12 Hz wide, as bound to serum protein
    y = (1000.0 * w * w / (w * w + (ppm + 0.015) ** 2)
         + 300.0 * np.exp(-0.5 * ((ppm - 0.85) / 0.15) ** 2)
         + np.random.default_rng(2).normal(0, 1.0, ppm.size))
    assert abs(find_tsp(ppm, y, 600.0) + 0.015) < 1e-3


def test_tsp_is_the_rightmost_line_not_a_taller_neighbor_or_a_satellite():
    ppm = np.linspace(10.0, -1.0, 65536)
    noise = np.random.default_rng(3).normal(0, 1.0, ppm.size)
    lor = lambda h, c, w=0.0012: h * w * w / (w * w + (ppm - c) ** 2)
    # A cell medium: weak, broadened TSP; a taller sharp impurity 0.170 ppm downfield; a bump 60 Hz upfield
    medium = lor(60.0, 0.0, 0.004) + lor(400.0, 0.170) + lor(20.0, -60.0 / BF1, 0.008) + noise
    assert abs(find_tsp(ppm, medium, BF1)) < 5e-4
    # strong TSP and its 13C satellites, 60 Hz either side at 0.5%
    strong = lor(3000.0, 0.0) + lor(15.0, 60.0 / BF1) + lor(15.0, -60.0 / BF1) + noise
    assert abs(find_tsp(ppm, strong, BF1)) < 5e-4


def test_corrected_axis_puts_the_line_on_zero():
    sf, offset = corrected_axis(800.0, 10.0, 0.06)
    left_hz = 800.0 * 1e6 + 10.0 * 800.0
    assert np.isclose((800.0 * 1e6 + 0.06 * 800.0 - sf * 1e6) / sf, 0.0, atol=1e-9)
    assert np.isclose(sf * 1e6 + offset * sf, left_hz)


def test_line_phase_reads_a_square_line_as_square_and_needs_the_cubic():
    ppm = np.linspace(10.0, -1.0, 32768)
    w = 0.004
    y = 600.0 * w * w / (w * w + ppm ** 2) + np.random.default_rng(0).normal(0, 1.0, ppm.size)
    assert abs(line_phase(y, ppm, 0.0)[0]) < 2.0
    curved = y + 3e6 * (ppm - 0.015) ** 3
    assert abs(line_phase(curved, ppm, 0.0)[0]) < 2.0


def test_isolated_lines_give_the_first_order_phase():
    n, sw, sf = 32768, 9600.0, 800.0
    ppm = 10.8 - np.arange(n) * (sw / sf) / n
    hz = (ppm[:, None] - np.array([1.33, 3.03, 5.23, 7.05])) * sf
    absorption = (np.array([900.0, 1200.0, 600.0, 500.0]) / (1.0 + 1j * hz)).sum(axis=1)    # 1 Hz lines
    rng = np.random.default_rng(1)
    found = []
    for k in range(6):
        raw = absorption * np.conj(Phase(40.0 + 50.0 * k, -33.0).vector(n)) + [1, 1j] @ rng.normal(0, 0.05, (2, n))
        found.append(line_phases(Spectrum(ppm, raw, Path("."), sf, sw, 10.8), np.ones(n, dtype=bool)))
    assert all(len(f) == 4 for f in found)
    p1, used = study_p1(found)
    assert used == 6 and p1 == pytest.approx(-33.0, abs=0.5)


def test_lines_bunched_together_do_not_set_the_first_order_phase():
    # Whole-blood extracts: lactate and one singlet 13% of the width apart, in every spectrum.
    assert study_p1([[(0.30, 10.0, 500.0), (0.43, 12.0, 900.0)]] * 30)[0] is None


def test_lines_on_a_background_their_own_height_are_left_out():
    # In a cell medium, lines on a protein background passed every other test and set P1 to +3.4
    # against -29 by hand. A flat pedestal gives no phase error; the medium's curved ones did.
    n, sw, sf = 32768, 9600.0, 800.0
    ppm = 10.8 - np.arange(n) * (sw / sf) / n
    lines = sum(a / (1.0 + 1j * (ppm - c) * sf) for c, a in ((1.33, 900.0), (6.9, 1000.0), (7.0, 500.0), (7.1, 1200.0)))
    noise = [1, 1j] @ np.random.default_rng(1).normal(0, 0.05, (2, n))
    found = {}
    for pedestal in (0.0, 1500.0):
        z = lines + pedestal * np.exp(-((ppm - 7.0) / 0.2) ** 8)
        spec = Spectrum(ppm, z * np.conj(Phase(40.0, -33.0).vector(n)) + noise, Path("."), sf, sw, 10.8)
        found[pedestal] = sorted(round(10.8 - x * sw / sf, 2) for x, _, _ in line_phases(spec, np.ones(n, dtype=bool)))
    assert found == {0.0: [1.33, 6.9, 7.0, 7.1], 1500.0: [1.33]}


def test_glucose_doublet_is_found_beside_a_taller_singlet():
    sf, ppm = 600.0, np.linspace(10.0, -1.0, 65536)
    w, half, center = 0.6 / sf, 1.9 / sf, 5.233 + 0.05     # 0.6 Hz lines, J = 3.8 Hz
    y = sum(a * w * w / (w * w + (ppm - c) ** 2) for a, c in ((400.0, center - half), (400.0, center + half),
                                                              (1500.0, 5.40)))
    y += np.random.default_rng(4).normal(0, 1.0, ppm.size)
    found = find_reference(ppm, y, sf, 5.233, 3.8)
    assert abs(found - center) < 2e-4
    new_sf, _ = corrected_axis(sf, 10.0, found, 5.233)
    assert np.isclose((sf * (1e6 + found) - new_sf * 1e6) / new_sf, 5.233, atol=1e-9)


def test_trough_repair_follows_a_dispersive_lobe_but_never_climbs_the_line():
    ppm = np.linspace(10.0, -1.0, 32768)
    w, d = 0.002, ppm - 3.0
    line = 50000.0 * (w * w + 0.6 * w * d) / (w * w + d * d)     # a tall line, partly dispersive
    y = line + 400.0 * w * w / (w * w + (ppm - 3.03) ** 2) + np.random.default_rng(7).normal(0, 1.0, ppm.size)
    full, bare = correct(ppm, y, BaselineParams()), correct(ppm, y, BaselineParams(repair_troughs=False))
    assert (full - bare).max() < 3.0                                  # never raised under either line
    lobe = np.argmin(line)
    assert (y - full)[lobe] > (y - bare)[lobe] + 100.0                 # the lobe itself is followed


def test_keep_broad_leaves_lipoprotein_signal_in_place():
    ppm = np.linspace(12.0, -2.0, 32768)
    # Broad enough to read as flat: its slope adds 0.4 SD of local scatter. A 0.25 ppm,
    # 200 SD hump adds 3 SD, and the default rightly keeps it as signal.
    hump = 60.0 * np.exp(-0.5 * ((ppm - 1.3) / 0.6) ** 2)
    y = hump + sum(800.0 * 0.002 ** 2 / (0.002 ** 2 + (ppm - c) ** 2) for c in (1.33, 3.03, 7.0))
    y += np.random.default_rng(3).normal(0, 1.0, ppm.size)
    at = np.abs(ppm - 1.1).argmin()
    assert (y - correct(ppm, y, BaselineParams(keep_broad=True)))[at] > 0.9 * hump[at]
    assert (y - correct(ppm, y, BaselineParams()))[at] < 0.2 * hump[at]


def test_checks_flag_an_inverted_spectrum_and_pass_a_good_one(study):
    steps.run_all(study, PipelineSettings())
    pdata = study / "1" / "pdata" / "1"
    # The synthetic FIDs are truncated, and their sinc ringing does dip below -5 SD.
    assert not [f for f in json.loads((pdata / "qc.json").read_text())["flags"] if "SD" not in f]
    write_real(pdata, -read_real(pdata)[1])
    assert qc.check(pdata)[0] == "inverted"


# -- other vendors -----------------------------------------------------------

def write_vnmr(folder: Path, shift: float) -> None:
    """Create a VnmrJ .fid folder with the carrier at 4.7 ppm, one line at `shift` and float32 data."""
    folder.mkdir(parents=True)
    reffrq, sw, n = 599.9, 7200.0, 4096
    sfrq = reffrq * (1 + 4.7e-6)
    real = {"sfrq": sfrq, "reffrq": reffrq, "sw": sw, "np": 2 * n, "rfl": 0.0, "rfp": 0.0}
    text = {"tn": "H1", "seqfil": "PRESAT"}
    (folder / "procpar").write_text("".join(
        [f"{k} 1 1 1e9 -1e9 0 2 1 11 1 64\n1 {v}\n0\n" for k, v in real.items()]
        + [f'{k} 4 2 8 0 0 2 1 11 1 64\n1 "{v}"\n0\n' for k, v in text.items()]))
    t = np.arange(n) / sw
    # VnmrJ's sense of rotation: a line above the carrier turns clockwise.
    fid = np.exp(-2j * np.pi * (shift - 4.7) * reffrq * t - np.pi * 1.0 * t)
    data = np.empty(2 * n, ">f4")
    data[0::2], data[1::2] = fid.real, fid.imag
    head = struct.pack(">6i2hi", 1, 1, 2 * n, 4, 8 * n, 8 * n + 28, 0, 0x19, 1)
    (folder / "fid").write_bytes(head + bytes(28) + data.tobytes())


def test_agilent_fids_become_bruker_experiments(tmp_path):
    shifts = (1.33, 3.03)
    for k, shift in enumerate(shifts, 1):
        write_vnmr(tmp_path / "study" / f"s{k}.fid", shift)
    folder = open_folder(tmp_path / "study")
    assert folder.name == "study_bruker" and [e.name for e in expnos(folder)] == ["1", "2"]
    for e, shift in zip(expnos(folder), shifts):
        spec = transform.load_fid(e)
        assert abs(apex(spec.ppm, np.abs(spec.raw), shift) - shift) < 0.002
    assert open_folder(tmp_path / "study") == folder


# -- settings ----------------------------------------------------------------

def test_settings_round_trip(tmp_path):
    s = PipelineSettings()
    s.transform.window, s.phase.preset = "qsine", "blood-rbc"
    s.baseline.flatness_sd = 1.8
    back = load_settings(save(tmp_path / "s.json", s))
    assert (back.transform.window, back.phase.preset, back.baseline.flatness_sd) == ("qsine", "blood-rbc", 1.8)


def test_the_study_settings_file_still_loads():
    s = load_settings(ROOT / "rbc_settings.json")
    assert [(r.kind, r.low, r.high) for r in s.baseline.regions] == [("break", 7.63, 7.706)]
    assert s.baseline.flatness_sd == pytest.approx(0.456 * 3.2)      # its threshold kept its meaning


def test_load_refuses_other_json(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"hello": 1}))
    with pytest.raises(ValueError):
        load_settings(tmp_path / "x.json")


# -- window ------------------------------------------------------------------

@pytest.fixture(scope="session")
def tk_root():
    tk = pytest.importorskip("tkinter")
    # One Tk interpreter for the session: re-initializing Tcl in a process
    # intermittently fails to find init.tcl on Windows.
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def window(tk_root, study):
    import tkinter as tk
    from nmrpipeline.app import PipelineWindow
    top = tk.Toplevel(tk_root)
    yield PipelineWindow(top, str(study))
    top.destroy()


def test_every_setting_survives_the_widgets(window):
    want = PipelineSettings()
    want.transform.lb, want.transform.si = 1.25, 65536
    want.phase.strategy, want.phase.gamma = "independent", 7.5
    want.baseline.repair_shoulders, want.baseline.keep_broad = False, True
    want.reference.compound, want.reference.ppm = "formate", 8.46
    window._apply(want)
    got = window._collect()
    assert (got.transform.lb, got.transform.si, got.phase.strategy, got.phase.gamma,
            got.baseline.repair_shoulders, got.baseline.keep_broad,
            got.reference.compound, got.reference.ppm) == (1.25, 65536, "independent", 7.5, False,
                                                           True, "formate", 8.46)
    window.vars[("reference", "compound")][0].set("glucose H1 alpha")
    assert window._collect().reference.ppm == 5.233


def test_a_folder_opens_with_the_settings_saved_in_it(window, study):
    s = PipelineSettings()
    s.transform.lb = 0.5
    save(study / "nmrpipeline.json", s, note="the study's run")
    window._set_folder(study)
    assert window._collect().transform.lb == 0.5
    assert "Loaded settings from nmrpipeline.json" in window.log.get("1.0", "end")


def test_viewer_overlays_what_is_selected(window, study):
    run_all(study)
    v = window.viewer
    v.set_folder(study, "1")
    v.overlay_all()
    assert "3 spectra" in v.status.get()
    v.show_one()
    assert "1 spectrum" in v.status.get()


def test_run_one_spectrum_takes_the_selected_one(window, study):
    run_all(study)
    window.viewer.set_folder(study, "1")
    window.viewer.listbox.selection_clear(0, "end")
    window.viewer.listbox.selection_set(2)
    assert window.target() is None
    window.one.set(True)
    assert window.target() == "3"
    window.viewer.refresh()                          # as after every run
    assert window.target() == "3"


def test_half_written_acquisitions_are_skipped(study):
    broken = study / "9" / "pdata" / "1"
    broken.mkdir(parents=True)
    (broken / "1r").write_bytes(b"\0" * 64)          # no procs, as TopSpin leaves an aborted run
    run_all(study)
    assert all(p.parent.parent.name != "9" for p in find_datasets(study))


def test_transforming_over_a_topspin_procno_keeps_its_parameters(study):
    steps.run_transform(study, PipelineSettings())
    procs = study / "1" / "pdata" / "1" / "procs"
    procs.write_text(procs.read_text(encoding="latin-1").replace("##END=", "##$TOPSPIN_ONLY= 42\n##END="),
                     encoding="latin-1")
    (study / "1" / "pdata" / "1" / "transform.json").unlink()
    steps.run_transform(study, PipelineSettings())
    assert read_jcamp(procs)["TOPSPIN_ONLY"] == 42
