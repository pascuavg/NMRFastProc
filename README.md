# NMRFastProc

NMRFastProc preprocesses 1D ¹H NMR spectra for metabolomics. It is meant for
studies with tens to hundreds of samples, where phasing and baseline-correcting
each spectrum by hand is slow and hard to keep consistent. Point it at a study
folder and every spectrum goes through Fourier transform, phase correction,
referencing, baseline correction and a quality check.

Phasing works at the level of the study: one first-order phase for all spectra
acquired the same way, and a zero-order phase for each spectrum. Referencing can
use TSP/DSS, glucose H1α, formate or maleic acid. The quality check flags
spectra that look inverted, off-phase, unreferenced or over-corrected, so you
know which ones to look at yourself.

It stops there. Peak integration and quantitation are left to whatever tool you
use next.

Spectra run in parallel, one per CPU core. 65 plasma extracts take about 8 s on
8 cores.

## Supported data

Bruker (TopSpin) experiment folders are read and written directly, and results
go into a processed-data folder (procno) that TopSpin opens as usual.

Agilent/Varian (VnmrJ) `.fid` folders are first copied into a Bruker-style
folder next to the original, named `<folder>_bruker`, and processed there. The
originals are only read.

JEOL data are not supported.

## Installation

You need Python 3.10 or newer with tkinter. The python.org installers for
Windows and macOS include it; on Linux you may need to install it separately
(`sudo apt install python3-tk`, for example).

```
git clone https://github.com/pascuavg/NMRFastProc.git
cd NMRFastProc
python -m pip install -r requirements.txt
```

## Quick start

Work on a copy of your data. NMRFastProc writes its results into the experiment
folders it processes. FIDs are never changed, but processed spectra in the
chosen procno are overwritten.

To use the window:

```
python run_gui.py
```

(or `./run_mac_linux.sh` on macOS and Linux). Click **Open data folder...**,
choose the study folder that holds the numbered experiment folders, and press
**Run all steps**. Each step also has its own button if you want to go one at a
time. Flagged spectra show in red in the list; click a spectrum to inspect it,
or select several to overlay them.

For batch runs or scripts, skip the window:

```
python -m nmrpipeline --run "path/to/study" [--settings my_settings.json] [--procno 1]
```

This runs all five steps and prints a summary. Without `--settings` it uses
`nmrpipeline.json` from the study folder if there is one, and the defaults
otherwise.

## Running from TopSpin

`topspin/nmrpipeline.py` adds an `nmrpipeline` command to TopSpin. Copy it to
`<TopSpin>/exp/stan/nmr/py/user`, then open it and set `PYTHON` (a Python with
the requirements installed) and `PROJECT` (this folder) at the top. After that,
typing `nmrpipeline` with any experiment of a study open runs every step on the
whole study folder, opens a report and reloads the dataset.

## Settings

The defaults suit CPMG plasma or serum extracts at high field. Settings can be
changed in the window and saved with **File > Save settings...**, which suggests
`nmrpipeline.json` in the study folder. Saved there, they load automatically
whenever that folder is opened, whether from the window, the command line or
TopSpin.

For intact serum or plasma (not extracted), tick **Keep broad signal** so that
lipoprotein and protein signals aren't removed as baseline, and reference to
glucose H1α rather than TSP, which binds to protein.

If there is a residual water hump under the crowded region, try **Hold under
the lower envelope**. It's off by default because on well-suppressed samples it
can leave a little baseline behind.

`rbc_settings.json` is a worked example: the settings from a red blood cell
study, with a contaminant peak at 7.63-7.71 ppm excluded from the baseline.
Load it with **File > Load settings...**.

## Things to know

Each step remembers which spectra it has already processed and skips them when
run again. This matters most for the baseline: running it twice would subtract
a second baseline from data that is already flat. **Rerun all, overwriting**
starts every spectrum over, after asking. It also replaces any manual phasing or
baseline work done in TopSpin since the last run.

With **Run one spectrum** ticked, every button works only on the spectrum
selected in the list. The shared first-order phase and the referencing checks
still use the whole study, so the result is the same as in a full run.

Results stay compatible with TopSpin. The phase values written are TopSpin's
own, so reprocessing with `efp` gives the same spectrum, and the baseline step
changes only the real spectrum (`1r`), so you can still adjust the phase in
TopSpin afterwards.

The residual water is assumed to be at the transmitter frequency (SFO1), where
presaturation leaves it.

## Tests

```
python -m pip install pytest
python -m pytest tests
```

## Code layout

| file | what it does |
|---|---|
| `nmrpipeline/app.py` | the window; the `STEPS` table at the top declares every setting shown |
| `nmrpipeline/viewer.py` | spectrum display and overlay |
| `nmrpipeline/steps.py` | what each Run button does, over a whole folder |
| `nmrpipeline/transform.py` | step 1: FID to spectrum |
| `nmrpipeline/phase.py` | step 2: study-wide first-order phase from isolated lines, zero-order by entropy |
| `nmrpipeline/reference.py` | step 3: finds the reference line and sets the ppm axis |
| `nmrpipeline/baseline.py` | step 4: baseline point detection and PCHIP fit |
| `nmrpipeline/qc.py` | step 5: quality flags, written to `qc.json` |
| `nmrpipeline/parallel.py` | one spectrum per core |
| `nmrpipeline/varian.py` | Agilent/Varian FIDs to Bruker-style experiments |
| `nmrpipeline/bruker.py` | reading and writing Bruker parameter files and procnos |
| `nmrpipeline/settings.py` | the settings file |

## License

BSD 3-Clause. See [LICENSE](LICENSE).
