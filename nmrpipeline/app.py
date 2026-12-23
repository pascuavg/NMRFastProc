"""The main window: five numbered steps, each with its own Run button, beside the spectrum viewer."""

from __future__ import annotations

import copy
import queue
import sys
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import steps
from .bruker import expnos, find_datasets
from .phase import PRESETS
from .reference import COMPOUNDS
from .settings import PipelineSettings, describe, load, save
from .varian import open_folder
from .viewer import SpectrumViewer, number

PAD = 8

# (title, settings section, runner, note, [(field, label, kind)]).
# kind: float/int for an entry, bool for a checkbox, a tuple for a dropdown.
STEPS = [
    ("1.  Fourier transform", "transform", steps.run_transform,
     "Only runs where a raw FID is present.",
     [("window", "Window", ("em", "gm", "qsine", "no")),
      ("lb", "Line broadening (Hz)", float),
      ("si", "Size (0 = from dataset)", int)]),
    ("2.  Phase", "phase", steps.run_phase,
     "Defaults suit CPMG plasma at high field. Consensus holds the whole\n"
     "study to one first-order phase.",
     [("preset", "Sample type", tuple(sorted(PRESETS))),
      ("strategy", "First-order phase", ("consensus", "independent")),
      ("gamma", "Negative penalty", float)]),
    ("3.  Reference", "reference", steps.run_reference,
     "Glucose suits intact serum or plasma, where TSP binds protein.",
     [("compound", "Compound", tuple(COMPOUNDS)),
      ("ppm", "Its shift (ppm)", float)]),
    ("4.  Baseline", "baseline", steps.run_baseline, "",
     [("flatness_sd", "Flatness threshold (noise SD)", float),
      ("node_window_ppm", "Test window (ppm)", float),
      ("fine_knot_ppm", "Baseline resolution (ppm)", float),
      ("edge_trim_ppm", "Edge trim (ppm)", float),
      ("water_exclude", "Exclude residual water", bool),
      ("repair_troughs", "Repair artifact troughs", bool),
      ("repair_shoulders", "Lift peak shoulders", bool),
      ("envelope_cap", "Hold under the lower envelope (water hump)", bool),
      ("keep_broad", "Keep broad signal (intact serum or plasma)", bool)]),
    ("5.  Check", None, steps.run_checks,
     "Flags inverted, off-phase, unreferenced or over-subtracted spectra;\n"
     "they show red in the list.", []),
]


class PipelineWindow:
    def __init__(self, root: tk.Tk | tk.Toplevel, folder: str | None = None) -> None:
        self.root = root
        self.settings = PipelineSettings()
        self.folder: Path | None = None
        self.procno = tk.StringVar(value="1")
        self.one = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Open a data folder to begin.")
        self.folder_label = tk.StringVar(value="no folder open")
        self.events: queue.Queue = queue.Queue()
        self.running = False
        self.buttons: list[ttk.Button] = []
        self.vars: dict[tuple[str, str], tuple[tk.Variable, object]] = {}

        root.title("NMRFastProc")
        root.geometry("1340x900")
        root.minsize(900, 660)
        menu = tk.Menu(root)
        file = tk.Menu(menu, tearoff=0)
        file.add_command(label="Open data folder...", command=self.open_folder)
        file.add_separator()
        file.add_command(label="Load settings...", command=self.load_settings)
        file.add_command(label="Save settings...", command=self.save_settings)
        file.add_separator()
        file.add_command(label="Quit", command=root.destroy)
        menu.add_cascade(label="File", menu=file)
        root.config(menu=menu)

        bar = ttk.Frame(root, padding=(PAD, PAD, PAD, 0))
        bar.pack(fill="x")
        ttk.Button(bar, text="Open data folder...", command=self.open_folder).pack(side="left")
        ttk.Label(bar, textvariable=self.folder_label).pack(side="left", padx=PAD)
        rerun = ttk.Button(bar, text="↻  Rerun all, overwriting",
                           command=lambda: self._run("All steps, overwriting", steps.run_all, force=True))
        rerun.pack(side="right", padx=(4, 0))
        run_all = ttk.Button(bar, text="▶  Run all steps", command=lambda: self._run("All steps", steps.run_all))
        run_all.pack(side="right", padx=(PAD, 0))
        self.buttons += [run_all, rerun]
        ttk.Label(bar, text="procno").pack(side="right")
        ttk.Entry(bar, textvariable=self.procno, width=5).pack(side="right", padx=(0, 4))
        one = ttk.Checkbutton(bar, text="Run one spectrum (the one selected)", variable=self.one)
        one.pack(side="right", padx=PAD)

        split = ttk.PanedWindow(root, orient="horizontal")
        split.pack(fill="both", expand=True)
        left, right = ttk.Frame(split), ttk.Frame(split, padding=(6, PAD, PAD, PAD))
        split.add(left, weight=0)
        split.add(right, weight=1)
        for spec in STEPS:
            self._step_box(left, *spec)
        compound, shift = self.vars[("reference", "compound")][0], self.vars[("reference", "ppm")][0]
        compound.trace_add("write", lambda *_: shift.set(f"{COMPOUNDS.get(compound.get(), (0.0,))[0]:g}"))
        ttk.Label(left, textvariable=self.status, padding=(PAD, 6)).pack(fill="x")
        self.bar = ttk.Progressbar(left, mode="determinate")
        self.bar.pack(fill="x", padx=PAD)
        frame = ttk.Frame(left, padding=PAD)
        frame.pack(fill="both", expand=True)
        self.log = tk.Text(frame, height=9, wrap="word", width=58, state="disabled")
        scroll = ttk.Scrollbar(frame, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.viewer = SpectrumViewer(right)
        self.viewer.pack(fill="both", expand=True)

        self._apply(self.settings)
        self._pump()
        if folder:
            self._set_folder(Path(folder))

    def _step_box(self, parent, title, section, runner, note, rows) -> None:
        box = ttk.LabelFrame(parent, text=title, padding=PAD)
        box.pack(fill="x", padx=PAD, pady=(PAD, 0))
        button = ttk.Button(box, text="▶  Run", width=10, command=lambda: self._run(title, runner))
        button.pack(side="right", anchor="n", padx=(PAD, 0))
        self.buttons.append(button)
        body = ttk.Frame(box)
        body.pack(side="left", fill="x", expand=True)
        body.columnconfigure(0, minsize=190)
        for r, (name, label, kind) in enumerate(rows):
            if kind is bool:
                var = tk.BooleanVar()
                ttk.Checkbutton(body, text=label, variable=var).grid(row=r, column=0, columnspan=2, sticky="w")
            else:
                var = tk.StringVar()
                ttk.Label(body, text=label).grid(row=r, column=0, sticky="w", pady=2)
                widget = (ttk.Combobox(body, textvariable=var, width=14, state="readonly", values=kind)
                          if isinstance(kind, tuple) else ttk.Entry(body, textvariable=var, width=8))
                widget.grid(row=r, column=1, sticky="w", padx=(PAD, 0), pady=2)
            self.vars[(section, name)] = (var, kind)
        if note:
            ttk.Label(body, text=note, foreground="#666").grid(row=len(rows), column=0, columnspan=2,
                                                               sticky="w", pady=(4, 0))

    # -- settings <-> widgets ------------------------------------------------
    def _collect(self) -> PipelineSettings:
        s = copy.deepcopy(self.settings)
        for (section, name), (var, kind) in self.vars.items():
            target, current = getattr(s, section), getattr(getattr(s, section), name)
            if kind is bool:
                value = bool(var.get())
            elif kind in (float, int):
                value = kind(number(var.get(), current))
            else:
                value = var.get()
            setattr(target, name, value)
        self.settings = s
        return s

    def _apply(self, s: PipelineSettings) -> None:
        self.settings = s
        for (section, name), (var, kind) in self.vars.items():
            value = getattr(getattr(s, section), name)
            var.set(value if kind is bool or isinstance(kind, tuple) else f"{value:g}")

    def load_settings(self) -> None:
        path = filedialog.askopenfilename(title="Load settings", filetypes=[("Settings", "*.json"), ("All files", "*")])
        if path:
            self._load_file(Path(path))

    def _load_file(self, path: Path) -> None:
        try:
            self._apply(load(path))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Load settings", f"Could not read {path.name}.\n\n{exc}")
            return
        note = describe(path)
        self._say(f"Loaded settings from {path.name}" + (f" ({note})" if note else ""))

    def save_settings(self) -> None:
        path = filedialog.asksaveasfilename(title="Save settings", defaultextension=".json",
                                            filetypes=[("Settings", "*.json")],
                                            initialdir=self.folder, initialfile="nmrpipeline.json")
        if path:
            save(path, self._collect())
            self._say(f"Saved settings to {Path(path).name}")

    # -- folder and runs -----------------------------------------------------
    def open_folder(self) -> None:
        path = filedialog.askdirectory(title="Open data folder")
        if path:
            self._set_folder(Path(path))

    def _set_folder(self, path: Path) -> None:
        if not path.is_dir():
            self.folder_label.set("no folder open")
            self._say(f"No such folder: {path}")
            return
        converted = open_folder(path)
        if converted != path:
            self._say(f"Agilent/Varian data: working on Bruker-style copies in {converted}")
            path = converted
        self.folder = path
        found = find_datasets(path, self.procno.get())
        fids = sum((e / "fid").is_file() for e in expnos(path))
        counts = (f"{len(found)} spectr{'um' if len(found) == 1 else 'a'}", f"{fids} raw FID{'' if fids == 1 else 's'}")
        self.folder_label.set(f"{path.name}  —  {counts[0]}, {counts[1]}")
        self._say(f"Opened {path}\n  {counts[0]} in procno {self.procno.get()}, {counts[1]}")
        self.viewer.set_folder(path, self.procno.get())
        # The command line and the TopSpin command read the same file, so all three process a
        # study the same way. pipeline_settings.json is the name used by older versions.
        own = next((f for f in (path / "nmrpipeline.json", path / "pipeline_settings.json") if f.is_file()), None)
        if own:
            self._load_file(own)

    def target(self) -> str | None:
        """Experiment the Run buttons are limited to; None means the whole folder."""
        chosen = self.viewer.selected() if self.one.get() else []
        return chosen[0].parent.parent.name if chosen else None

    def _run(self, title: str, runner, force: bool = False) -> None:
        if self.running:
            return
        if not self.folder:
            messagebox.showinfo("No folder", "Open a data folder first.")
            return
        only = self.target()
        if self.one.get() and only is None:
            messagebox.showinfo("No spectrum selected", "Select a spectrum in the list, or untick "
                                                        "'Run one spectrum'.")
            return
        settings, folder, procno = self._collect(), self.folder, self.procno.get()
        what = f"experiment {only}" if only else f"every spectrum in procno {procno}"
        if force and not messagebox.askyesno(
                "Rerun and overwrite", f"Redo every step on {what}, from the FID where there is one?\n\n"
                "What is there now is overwritten, including any phasing or baseline correction done by "
                "hand in TopSpin."):
            return
        self.running = True
        for b in self.buttons:
            b.state(["disabled"])
        self._say(f"\n{title.replace('  ', ' ')}" + (f", experiment {only} only" if only else "") + "...")

        def work():
            try:
                res = runner(folder, settings, procno, force=force, only=only,
                             progress=lambda i, n, msg: self.events.put(("progress", (i, n, msg))))
                self.events.put(("done", (title.split(".  ", 1)[-1], res)))
            except Exception:  # noqa: BLE001
                self.events.put(("error", traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def _pump(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "progress":
                    i, n, msg = payload
                    self.bar.configure(maximum=max(n, 1), value=i)
                    self.status.set(f"{msg}  ({i}/{n})")
                    continue
                if kind == "done":
                    verb, res = payload
                    self._say("\n".join([f"  {res.summary(verb)}"] + [f"  {x}" for x in res.lines]
                                        + [f"  FAILED {e}: {err}" for e, err in res.failed[:8]]))
                    self.status.set(res.summary(verb))
                else:
                    self._say(payload)
                    self.status.set("failed - see the log")
                # Every step rewrites the displayed procno, so reload it.
                if self.folder:
                    self.viewer.set_folder(self.folder, self.procno.get())
                self.running = False
                self.bar.configure(value=0)
                for b in self.buttons:
                    b.state(["!disabled"])
        except queue.Empty:
            pass
        self.root.after(80, self._pump)

    def _say(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")


def launch(folder: str | None = None) -> None:
    root = tk.Tk()
    PipelineWindow(root, folder)
    root.mainloop()


if __name__ == "__main__":
    launch(sys.argv[1] if len(sys.argv) > 1 else None)
