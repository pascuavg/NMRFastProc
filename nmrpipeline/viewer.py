"""Spectrum display, single or overlaid.

Each spectrum is scaled by its own noise level, so concentrated and dilute
samples share a common scale and a spectrum that processed differently stands
out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .baseline import noise_sd
from .bruker import find_datasets, marker, read_real
from .qc import QC_MARKER

PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
           "#e377c2", "#17becf", "#bcbd22", "#7f7f7f", "#393b79", "#a55194")


def palette(n: int) -> list:
    if n <= len(PALETTE):
        return list(PALETTE[:n])
    import matplotlib.pyplot as plt
    return [plt.get_cmap("turbo")(i / max(1, n - 1)) for i in range(n)]


def decimate(x: np.ndarray, y: np.ndarray, target: int = 16000):
    # Min and max of each block, so narrow peaks keep their tips at any zoom.
    if y.size <= target:
        return x, y
    block = max(2, y.size // (target // 2))
    m = y.size // block
    xs, ys = x[: m * block].reshape(m, block), y[: m * block].reshape(m, block)
    rows = np.arange(m)
    lo, hi = ys.argmin(axis=1), ys.argmax(axis=1)
    first, second = np.minimum(lo, hi), np.maximum(lo, hi)
    xo, yo = np.empty(2 * m), np.empty(2 * m)
    xo[0::2], yo[0::2] = xs[rows, first], ys[rows, first]
    xo[1::2], yo[1::2] = xs[rows, second], ys[rows, second]
    return np.concatenate([xo, x[m * block:]]), np.concatenate([yo, y[m * block:]])


def number(text: str, fallback: float) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return fallback


class SpectrumViewer(ttk.Frame):
    def __init__(self, parent: tk.Widget) -> None:
        super().__init__(parent)
        self.folder: Path | None = None
        self.procno = "1"
        self.paths: list[Path] = []
        self.flags: dict[Path, list] = {}
        self.cache: dict[Path, tuple] = {}
        self.normalize = tk.BooleanVar(value=True)
        self.show_baseline = tk.BooleanVar(value=True)
        self.zoom = tk.StringVar(value="25")
        self.status = tk.StringVar()

        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 4))
        for text, cmd in (("Overlay all", self.overlay_all), ("Show one", self.show_one),
                          ("Refresh", self.refresh)):
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=(0, 4))
        for text, var in (("Scale each by its own noise", self.normalize),
                          ("Show removed baseline", self.show_baseline)):
            ttk.Checkbutton(bar, text=text, variable=var, command=self.draw).pack(side="left", padx=(8, 0))
        ttk.Label(bar, text="y range (noise SD)").pack(side="left", padx=(12, 4))
        entry = ttk.Entry(bar, textvariable=self.zoom, width=6)
        entry.pack(side="left")
        entry.bind("<Return>", lambda _e: self.draw())

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Experiments").pack(anchor="w")
        self.listbox = tk.Listbox(left, selectmode="extended", width=12, exportselection=False,
                                  activestyle="none")
        scroll = ttk.Scrollbar(left, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.pack(side="left", fill="y", expand=True)
        scroll.pack(side="right", fill="y")
        self.listbox.bind("<<ListboxSelect>>", lambda _e: self.draw())

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(6, 0))
        self.fig = Figure(figsize=(6.4, 4.4), dpi=100, layout="constrained")
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, right).update()
        ttk.Label(self, textvariable=self.status, foreground="#666").pack(anchor="w")
        self.blank("Open a data folder, then select one or more experiments.")

    def set_folder(self, folder: Path | None, procno: str) -> None:
        self.folder, self.procno = folder, procno
        self.refresh()

    def selected(self) -> list[Path]:
        return [self.paths[i] for i in self.listbox.curselection()] if self.paths else []

    def refresh(self) -> None:
        """Reread the folder, keeping the current selection where those spectra still exist."""
        before = set(self.selected())
        self.cache.clear()
        self.listbox.delete(0, "end")
        self.paths = find_datasets(self.folder, self.procno) if self.folder else []
        self.flags = {p: marker(p, QC_MARKER).get("flags") or [] for p in self.paths}
        for i, p in enumerate(self.paths):
            self.listbox.insert("end", p.parent.parent.name + ("  !" if self.flags[p] else ""))
            if self.flags[p]:
                self.listbox.itemconfig(i, foreground="#c0392b", selectbackground="#c0392b")
        if self.paths:
            keep = [i for i, p in enumerate(self.paths) if p in before] or [0]
            for i in keep:
                self.listbox.selection_set(i)
            self.listbox.see(keep[0])
            self.draw()
        else:
            self.blank(f"Nothing to show in procno {self.procno}")

    def load(self, path: Path) -> tuple:
        """Return (ppm, intensity, sigma, subtracted baseline or None), cached."""
        if path not in self.cache:
            ppm, y = read_real(path)
            bl = None
            if (path / "baseline.txt").is_file():
                try:
                    bl = np.loadtxt(path / "baseline.txt")
                except (OSError, ValueError):
                    pass
            self.cache[path] = (ppm, y, float(noise_sd(y) or 1.0),
                                bl if bl is not None and bl.shape == y.shape else None)
        return self.cache[path]

    def blank(self, message: str) -> None:
        self.ax.clear()
        self.ax.text(0.5, 0.5, message, ha="center", va="center", transform=self.ax.transAxes, color="#888")
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.draw_idle()

    def overlay_all(self) -> None:
        self.listbox.selection_set(0, "end")
        self.draw()

    def show_one(self) -> None:
        sel = self.listbox.curselection()
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(sel[0] if sel else 0)
        self.draw()

    def draw(self) -> None:
        paths = self.selected()
        if not paths:
            self.blank("Select one or more experiments.")
            return
        xlim = self.ax.get_xlim() if self.ax.lines else None
        self.ax.clear()
        n, scaled = len(paths), self.normalize.get()
        # A hundred opaque traces form a solid block; thin, translucent ones show the spread.
        lw, alpha = (0.7, 1.0) if n <= 12 else (0.5, 0.55) if n <= 60 else (0.35, 0.35)
        with_baseline = self.show_baseline.get() and n <= 12
        sigmas = []
        for path, color in zip(paths, palette(n)):
            ppm, y, sigma, bl = self.load(path)
            sigmas.append(sigma)
            k = 1.0 / sigma if scaled else 1.0
            self.ax.plot(*decimate(ppm, y * k), lw=lw, color=color, alpha=alpha, label=path.parent.parent.name)
            if with_baseline and bl is not None:
                self.ax.plot(*decimate(ppm, bl * k), lw=0.9, color=color, alpha=0.5, ls="--")
        self.ax.axhline(0.0, lw=0.6, color="#999", zorder=0)
        if scaled:
            self.ax.axhspan(-3, 3, color="#2b8cbe", alpha=0.07, zorder=0)
        self.ax.set_ylabel("intensity / noise" if scaled else "intensity")
        self.ax.set_xlabel("ppm")
        self.ax.invert_xaxis()
        if n <= 12:
            self.ax.legend(fontsize=7, ncol=2, loc="upper right", framealpha=0.85)
        if xlim:
            self.ax.set_xlim(xlim)
        # Scaled to the baseline rather than the peaks, which reach tens of thousands of
        # sigma and would flatten the region this view is for. The toolbar zooms out.
        span = number(self.zoom.get(), 25.0)
        if span > 0:
            top = span if scaled else span * max(sigmas)
            self.ax.set_ylim(-top, top)
        self.canvas.draw_idle()
        hidden = self.show_baseline.get() and not with_baseline
        flagged = [p for p in paths if self.flags.get(p)]
        self.status.set(f"{n} {'spectrum' if n == 1 else 'spectra'} shown, "
                        + ("each scaled by its own noise" if scaled else "absolute intensity")
                        + (" (dashed: removed baseline)" if with_baseline else "")
                        + ("; baselines hidden past 12 spectra" if hidden else "")
                        + (f"; flagged: {'; '.join(self.flags[paths[0]])}" if n == 1 and flagged
                           else f"; {len(flagged)} flagged" if flagged else ""))
