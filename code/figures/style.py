"""Shared IEEEtran publication figure style (high-contrast white-background print aesthetic)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np

COL1 = 3.50   # IEEE single-column width (in)
COL2 = 7.16   # IEEE full-page two-column width (in)

# High-contrast print palette (aligned with Pixel-Surrogate-Paper FIGURE_GUIDE.md)
INK = "#000000"
INK2 = "#444444"
GREY = "#777777"
LGREY = "#d9d9d9"
GRID = "#e6e6e6"
BG_EMPTY = "#f2f1ed"

BLUE = "#0047bb"       # Locked v29 (Part A+B, 341ch 1:1) — primary "ours"
BLUE_LT = "#9db8e6"
VIOLET = "#7b1fa2"     # Locked v28 (Part A+B, 79ch node-tied) & ports
ORANGE = "#c55a11"     # Part A Initial (2-D Maxwell, 0 steps)
DARK_GREY = "#555555"  # Part A Fitted (138P, no CNN)
RED = "#d0021b"        # S11 / key highlights
GREEN = "#007a33"      # Checkmarks / gain / isolation / corners

HEAD_BG = "#111111"
HEAD_BLUE = "#0047bb"
HEAD_GREY = "#3d3d3d"
HEAD_GREEN = "#00662b"
HEAD_VIOLET = "#6a1b9a"

# Distinct high-contrast colors for multi-layer metal masks (M10..M1)
LAYER_COLORS = {
    "M10": "#0047bb",
    "M9":  "#d0021b",
    "M8":  "#c55a11",
    "M7":  "#007a33",
    "M6":  "#7b1fa2",
    "M5":  "#00838f",
    "M4":  "#9e9e9e",
    "M3":  "#5c6bc0",
    "M2":  "#8d6e63",
    "M1":  "#bdbdbd",
}

FS_HEAD = 7.8
FS_BODY = 6.9
FS_TICK = 6.4

PICS_FONT_DIR = Path("/volumes/research-localdata/yhuang546/Pixel-Surrogate-Paper/figs/fonts")


def init_style() -> None:
    """Configure Matplotlib rcParams for crisp IEEEtran vector PDF & 300-dpi PNG rendering."""
    font_families = ["DejaVu Sans"]
    if PICS_FONT_DIR.is_dir():
        ttfs = sorted(PICS_FONT_DIR.glob("NimbusSansTT-*.ttf"))
        if ttfs:
            for ttf in ttfs:
                font_manager.fontManager.addfont(str(ttf))
            font_families = ["Nimbus Sans TT", "DejaVu Sans"]

    plt.rcParams.update({
        "font.family": font_families,
        "font.size": FS_BODY,
        "axes.titlesize": FS_BODY + 0.3,
        "axes.labelsize": FS_BODY,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_TICK,
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "lines.linewidth": 1.25,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cccccc",
        "legend.framealpha": 0.94,
        "legend.handlelength": 1.7,
        "legend.labelspacing": 0.28,
        "legend.handletextpad": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "axes.unicode_minus": True,
    })


def clean_ax(ax: plt.Axes, grid: bool = True) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def draw_panel_box(
    fig: plt.Figure,
    x: float,
    y: float,
    w: float,
    h: float,
    header_text: str,
    head_color: str = HEAD_BG,
    hh: float = 0.10,
    lw: float = 0.85,
) -> tuple[float, float, float, float]:
    """Draw a clean framed panel with a crisp solid header bar in figure coordinates."""
    fig.patches.append(
        Rectangle((x, y), w, h - hh, transform=fig.transFigure, fc="none", ec=head_color, lw=lw, zorder=2)
    )
    fig.patches.append(
        Rectangle((x, y + h - hh), w, hh, transform=fig.transFigure, fc=head_color, ec=head_color, lw=lw, zorder=3)
    )
    fig.text(
        x + 0.006,
        y + h - hh / 2.0,
        header_text,
        color="#ffffff",
        fontsize=FS_HEAD - 0.9,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=4,
    )
    return x, y, w, h - hh


def draw_arrow_fig(
    fig: plt.Figure,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = INK,
    lw: float = 1.1,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        transform=fig.transFigure,
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        color=color,
        lw=lw,
        zorder=6,
    )
    fig.patches.append(arr)


def draw_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#f5f7fa",
    ec: str = INK,
    tc: str = INK,
    fs: float = 6.2,
    bold: bool = False,
    lw: float = 0.7,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.015,rounding_size=0.03",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=3,
        )
    )
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        zorder=4,
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return pdf_p, png_p


# Simple vector circuit elements (axes coordinates)
def _rot(pts, p0, p1):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    ell = float(np.hypot(d[0], d[1]))
    u = d / ell
    n = np.array([-u[1], u[0]])
    return np.array([p0 + x * ell * u + y * ell * n for x, y in pts])


def draw_resistor(ax: plt.Axes, p0, p1, color: str = INK, lw: float = 0.9, amp: float = 0.08) -> None:
    xs = [0.0, 0.22] + [0.22 + 0.56 * (k + 0.5) / 6.0 for k in range(6)] + [0.78, 1.0]
    ys = [0.0, 0.0] + [amp * (1.0 if k % 2 == 0 else -1.0) for k in range(6)] + [0.0, 0.0]
    q = _rot(list(zip(xs, ys)), p0, p1)
    ax.plot(q[:, 0], q[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=4)


def draw_inductor(ax: plt.Axes, p0, p1, color: str = INK, lw: float = 0.9, amp: float = 0.09, loops: int = 4) -> None:
    t = np.linspace(0.0, 1.0, 160)
    x = 0.18 + 0.64 * t
    y = amp * np.abs(np.sin(np.pi * loops * t))
    q = _rot([(0.0, 0.0), (0.18, 0.0)] + list(zip(x, y)) + [(0.82, 0.0), (1.0, 0.0)], p0, p1)
    ax.plot(q[:, 0], q[:, 1], color=color, lw=lw, zorder=4)


def draw_capacitor(ax: plt.Axes, p0, p1, color: str = BLUE, lw: float = 0.9, gap: float = 0.11, plate: float = 0.18) -> None:
    q1 = _rot([(0.0, 0.0), (0.5 - gap / 2.0, 0.0)], p0, p1)
    q2 = _rot([(0.5 + gap / 2.0, 0.0), (1.0, 0.0)], p0, p1)
    ax.plot(q1[:, 0], q1[:, 1], color=color, lw=lw, zorder=4)
    ax.plot(q2[:, 0], q2[:, 1], color=color, lw=lw, zorder=4)
    for s in (0.5 - gap / 2.0, 0.5 + gap / 2.0):
        qp = _rot([(s, -plate), (s, plate)], p0, p1)
        ax.plot(qp[:, 0], qp[:, 1], color=color, lw=lw * 1.45, zorder=4)


def draw_ground(ax: plt.Axes, p, color: str = INK, lw: float = 0.9, w: float = 0.14) -> None:
    x, y = p
    for k, frac in enumerate((1.0, 0.65, 0.32)):
        ax.plot([x - w * frac, x + w * frac], [y - 0.055 * k, y - 0.055 * k], color=color, lw=lw, zorder=4)
