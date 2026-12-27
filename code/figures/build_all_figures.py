#!/usr/bin/env python3
"""Generate all 5 IEEEtran publication vector PDF/PNG figures and verified paper_numbers.json.

Reads frozen locked artifacts strictly read-only from `../RFIC_Amplifier/output/stacked_pixel_engine/`
and writes all outputs strictly under `output/figures/`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

THIS_DIR = Path(__file__).resolve().parent
PAPER_ROOT = THIS_DIR.parents[1]
OUT_FIG_DIR = PAPER_ROOT / "output" / "figures"

RFIC_OUT = Path("/volumes/research-localdata/yhuang546/RFIC_Amplifier/output/stacked_pixel_engine")
V28_SUMMARY_P = RFIC_OUT / "v28-2dinit-138p-fulltest-all10l-20x20" / "artifacts" / "v28_fulltest_summary.json"
V28_GALLERY_P = RFIC_OUT / "v28-2dinit-138p-fulltest-all10l-20x20" / "artifacts" / "v28_gallery_100_cache.json"
LOCKED_MANIFEST_P = RFIC_OUT / "v29-138p-341ch-fullelem-locked-all10l-20x20" / "artifacts" / "locked_v28_v29_manifest.json"
PARTC_REPORT_P = RFIC_OUT / "nmos-gds-alm-v8-30x30-ieee_fom" / "report" / "artifacts" / "report-data.json"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import style as st  # noqa: E402

TYPE_SHORT_LABELS = {
    "meander_line": "Meander\nLine",
    "spiral_inductor": "Spiral\nInductor",
    "coupled_transformer": "Coupled\nXFMR",
    "lc_ladder": "LC\nLadder",
    "split_ring_resonator": "Split-Ring\nRes.",
    "random_routing": "Random\nRouting",
    "random_ground_pixel": "Random\nGround",
    "same_layer_parallel_lines": "Parallel\nLines",
    "ground_cleared_xfmr": "GND-Clr\nXFMR",
    "multilayer_3d_stack": "3-D Multi-\nLayer",
}

EVERY5_IDX = np.arange(4, 70, 5)  # 5, 10, ..., 70 GHz


def _to_db(re_arr: list[float], im_arr: list[float]) -> np.ndarray:
    mag = np.hypot(np.asarray(re_arr, dtype=float), np.asarray(im_arr, dtype=float))
    return 20.0 * np.log10(np.maximum(mag, 1.0e-6))


def _unwrap_deg(re_arr: list[float], im_arr: list[float]) -> np.ndarray:
    ang = np.arctan2(np.asarray(im_arr, dtype=float), np.asarray(re_arr, dtype=float))
    return np.degrees(np.unwrap(ang))


def _draw_multilayer_layout(ax: plt.Axes, entry: dict[str, Any], title: str) -> None:
    """Draw a crisp 20x20 multi-layer pixel layout with layer colors, vias, and port markers."""
    ax.set_facecolor("#ffffff")
    h, w = 20, 20
    ax.add_patch(Rectangle((-0.5, -0.5), w, h, fc=st.BG_EMPTY, ec=st.INK, lw=0.7, zorder=0))

    # Light 5-pixel grid lines
    for g in (5, 10, 15):
        ax.plot([g - 0.5, g - 0.5], [-0.5, h - 0.5], color="#dddddd", lw=0.4, zorder=1)
        ax.plot([-0.5, w - 0.5], [g - 0.5, g - 0.5], color="#dddddd", lw=0.4, zorder=1)

    active_layers = list(entry["active_layers"])
    metals = entry["metals_dict"]
    # Draw bottom layers first so upper routing sits crisply on top
    for lay in reversed(active_layers):
        if lay not in metals:
            continue
        grid = np.asarray(metals[lay], dtype=float)
        pts = np.argwhere(grid > 0.5)
        if len(pts) == 0:
            continue
        clr = st.LAYER_COLORS.get(lay, "#666666")
        alpha = 0.26 if lay in ("M4", "M1") and len(pts) > 120 else 0.86
        zord = 2 if lay in ("M4", "M1") else 3
        for r, c in pts:
            ax.add_patch(
                Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fc=clr, ec="none", alpha=alpha, zorder=zord)
            )

    # Vias as small black squares
    vias = entry.get("vias_dict", {})
    via_pts = set()
    for vgrid in vias.values():
        arr = np.asarray(vgrid, dtype=float)
        for r, c in np.argwhere(arr > 0.5):
            via_pts.add((int(r), int(c)))
    if via_pts:
        vr, vc = zip(*sorted(via_pts))
        ax.scatter(vc, vr, s=5.5, marker="s", facecolors="#ffffff", edgecolors=st.INK, linewidths=0.55, zorder=5)

    # Ports
    for pi, pt in enumerate(entry["ports"]):
        ax.scatter(
            [pt["c"]], [pt["r"]],
            s=14.0, marker="o", facecolors=st.VIOLET, edgecolors="#ffffff", linewidths=0.55, zorder=6,
        )
        dx = 1.2 if pt["c"] < 16 else -1.6
        dy = -0.9 if pt["r"] > 3 else 1.4
        ax.text(
            pt["c"] + dx, pt["r"] + dy, f"P{pi+1}",
            fontsize=5.4, fontweight="bold", color=st.VIOLET, ha="center", va="center", zorder=7,
            bbox=dict(boxstyle="square,pad=0.05", fc="#ffffff", ec="none", alpha=0.78),
        )

    ax.set_xlim(-0.7, w - 0.3)
    ax.set_ylim(h - 0.3, -0.7)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    layers_str = "/".join(active_layers[:4]) + ("+" if len(active_layers) > 4 else "")
    ax.set_title(f"{title}\n({layers_str}, {entry['n_ports']}P)", fontsize=6.4, fontweight="bold", pad=2.5)


def build_fig1_framework(numbers: dict[str, Any]) -> None:
    """Fig. 1: Four-Part End-to-End Framework (Parts A, B, C, D) matching IEEEtran full width."""
    fig = plt.figure(figsize=(st.COL2, 2.38))
    fig.patch.set_facecolor("#ffffff")

    w_box = 0.228
    gap = 0.021
    y0, h_box, hh = 0.04, 0.90, 0.125
    xs = [0.008 + i * (w_box + gap) for i in range(4)]

    # Panel 1: Part A
    st.draw_panel_box(fig, xs[0], y0, w_box, h_box, "1  Part A: 10L Circuit (138P)", st.HEAD_BG, hh=hh)
    ax1 = fig.add_axes([xs[0] + 0.006, y0 + 0.015, w_box - 0.012, h_box - hh - 0.03])
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")
    st.draw_pill(ax1, 0.03, 0.77, 0.94, 0.18, "All-10-Layer TSMC 65nm Grid\nM10–M1 + 9 Vias (20×20)", fc="#f2f4f8", ec=st.INK, fs=5.5, bold=True)
    st.draw_pill(ax1, 0.03, 0.52, 0.94, 0.19, "2-D Rect. Maxwell Init\nR_dc + R_s√f + Foster RL Tank", fc="#fff8f2", ec=st.ORANGE, fs=5.4)
    st.draw_pill(ax1, 0.03, 0.27, 0.94, 0.19, "3-Axis Retarded Neumann M\n1-Ring Local C + 3-D Si Sub.", fc="#f2f6fd", ec=st.BLUE, fs=5.4)
    ax1.text(0.03, 0.16, "✓ 138 interpretable params (0 CNN)", fontsize=5.3, color=st.GREEN, fontweight="bold")
    ax1.text(0.03, 0.04, "✓ Passive (σ_max≤1), reciprocal", fontsize=5.3, color=st.GREEN, fontweight="bold")

    # Panel 2: Part B
    st.draw_panel_box(fig, xs[1], y0, w_box, h_box, "2  Part B: 1:1 D4-CNN (v29)", st.HEAD_BLUE, hh=hh)
    ax2 = fig.add_axes([xs[1] + 0.006, y0 + 0.015, w_box - 0.012, h_box - hh - 0.03])
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    st.draw_pill(ax2, 0.03, 0.77, 0.94, 0.18, "39-ch Port-Aware Mask Tensor\n(10 Metal + 9 Via + 20 Port)", fc="#f5f0fa", ec=st.VIOLET, fs=5.5, bold=True)
    st.draw_pill(ax2, 0.03, 0.52, 0.94, 0.19, "Norm-Free 2-D D4-UNet64\n8-Way Equivariant (h↔v, c1↔c2)", fc="#eef4ff", ec=st.BLUE, fs=5.4)
    st.draw_pill(ax2, 0.03, 0.27, 0.94, 0.19, "341-ch 1:1 Branch Multipliers\nv_q = v̄_q exp(Δ_q) → Y(ω)v=i", fc="#eef4ff", ec=st.BLUE, fs=5.4)
    ax2.text(0.03, 0.16, f"✓ Test1000: {numbers['v29_test_mag_med']:.2f}% Mag, {numbers['v29_test_phase_med']:.2f}° Ph", fontsize=5.3, color=st.GREEN, fontweight="bold")
    ax2.text(0.03, 0.04, "✓ Smooth C^∞ grads (19/19 FD)", fontsize=5.3, color=st.GREEN, fontweight="bold")

    # Panel 3: Part C
    st.draw_panel_box(fig, xs[2], y0, w_box, h_box, "3  Part C: G/D/S Layout Opt.", st.HEAD_GREEN, hh=hh)
    ax3 = fig.add_axes([xs[2] + 0.006, y0 + 0.015, w_box - 0.012, h_box - hh - 0.03])
    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1); ax3.axis("off")
    st.draw_pill(ax3, 0.03, 0.77, 0.94, 0.18, "Fixed RF Transistor (Spectre 1×)\n3×3 Y_MOS(f) & Noise C_Y(f)", fc="#f2f9f4", ec=st.GREEN, fs=5.5, bold=True)
    st.draw_pill(ax3, 0.03, 0.52, 0.94, 0.19, "Differentiable G/D/S Cascade\nG_T, NF, S11, S22, Stability μ", fc="#f2f9f4", ec=st.GREEN, fs=5.4)
    st.draw_pill(ax3, 0.03, 0.27, 0.94, 0.19, "Backprop ALM + 1-Bit STE\nDirect Pixel Density ∂L/∂ρ", fc="#fff8f2", ec=st.ORANGE, fs=5.4)
    ax3.text(0.03, 0.16, "✓ Zero heuristic coils/meanders", fontsize=5.3, color=st.GREEN, fontweight="bold")
    ax3.text(0.03, 0.04, f"✓ 30 GHz EMX: ΔG_T={numbers['partc_dgt_db']:.2f} dB", fontsize=5.3, color=st.GREEN, fontweight="bold")

    # Panel 4: Part D (Placeholder)
    st.draw_panel_box(fig, xs[3], y0, w_box, h_box, "4  Part D: LNA Synthesis", st.HEAD_GREY, hh=hh)
    ax4 = fig.add_axes([xs[3] + 0.006, y0 + 0.015, w_box - 0.012, h_box - hh - 0.03])
    ax4.set_xlim(0, 1); ax4.set_ylim(0, 1); ax4.axis("off")
    st.draw_pill(ax4, 0.03, 0.77, 0.94, 0.18, "Qualified Active Device Library\n(NMOS/PMOS × Fingers × Bias)", fc="#f5f5f5", ec=st.GREY, fs=5.4, bold=True)
    st.draw_pill(ax4, 0.03, 0.52, 0.94, 0.19, "Passive & MN Cell Library\n(PDK Cells + Part C Pixels)", fc="#f5f5f5", ec=st.GREY, fs=5.4)
    st.draw_pill(ax4, 0.03, 0.27, 0.94, 0.19, "Multi-Stage DP Assembly\nOptimal Gain–NF–Power Front", fc="#f5f5f5", ec=st.GREY, fs=5.4)
    ax4.text(0.03, 0.16, "• Framework architecture ready", fontsize=5.3, color=st.INK2, fontweight="bold")
    ax4.text(0.03, 0.04, "• Full LNA results [Placeholder]", fontsize=5.3, color=st.RED, fontweight="bold")

    # Connecting arrows between parts
    for i in range(3):
        st.draw_arrow_fig(fig, xs[i] + w_box + 0.002, y0 + (h_box - hh) * 0.52, xs[i + 1] - 0.002, y0 + (h_box - hh) * 0.52, color=st.INK, lw=1.2)

    st.save_fig(fig, OUT_FIG_DIR, "fig1_framework")


def build_fig2_circuit_10l(summary: dict[str, Any]) -> None:
    """Fig. 2: TSMC 65nm All-10-Layer BEOL Stack, Branch Circuit Model, and 2-D Maxwell Init + 341ch Schema."""
    fig = plt.figure(figsize=(st.COL2, 2.55))
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.30, 1.15], wspace=0.28, left=0.04, right=0.985, top=0.89, bottom=0.14)

    # (a) 10-Layer TSMC 65nm BEOL cross-section
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 10); ax_a.set_ylim(-2.2, 11.2); ax_a.axis("off")
    ax_a.set_title("(a) 10-Layer BEOL & 13 Filaments", fontsize=7.0, fontweight="bold", pad=5)

    # Silicon substrate z < 0
    ax_a.add_patch(Rectangle((0.3, -2.0), 9.4, 2.0, fc="#eaecef", ec=st.INK, lw=0.7))
    ax_a.text(5.0, -1.0, "Lossy 3-D Si Substrate (z < 0)\nPrecomputed 0-Param G_Si || C_Si", ha="center", va="center", fontsize=5.7, fontweight="bold")

    # Schematic layer elevations (compressed vertically for readability, labeled with true thickness)
    stack = [
        ("M1",    0.35, 0.42, "0.18 μm", 1),
        ("M2–M6", 1.25, 0.62, "5×0.22 μm", 1),
        ("M7",    2.35, 0.42, "0.22 μm", 1),
        ("M8",    3.30, 1.05, "0.90 μm", 2),
        ("M9",    5.15, 1.70, "3.40 μm", 2),
        ("M10",   7.85, 1.50, "2.80 μm", 2),
    ]
    for name, zb, th, t_lbl, nfil in stack:
        clr = st.LAYER_COLORS.get(name if name in st.LAYER_COLORS else "M5", "#666666")
        ax_a.add_patch(Rectangle((1.85, zb), 4.75, th, fc=clr, ec=st.INK, lw=0.65, alpha=0.84))
        if nfil == 2:
            ym = zb + th * 0.5
            ax_a.plot([1.90, 6.55], [ym, ym], color="#ffffff", ls="--", lw=0.75)
            fs_f = 4.6 if name == "M8" else 5.1
            ax_a.text(4.22, zb + th * 0.76, "Top Fil.", ha="center", va="center", fontsize=fs_f, color="#ffffff", fontweight="bold")
            ax_a.text(4.22, zb + th * 0.24, "Bot Fil.", ha="center", va="center", fontsize=fs_f, color="#ffffff", fontweight="bold")
        else:
            ax_a.text(4.22, zb + th * 0.5, name, ha="center", va="center", fontsize=5.3, color="#ffffff" if name != "M1" else st.INK, fontweight="bold")
        ax_a.text(0.05, zb + th * 0.5, name, ha="left", va="center", fontsize=5.4, fontweight="bold")
        ax_a.text(6.85, zb + th * 0.5, t_lbl, ha="left", va="center", fontsize=5.3, color=st.INK2)

    # Vertical vias between layers
    via_spans = [(0.77, 1.25), (1.87, 2.35), (2.77, 3.30), (4.35, 5.15), (6.85, 7.85)]
    for y0_v, y1_v in via_spans:
        ax_a.add_patch(Rectangle((2.55, y0_v), 0.42, y1_v - y0_v, fc=st.INK, ec="none", alpha=0.85))
        ax_a.add_patch(Rectangle((5.45, y0_v), 0.42, y1_v - y0_v, fc=st.INK, ec="none", alpha=0.85))
    ax_a.text(5.0, 10.25, "9 Vertical Via Levels (RV, VIA8–VIA1)\nwith z-Axis Retarded Mutual Inductance", ha="center", va="center", fontsize=5.3, color=st.INK)

    # (b) Per-Branch Physical Equivalent Circuit
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(0, 10); ax_b.set_ylim(0, 8.0); ax_b.axis("off")
    ax_b.set_title("(b) Pixel Branch + Foster RL + 1-Ring C", fontsize=7.0, fontweight="bold", pad=5)

    # Nodes i and j
    ax_b.scatter([0.7, 9.3], [4.6, 4.6], s=22, color=st.INK, zorder=6)
    ax_b.text(0.35, 4.10, "Node i", ha="center", fontsize=5.6, fontweight="bold")
    ax_b.text(9.65, 4.10, "Node j", ha="center", fontsize=5.6, fontweight="bold")

    # Series R_dc + R_s(1+j)sqrt(x)
    ax_b.plot([0.7, 1.35], [4.6, 4.6], color=st.INK, lw=0.9)
    st.draw_resistor(ax_b, (1.35, 4.6), (3.45, 4.6), color=st.INK, lw=0.95, amp=0.14)
    ax_b.text(2.40, 5.25, r"$R_{\mathrm{dc}} + R_s(1\!+\!j)\sqrt{x}$", ha="center", fontsize=5.5)

    # Series Foster RL proximity tank (R_prox || j*w*L_prox)
    ax_b.plot([3.45, 4.0], [4.6, 4.6], color=st.INK, lw=0.9)
    ax_b.plot([4.0, 4.0], [4.0, 5.2], color=st.ORANGE, lw=0.9)
    ax_b.plot([6.2, 6.2], [4.0, 5.2], color=st.ORANGE, lw=0.9)
    st.draw_resistor(ax_b, (4.0, 5.2), (6.2, 5.2), color=st.ORANGE, lw=0.95, amp=0.12)
    st.draw_inductor(ax_b, (4.0, 4.0), (6.2, 4.0), color=st.ORANGE, lw=0.95, amp=0.13, loops=3)
    ax_b.text(5.1, 5.75, r"$R_{\mathrm{prox}}$", ha="center", fontsize=5.6, color=st.ORANGE, fontweight="bold")
    ax_b.text(5.1, 3.25, r"$L_{\mathrm{prox}}$ (Foster RL)", ha="center", fontsize=5.5, color=st.ORANGE, fontweight="bold")

    # Series Self + Retarded Mutual Inductance
    ax_b.plot([6.2, 6.75], [4.6, 4.6], color=st.INK, lw=0.9)
    st.draw_inductor(ax_b, (6.75, 4.6), (8.75, 4.6), color=st.RED, lw=1.0, amp=0.15, loops=4)
    ax_b.plot([8.75, 9.3], [4.6, 4.6], color=st.INK, lw=0.9)
    ax_b.text(7.75, 5.30, r"$L_0,\, M_{ij} e^{-jkr}$", ha="center", fontsize=5.6, color=st.RED, fontweight="bold")

    # Parallel 1-ring lateral gap cap C_gm / C_ge above
    ax_b.plot([0.7, 0.7], [4.6, 6.55], color=st.BLUE, lw=0.8, ls="--")
    ax_b.plot([9.3, 9.3], [4.6, 6.55], color=st.BLUE, lw=0.8, ls="--")
    ax_b.plot([0.7, 3.8], [6.55, 6.55], color=st.BLUE, lw=0.8, ls="--")
    ax_b.plot([6.2, 9.3], [6.55, 6.55], color=st.BLUE, lw=0.8, ls="--")
    st.draw_capacitor(ax_b, (3.8, 6.55), (6.2, 6.55), color=st.BLUE, lw=0.95, gap=0.10, plate=0.22)
    ax_b.text(5.0, 7.50, r"1-Ring Lateral Gap $C_{gm}, C_{ge}$ (h/v)", ha="center", fontsize=5.6, color=st.BLUE, fontweight="bold")

    # Shunt inter-layer vertical capacitance down to layer k+1 / Si
    st.draw_capacitor(ax_b, (0.7, 4.6), (0.7, 1.8), color=st.BLUE, lw=0.95, gap=0.10, plate=0.22)
    st.draw_capacitor(ax_b, (9.3, 4.6), (9.3, 1.8), color=st.BLUE, lw=0.95, gap=0.10, plate=0.22)
    st.draw_ground(ax_b, (0.7, 1.65), color=st.INK, lw=0.85, w=0.35)
    st.draw_ground(ax_b, (9.3, 1.65), color=st.INK, lw=0.85, w=0.35)
    ax_b.text(5.0, 2.02, "Vertical Interface C (Area + Fringing + Empty)\nCascaded M10 → M1 → 3-D Si Substrate", ha="center", va="center", fontsize=5.4, color=st.BLUE)

    # Bottom badge for 341ch 1:1 scaling
    ax_b.add_patch(Rectangle((0.05, 0.12), 9.90, 0.98, fc="#eef4ff", ec=st.BLUE, lw=0.7))
    ax_b.text(5.0, 0.61, "Part B (v29, 341ch): Independent 1:1 Multiplier exp(Δ_q)\n130 Fil (h/v) + 60 Corner + 45 Via + 40 Lat. C + 66 Vert. C", ha="center", va="center", fontsize=4.95, color=st.BLUE, fontweight="bold")

    # (c) 2-D Rectangular Maxwell Init vs Fitted R_s / R_dc across metal tiers
    ax_c = fig.add_subplot(gs[0, 2])
    init_rows = summary["arms"]["v28_138p_init"]["phys_init_rows"]
    fit_rows = summary["arms"]["v28_138p_parta_fitted"]["phys_fitted_rows"]
    # Collapse dual-filament pairs cleanly into 6 metal tiers: M10, M9, M8, M7, M6-M2, M1
    tier_defs = [
        ("M10\n2.8μm", [0, 1]),
        ("M9\n3.4μm", [2, 3]),
        ("M8\n0.9μm", [4, 5]),
        ("M7\n0.22μm", [6]),
        ("M6–2\n0.22μm", [7]),
        ("M1\n0.18μm", [8]),
    ]
    labels = [t[0] for t in tier_defs]
    y_init = [np.mean([init_rows[i]["rs_over_rdc"] for i in idxs]) for _, idxs in tier_defs]
    y_fit = [np.mean([fit_rows[i]["rs_over_rdc"] for i in idxs]) for _, idxs in tier_defs]
    x = np.arange(len(labels))
    bw = 0.36
    ax_c.bar(x - bw / 2, y_init, bw, color=st.ORANGE, label="2-D Maxwell Init (0 step)", edgecolor=st.INK, lw=0.45)
    ax_c.bar(x + bw / 2, y_fit, bw, color=st.BLUE, label="Part A Fitted (138P)", edgecolor=st.INK, lw=0.45)
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.004, 3.2)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(labels, fontsize=5.7)
    ax_c.set_ylabel(r"AC-to-DC Ratio $R_s(35\,\mathrm{GHz}) / R_{\mathrm{dc}}$", fontsize=6.4)
    ax_c.set_title("(c) 2-D Maxwell Init vs. Fitted $R_s/R_{\\mathrm{dc}}$", fontsize=6.9, fontweight="bold", pad=5)
    ax_c.legend(loc="upper right", fontsize=5.6)
    st.clean_ax(ax_c, grid=True)

    st.save_fig(fig, OUT_FIG_DIR, "fig2_circuit_10l")


def build_fig3_emx_sparam(gallery: list[dict[str, Any]]) -> dict[str, Any]:
    """Fig. 3 (FLAGSHIP): 3-D EMX vs Part A (138P) vs Part A+B (v29, 341ch) across 4 unseen multi-layer circuits."""
    chosen_specs = [
        ("spiral_inductor", "v19_test_spiral_inductor_r5_010", "(a) Spiral Inductor"),
        ("coupled_transformer", "v19_test_coupled_transformer_r3_000", "(b) Coupled XFMR"),
        ("ground_cleared_xfmr", "v19_test_ground_cleared_xfmr_r4_010", "(c) GND-Cleared XFMR"),
        ("multilayer_3d_stack", "v19_test_multilayer_3d_stack_r4_010", "(d) Multi-Layer 3-D Stack"),
    ]
    by_id = {e["task_id"]: e for e in gallery}
    freqs = np.arange(1, 71, dtype=float)

    fig = plt.figure(figsize=(st.COL2, 5.20))
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(
        3, 4,
        height_ratios=[1.12, 1.32, 1.08],
        hspace=0.34, wspace=0.28,
        left=0.072, right=0.99, top=0.840, bottom=0.075,
    )

    # Top figure-wide legend with generous clearance above column titles
    leg_handles = [
        plt.Line2D([], [], color=st.INK, lw=1.5, label="3-D EMX (Reference)"),
        plt.Line2D([], [], color=st.DARK_GREY, lw=1.15, ls="--", label="Part A Fitted (138P, 0 CNN)"),
        plt.Line2D([], [], color=st.BLUE, lw=0.0, marker="o", ms=3.4, markerfacecolor="none", markeredgewidth=0.95, label="Part A+B Locked v29 (341ch 1:1) — S21"),
        plt.Line2D([], [], color=st.RED, lw=0.0, marker="s", ms=3.1, markerfacecolor="none", markeredgewidth=0.95, label="Part A+B Locked v29 (341ch 1:1) — S11"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.53, 0.992), ncol=2, fontsize=6.4, frameon=True)

    case_records: dict[str, Any] = {}
    for col, (fam, tid, title) in enumerate(chosen_specs):
        entry = by_id[tid]
        pk = "P0-P1" if "P0-P1" in entry["s_pairs"]["emx"] else list(entry["s_pairs"]["emx"].keys())[0]
        sp_emx = entry["s_pairs"]["emx"][pk]
        sp_pa = entry["s_pairs"]["v28_138p_parta_fitted"][pk]
        sp_v29 = entry["s_pairs"]["v29_138p_fullelem_cnn"][pk]
        m_pa = entry["metrics"]["v28_138p_parta_fitted"]
        m_v29 = entry["metrics"]["v29_138p_fullelem_cnn"]
        case_records[fam] = {
            "task_id": tid,
            "active_layers": entry["active_layers"],
            "n_ports": entry["n_ports"],
            "parta_mag_pct": m_pa["mag_pct"],
            "parta_phase_deg": m_pa["phase_deg"],
            "v29_mag_pct": m_v29["mag_pct"],
            "v29_phase_deg": m_v29["phase_deg"],
        }

        # Row 0: Layout drawing
        ax_lay = fig.add_subplot(gs[0, col])
        _draw_multilayer_layout(ax_lay, entry, title)

        # Row 1: Magnitude |S21| and |S11| in dB
        ax_m = fig.add_subplot(gs[1, col])
        s21_emx = _to_db(sp_emx["s21_re"], sp_emx["s21_im"])
        s21_pa = _to_db(sp_pa["s21_re"], sp_pa["s21_im"])
        s21_v29 = _to_db(sp_v29["s21_re"], sp_v29["s21_im"])
        s11_emx = _to_db(sp_emx["s11_re"], sp_emx["s11_im"])
        s11_pa = _to_db(sp_pa["s11_re"], sp_pa["s11_im"])
        s11_v29 = _to_db(sp_v29["s11_re"], sp_v29["s11_im"])

        ax_m.plot(freqs, s21_emx, color=st.INK, lw=1.45, zorder=3)
        ax_m.plot(freqs, s21_pa, color=st.DARK_GREY, lw=1.05, ls="--", zorder=2)
        ax_m.plot(freqs[EVERY5_IDX], s21_v29[EVERY5_IDX], ls="none", marker="o", ms=3.1, mfc="none", mec=st.BLUE, mew=0.9, zorder=5)

        ax_m.plot(freqs, s11_emx, color=st.INK, lw=1.15, alpha=0.75, zorder=3)
        ax_m.plot(freqs, s11_pa, color=st.ORANGE, lw=0.95, ls=":", zorder=2)
        ax_m.plot(freqs[EVERY5_IDX], s11_v29[EVERY5_IDX], ls="none", marker="s", ms=2.7, mfc="none", mec=st.RED, mew=0.85, zorder=5)

        y_lo = max(-42.0, np.floor(min(s21_emx.min(), s11_emx.min()) / 5.0) * 5.0 - 2.0)
        ax_m.set_ylim(y_lo, 2.0)
        ax_m.set_xlim(1, 70)
        ax_m.set_xticks([1, 20, 40, 60])
        if col == 0:
            ax_m.set_ylabel(r"$|S_{21}|, |S_{11}|$ (dB)")
        # Inline concise curve annotations (S21 vs S11) + error callout
        ax_m.text(
            0.04, 0.06,
            f"Part A: {m_pa['mag_pct']:.2f}%\nv29: {m_v29['mag_pct']:.2f}%",
            transform=ax_m.transAxes, fontsize=5.6, va="bottom", ha="left",
            bbox=dict(boxstyle="square,pad=0.18", fc="#ffffff", ec="#cccccc", lw=0.5, alpha=0.92),
        )
        st.clean_ax(ax_m, grid=True)

        # Row 2: Unwrapped Phase of S21 (deg)
        ax_p = fig.add_subplot(gs[2, col])
        ph_emx = _unwrap_deg(sp_emx["s21_re"], sp_emx["s21_im"])
        ph_pa = _unwrap_deg(sp_pa["s21_re"], sp_pa["s21_im"])
        ph_v29 = _unwrap_deg(sp_v29["s21_re"], sp_v29["s21_im"])

        ax_p.plot(freqs, ph_emx, color=st.INK, lw=1.45, zorder=3)
        ax_p.plot(freqs, ph_pa, color=st.DARK_GREY, lw=1.05, ls="--", zorder=2)
        ax_p.plot(freqs[EVERY5_IDX], ph_v29[EVERY5_IDX], ls="none", marker="o", ms=3.1, mfc="none", mec=st.BLUE, mew=0.9, zorder=5)
        ax_p.set_xlim(1, 70)
        ax_p.set_xticks([1, 20, 40, 60])
        ax_p.set_xlabel("Frequency (GHz)")
        if col == 0:
            ax_p.set_ylabel(r"$\angle S_{21}$ (deg)")
        ax_p.text(
            0.04, 0.07,
            f"Part A: {m_pa['phase_deg']:.1f}°\nv29: {m_v29['phase_deg']:.1f}°",
            transform=ax_p.transAxes, fontsize=5.6, va="bottom", ha="left",
            bbox=dict(boxstyle="square,pad=0.18", fc="#ffffff", ec="#cccccc", lw=0.5, alpha=0.92),
        )
        st.clean_ax(ax_p, grid=True)

    st.save_fig(fig, OUT_FIG_DIR, "fig3_emx_sparam")
    return case_records


def build_fig4_test1000_bench(summary: dict[str, Any]) -> None:
    """Fig. 4 (FLAGSHIP): Frozen Test 1,000 10-Type Grouped Bar Histograms + 1–70 GHz Error vs Frequency."""
    types = summary["types"]
    arms = summary["arms"]
    freqs = np.arange(1, 71, dtype=float)

    a_init = arms["v28_138p_init"]["test_20x20"]
    a_pa = arms["v28_138p_parta_fitted"]["test_20x20"]
    a_v28 = arms["v28_138p_d4unet64_cnn"]["test_20x20"]
    a_v29 = arms["v29_138p_fullelem_cnn"]["test_20x20"]

    fig = plt.figure(figsize=(st.COL2, 4.70))
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 1.0], hspace=0.56, wspace=0.22, left=0.075, right=0.985, top=0.92, bottom=0.085)

    x = np.arange(len(types))
    bw = 0.27
    x_lbls = [TYPE_SHORT_LABELS[t].replace("\n", " ") for t in types]

    # (a) 10-Type Magnitude Error (%)
    ax_a = fig.add_subplot(gs[0, 0])
    m0 = [a_init["by_type"][t]["median_mag_pct"] for t in types]
    m1 = [a_pa["by_type"][t]["median_mag_pct"] for t in types]
    m2 = [a_v29["by_type"][t]["median_mag_pct"] for t in types]
    ax_a.bar(x - bw, m0, bw, color=st.ORANGE, edgecolor=st.INK, lw=0.4, label=f"Part A Init (2-D Maxwell, {a_init['median_mag_pct']:.2f}%)")
    ax_a.bar(x,      m1, bw, color=st.DARK_GREY, edgecolor=st.INK, lw=0.4, label=f"Part A Fitted (138P, {a_pa['median_mag_pct']:.2f}%)")
    ax_a.bar(x + bw, m2, bw, color=st.BLUE, edgecolor=st.INK, lw=0.4, label=f"Part A+B Locked v29 (341ch, {a_v29['median_mag_pct']:.2f}%)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(x_lbls, fontsize=5.6, rotation=32, ha="right", rotation_mode="anchor")
    ax_a.set_ylabel(r"Median Magnitude Error $|\Delta |S||$ (%)")
    ax_a.set_title("(a) Test 1,000 Magnitude Error by Circuit Type", fontsize=7.0, fontweight="bold", pad=4)
    ax_a.set_ylim(0, max(m0) * 1.32)
    ax_a.legend(loc="upper right", fontsize=5.4)
    st.clean_ax(ax_a, grid=True)

    # (b) 10-Type Phase Error (deg)
    ax_b = fig.add_subplot(gs[0, 1])
    p0 = [a_init["by_type"][t]["median_phase_deg"] for t in types]
    p1 = [a_pa["by_type"][t]["median_phase_deg"] for t in types]
    p2 = [a_v29["by_type"][t]["median_phase_deg"] for t in types]
    ax_b.bar(x - bw, p0, bw, color=st.ORANGE, edgecolor=st.INK, lw=0.4, label=f"Part A Init ({a_init['median_phase_deg']:.2f}°)")
    ax_b.bar(x,      p1, bw, color=st.DARK_GREY, edgecolor=st.INK, lw=0.4, label=f"Part A Fitted ({a_pa['median_phase_deg']:.2f}°)")
    ax_b.bar(x + bw, p2, bw, color=st.BLUE, edgecolor=st.INK, lw=0.4, label=f"Part A+B v29 ({a_v29['median_phase_deg']:.2f}°)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(x_lbls, fontsize=5.6, rotation=32, ha="right", rotation_mode="anchor")
    ax_b.set_ylabel(r"Median Phase Error $|\Delta \angle S|$ (deg)")
    ax_b.set_title("(b) Test 1,000 Phase Error by Circuit Type", fontsize=7.0, fontweight="bold", pad=4)
    ax_b.set_ylim(0, max(p0) * 1.32)
    ax_b.legend(loc="upper right", fontsize=5.4)
    st.clean_ax(ax_b, grid=True)

    # (c) Broadband 1–70 GHz Magnitude Error vs Frequency
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.plot(freqs, a_init["per_freq_mag_median_pct"], color=st.ORANGE, lw=1.25, ls=":", label="Part A Init (2-D Maxwell)")
    ax_c.plot(freqs, a_pa["per_freq_mag_median_pct"], color=st.DARK_GREY, lw=1.35, ls="--", label="Part A Fitted (138P)")
    ax_c.plot(freqs, a_v28["per_freq_mag_median_pct"], color=st.VIOLET, lw=1.2, ls="-.", label="Part A+B Locked v28 (79ch)")
    ax_c.plot(freqs, a_v29["per_freq_mag_median_pct"], color=st.BLUE, lw=1.55, label="Part A+B Locked v29 (341ch)")
    ax_c.plot(freqs[EVERY5_IDX], np.asarray(a_v29["per_freq_mag_median_pct"])[EVERY5_IDX], ls="none", marker="o", ms=2.8, mfc="#ffffff", mec=st.BLUE, mew=0.85)
    ax_c.set_xlim(1, 70); ax_c.set_ylim(0, 6.2)
    ax_c.set_xlabel("Frequency (GHz)")
    ax_c.set_ylabel(r"Median $|\Delta |S||$ vs. 3-D EMX (%)")
    ax_c.set_title("(c) Broadband Magnitude Error vs. Frequency", fontsize=7.0, fontweight="bold", pad=4)
    ax_c.legend(loc="upper left", fontsize=5.6)
    st.clean_ax(ax_c, grid=True)

    # (d) Broadband 1–70 GHz Phase Error vs Frequency
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.plot(freqs, a_init["per_freq_phase_median_deg"], color=st.ORANGE, lw=1.25, ls=":", label="Part A Init (2-D Maxwell)")
    ax_d.plot(freqs, a_pa["per_freq_phase_median_deg"], color=st.DARK_GREY, lw=1.35, ls="--", label="Part A Fitted (138P)")
    ax_d.plot(freqs, a_v28["per_freq_phase_median_deg"], color=st.VIOLET, lw=1.2, ls="-.", label="Part A+B Locked v28 (79ch)")
    ax_d.plot(freqs, a_v29["per_freq_phase_median_deg"], color=st.BLUE, lw=1.55, label="Part A+B Locked v29 (341ch)")
    ax_d.plot(freqs[EVERY5_IDX], np.asarray(a_v29["per_freq_phase_median_deg"])[EVERY5_IDX], ls="none", marker="o", ms=2.8, mfc="#ffffff", mec=st.BLUE, mew=0.85)
    ax_d.set_xlim(1, 70); ax_d.set_ylim(0, 15.5)
    ax_d.set_xlabel("Frequency (GHz)")
    ax_d.set_ylabel(r"Median $|\Delta \angle S|$ vs. 3-D EMX (deg)")
    ax_d.set_title("(d) Broadband Phase Error vs. Frequency", fontsize=7.0, fontweight="bold", pad=4)
    ax_d.legend(loc="upper left", fontsize=5.6)
    st.clean_ax(ax_d, grid=True)

    st.save_fig(fig, OUT_FIG_DIR, "fig4_test1000_bench")


def build_fig5_partc_gds_lna(pc: dict[str, Any]) -> None:
    """Fig. 5 (Single-Column): Part C Differentiable G/D/S Pixelated Optimization + Post-Layout EMX+Spectre Check."""
    fig = plt.figure(figsize=(st.COL1, 3.65))
    fig.patch.set_facecolor("#ffffff")
    gs_top = fig.add_gridspec(1, 3, left=0.06, right=0.98, top=0.93, bottom=0.66, wspace=0.14)
    gs_bot = fig.add_gridspec(2, 1, left=0.17, right=0.97, top=0.58, bottom=0.10, hspace=0.34)

    # Top row: 3 synthesized 30x30 G / D / S pixel layouts
    last_blocks = pc["steps"][-1]["blocks"]
    ports_cfg = pc["ports"]
    for idx, (blk, lbl) in enumerate([("gate", "Gate (30×30)"), ("drain", "Drain (30×30)"), ("source", "Source (30×30)")]):
        ax = fig.add_subplot(gs_top[0, idx])
        hard = np.asarray(last_blocks[blk]["hard"], dtype=float)  # [3, 30, 30]: M10, M9, VIA9
        m10, m9, v9 = hard[0], hard[1], hard[2]
        ax.add_patch(Rectangle((-0.5, -0.5), 30, 30, fc=st.BG_EMPTY, ec=st.INK, lw=0.65, zorder=0))
        for r, c in np.argwhere(m9 > 0.5):
            ax.add_patch(Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fc=st.RED, ec="none", alpha=0.80, zorder=2))
        for r, c in np.argwhere(m10 > 0.5):
            ax.add_patch(Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fc=st.BLUE, ec="none", alpha=0.88, zorder=3))
        v_pts = np.argwhere(v9 > 0.5)
        if len(v_pts):
            ax.scatter(v_pts[:, 1], v_pts[:, 0], s=4.5, marker="s", fc="#ffffff", ec=st.INK, lw=0.5, zorder=4)
        for pt in ports_cfg[blk]:
            clr_p = st.GREEN if pt["layer"] == "GND" else st.VIOLET
            ax.scatter([pt["c"]], [pt["r"]], s=10.0, marker="o", fc=clr_p, ec="#ffffff", lw=0.45, zorder=5)
        ax.set_xlim(-0.6, 29.6); ax.set_ylim(29.6, -0.6); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(lbl, fontsize=6.1, fontweight="bold", pad=2.5)

    # Bottom panels: Broadband 1-70 GHz Transducer Gain G_T (dB) and Noise Figure NF (dB)
    freqs = np.asarray(pc["freqs_ghz"], dtype=float)
    ev0 = pc["emx_verification"]["step0"]
    evf = pc["emx_verification"]["final"]
    bf = pc["broadband_final"]
    idx5 = np.arange(4, len(freqs), 5)

    # Gain panel
    ax_g = fig.add_subplot(gs_bot[0, 0])
    ax_g.axvline(30.0, color=st.LGREY, lw=0.9, ls=":", zorder=1)
    ax_g.plot(freqs, ev0["emx_gt_db"], color=st.DARK_GREY, lw=1.0, ls="--", label="Step-0 Init (EMX+Spectre)")
    ax_g.plot(freqs, evf["emx_gt_db"], color=st.INK, lw=1.45, label="Final Opt. (3-D EMX+Spectre)")
    ax_g.plot(freqs[idx5], np.asarray(bf["sp_gt_db"])[idx5], ls="none", marker="o", ms=3.0, mfc="none", mec=st.BLUE, mew=0.9, label="Final Opt. (Surrogate+Spectre)")
    ax_g.set_xlim(1, 70); ax_g.set_ylim(-32, 16)
    ax_g.set_ylabel(r"Gain $G_T$ (dB)")
    ax_g.annotate(
        f"30 GHz: {evf['at_30g']['emx_spectre']['gt_db']:.2f} dB\n(Δ={evf['at_30g']['abs_diff_30g']['gt_db']:.2f} dB)",
        xy=(30.0, evf["at_30g"]["emx_spectre"]["gt_db"]),
        xytext=(39.0, -11.5),
        fontsize=5.6, fontweight="bold", color=st.BLUE,
        arrowprops=dict(arrowstyle="->", color=st.BLUE, lw=0.75),
    )
    ax_g.legend(loc="lower left", fontsize=5.3)
    st.clean_ax(ax_g, grid=True)

    # NF panel
    ax_n = fig.add_subplot(gs_bot[1, 0])
    ax_n.axvline(30.0, color=st.LGREY, lw=0.9, ls=":", zorder=1)
    ax_n.plot(freqs, ev0["emx_nf50_db"], color=st.DARK_GREY, lw=1.0, ls="--")
    ax_n.plot(freqs, evf["emx_nf50_db"], color=st.INK, lw=1.45)
    ax_n.plot(freqs[idx5], np.asarray(bf["sp_nf50_db"])[idx5], ls="none", marker="o", ms=3.0, mfc="none", mec=st.BLUE, mew=0.9)
    ax_n.set_xlim(1, 70); ax_n.set_ylim(0, 20)
    ax_n.set_xlabel("Frequency (GHz)")
    ax_n.set_ylabel("Noise Figure (dB)")
    ax_n.annotate(
        f"30 GHz NF: {evf['at_30g']['emx_spectre']['nf50_db']:.2f} dB\n(μ={evf['at_30g']['emx_spectre']['mu_stab']:.2f} > 1)",
        xy=(30.0, evf["at_30g"]["emx_spectre"]["nf50_db"]),
        xytext=(38.0, 9.5),
        fontsize=5.6, fontweight="bold", color=st.GREEN,
        arrowprops=dict(arrowstyle="->", color=st.GREEN, lw=0.75),
    )
    st.clean_ax(ax_n, grid=True)

    st.save_fig(fig, OUT_FIG_DIR, "fig5_partc_gds_lna")


def main() -> None:
    st.init_style()
    summary = json.loads(V28_SUMMARY_P.read_text())
    gallery = json.loads(V28_GALLERY_P.read_text())
    manifest = json.loads(LOCKED_MANIFEST_P.read_text())
    partc = json.loads(PARTC_REPORT_P.read_text())

    a_init = summary["arms"]["v28_138p_init"]["test_20x20"]
    a_pa = summary["arms"]["v28_138p_parta_fitted"]["test_20x20"]
    a_v28 = summary["arms"]["v28_138p_d4unet64_cnn"]["test_20x20"]
    a_v29 = summary["arms"]["v29_138p_fullelem_cnn"]["test_20x20"]
    pc_emx_fin = partc["emx_verification"]["final"]["at_30g"]["emx_spectre"]
    pc_surr_fin = partc["emx_verification"]["final"]["at_30g"]["surrogate_spectre"]
    pc_emx_0 = partc["emx_verification"]["step0"]["at_30g"]["emx_spectre"]
    pc_diff = partc["emx_verification"]["final"]["at_30g"]["abs_diff_30g"]

    numbers: dict[str, Any] = {
        "n_train": summary["dataset_counts"]["train_3000"],
        "n_val": summary["dataset_counts"]["val_20x20"],
        "n_test": summary["dataset_counts"]["test_20x20"],
        "v28_sha12": manifest["v28_locked"]["module_sha256_12"],
        "v29_sha12": manifest["v29_locked"]["module_sha256_12"],
        "v28_ckpt_sha12": manifest["v28_locked"]["checkpoint_sha256_12"],
        "v29_ckpt_sha12": manifest["v29_locked"]["checkpoint_sha256_12"],
        "parta_init_ds_med": round(a_init["median_dS_pct"], 3),
        "parta_init_ds_mean": round(a_init["mean_dS_pct"], 3),
        "parta_init_mag_med": round(a_init["median_mag_pct"], 3),
        "parta_init_mag_mean": round(a_init["mean_mag_pct"], 3),
        "parta_init_mag_db": round(a_init["median_mag_db"], 3),
        "parta_init_phase_med": round(a_init["median_phase_deg"], 2),
        "parta_init_phase_mean": round(a_init["mean_phase_deg"], 2),
        "parta_fit_ds_med": round(a_pa["median_dS_pct"], 3),
        "parta_fit_ds_mean": round(a_pa["mean_dS_pct"], 3),
        "parta_fit_mag_med": round(a_pa["median_mag_pct"], 3),
        "parta_fit_mag_mean": round(a_pa["mean_mag_pct"], 3),
        "parta_fit_mag_db": round(a_pa["median_mag_db"], 3),
        "parta_fit_phase_med": round(a_pa["median_phase_deg"], 2),
        "parta_fit_phase_mean": round(a_pa["mean_phase_deg"], 2),
        "v28_test_ds_med": round(a_v28["median_dS_pct"], 3),
        "v28_test_ds_mean": round(a_v28["mean_dS_pct"], 3),
        "v28_test_p90": round(a_v28["p90_dS_pct"], 3),
        "v28_test_mag_med": round(a_v28["median_mag_pct"], 3),
        "v28_test_mag_mean": round(a_v28["mean_mag_pct"], 3),
        "v28_test_mag_db": round(a_v28["median_mag_db"], 3),
        "v28_test_phase_med": round(a_v28["median_phase_deg"], 2),
        "v28_test_phase_mean": round(a_v28["mean_phase_deg"], 2),
        "v28_imz_1_30": round(a_v28["rel_ImZ_1_30_med_pct"], 2),
        "v28_rez_1_30": round(a_v28["rel_ReZ_1_30_med_pct"], 2),
        "v29_test_ds_med": round(a_v29["median_dS_pct"], 3),
        "v29_test_ds_mean": round(a_v29["mean_dS_pct"], 3),
        "v29_test_p90": round(a_v29["p90_dS_pct"], 3),
        "v29_test_mag_med": round(a_v29["median_mag_pct"], 3),
        "v29_test_mag_mean": round(a_v29["mean_mag_pct"], 3),
        "v29_test_mag_db": round(a_v29["median_mag_db"], 3),
        "v29_test_phase_med": round(a_v29["median_phase_deg"], 2),
        "v29_test_phase_mean": round(a_v29["mean_phase_deg"], 2),
        "v29_imz_1_30": round(a_v29["rel_ImZ_1_30_med_pct"], 2),
        "v29_rez_1_30": round(a_v29["rel_ReZ_1_30_med_pct"], 2),
        "v29_train300_ds_med": round(manifest["v29_locked"]["train_300"]["median_dS_pct"], 3),
        "v29_train300_mag_med": round(manifest["v29_locked"]["train_300"]["median_mag_pct"], 3),
        "v29_val250_ds_med": round(manifest["v29_locked"]["val_250"]["median_dS_pct"], 3),
        "v29_fd19_max_err": manifest["v29_locked"]["fd19_max_rel_err"],
        "v28_fd19_max_err": manifest["v28_locked"]["fd19_max_rel_err"],
        "partc_bare_gt_db": round(partc["bare_cs_30g"]["gt_db"], 2),
        "partc_bare_mu": round(partc["bare_cs_30g"]["mu_stab"], 3),
        "partc_step0_gt_db": round(pc_emx_0["gt_db"], 2),
        "partc_step0_nf_db": round(pc_emx_0["nf50_db"], 2),
        "partc_emx_gt_db": round(pc_emx_fin["gt_db"], 2),
        "partc_emx_nf_db": round(pc_emx_fin["nf50_db"], 2),
        "partc_emx_s11_db": round(pc_emx_fin["s11_db"], 2),
        "partc_emx_s22_db": round(pc_emx_fin["s22_db"], 2),
        "partc_emx_mu": round(pc_emx_fin["mu_stab"], 2),
        "partc_surr_gt_db": round(pc_surr_fin["gt_db"], 2),
        "partc_surr_nf_db": round(pc_surr_fin["nf50_db"], 2),
        "partc_dgt_db": round(pc_diff["gt_db"], 2),
        "partc_dnf_db": round(pc_diff["nf50_db"], 2),
    }

    build_fig1_framework(numbers)
    build_fig2_circuit_10l(summary)
    fig3_cases = build_fig3_emx_sparam(gallery)
    build_fig4_test1000_bench(summary)
    build_fig5_partc_gds_lna(partc)

    numbers["fig3_cases"] = fig3_cases
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_FIG_DIR / "paper_numbers.json").write_text(json.dumps(numbers, indent=2))
    print(f"Generated 5 IEEEtran PDF/PNG figures + paper_numbers.json -> {OUT_FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
