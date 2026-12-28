#!/usr/bin/env python3
"""Generate 6 publication-grade IEEE double-column figures from paper_metrics.json.

Outputs both vector PDF (fonttype=42) and 300-DPI PNG into:
  D:/cs研究/submissions/iwqos2027/figures/
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "paper_metrics.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Global IEEE publication styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#333333",
    "grid.color": "#D5D8DC",
    "grid.linewidth": 0.55,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})

# Low-saturation colorblind-safe academic palette (Okabe-Ito / Tol Muted inspired)
COLORS = {
    "fcfs": "#7F8C8D",             # neutral slate
    "autellix_nopreempt": "#6C3483", # muted plum
    "mars": "#C05621",             # muted terracotta
    "concur": "#117A65",           # muted teal
    "thunderagent": "#B7950B",     # muted ochre
    "v8": "#1B4F72",               # deep navy (Horizon)
    "v8_ord": "#5DADE2",           # sky blue
    "req_gate_ord_resid": "#D9822B", # warm amber
    "bad": "#B03A2E",              # muted brick red
    "bg_soft": "#F4F6F7",
}

HATCHES = {
    "fcfs": "",
    "autellix_nopreempt": "//",
    "mars": "\\\\",
    "concur": "..",
    "thunderagent": "xx",
    "v8": "",
}

LABEL_MAP = {
    "fcfs": "FCFS",
    "autellix_nopreempt": "Autellix",
    "mars": "MARS",
    "concur": "CONCUR",
    "thunderagent": "ThunderAgent",
    "v8": "Horizon (Ours)",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf = FIG_DIR / f"{name}.pdf"
    png = FIG_DIR / f"{name}.png"
    fig.savefig(pdf, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED {pdf.name} & {png.name} ({png.stat().st_size / 1024:.0f} KB)")


def fig1_step_inflation(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(3.35, 1.95))
    probe = data["hardware_step_probe"]
    models = ["Qwen3-30B-A3B\n(MoE, TP2)", "Llama-3.1-8B\n(Dense, TP1)"]
    pure = [probe["moe_30b_tp2"]["pure_decode_ms"], probe["dense_8b_tp1"]["pure_decode_ms"]]
    mixed = [probe["moe_30b_tp2"]["mixed_8k_ms"], probe["dense_8b_tp1"]["mixed_8k_ms"]]
    ratios = [probe["moe_30b_tp2"]["ratio"], probe["dense_8b_tp1"]["ratio"]]

    x = np.arange(len(models))
    w = 0.34
    ax.bar(x - w / 2, pure, width=w, color="#117A65", edgecolor="#2C3E50", linewidth=0.55, label="Pure decode step")
    ax.bar(x + w / 2, mixed, width=w, color="#B03A2E", edgecolor="#2C3E50", linewidth=0.55, hatch="//", label="Mixed (+8K prefill)")
    for i in range(len(models)):
        ax.text(x[i] - w / 2, pure[i] + 28, f"{pure[i]:.1f}", ha="center", va="bottom", fontsize=7.0, color="#145A32", fontweight="bold")
        ax.text(x[i] + w / 2, mixed[i] + 28, f"{mixed[i]:.0f} ms\n({ratios[i]:.1f}×)", ha="center", va="bottom", fontsize=7.0, color="#78281F", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7.5)
    ax.set_ylabel("Iteration Latency (ms)", fontsize=7.8)
    ax.set_ylim(0, 1620)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=7.0)
    save_fig(fig, "fig1_step_inflation")


def fig2_scheduling_gap(data: dict) -> None:
    branch_cells = [
        ("MoE\nTree", "moe_tree_search"),
        ("MoE\nDeepRes", "moe_deep_research"),
        ("MoE\nMWave", "moe_dr_multiwave"),
        ("8B\nTree", "8b_tree_search"),
        ("8B\nDeepRes", "8b_deep_research"),
        ("8B\nMWave", "8b_dr_multiwave"),
    ]
    fig, ax = plt.subplots(figsize=(3.50, 2.12))
    arms = [
        ("v8_ord", "Queue-Only", COLORS["v8_ord"], "//"),
        ("req_gate_ord_resid", "Req-Level Gate", COLORS["req_gate_ord_resid"], ".."),
        ("v8", "Program-Level Gate (Horizon)", COLORS["v8"], ""),
    ]
    x = np.arange(len(branch_cells))
    w = 0.255
    for j, (key, label, color, hatch) in enumerate(arms):
        vals = [
            data["standalone6"][cell_key]["arms"][key]["mean"]
            / data["standalone6"][cell_key]["arms"]["fcfs"]["mean"]
            for _, cell_key in branch_cells
        ]
        ax.bar(
            x + (j - 1) * w, vals, width=w,
            color=color, edgecolor="#2C3E50", linewidth=0.45,
            hatch=hatch, label=label, zorder=3,
        )
    ax.axvline(2.5, color="#BDC3C7", linestyle=":", linewidth=0.8, zorder=1)
    ax.axhline(1.0, color="#444444", linestyle="--", linewidth=0.9, label="FCFS (1.0)", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in branch_cells], fontsize=6.6)
    ax.set_ylabel("Norm. Mean Program JCT", fontsize=7.6)
    ax.set_ylim(0, 1.32)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.01),
        ncol=2, frameon=False, fontsize=6.5, columnspacing=0.9, handlelength=1.4,
    )
    save_fig(fig, "fig2_scheduling_gap")


def fig1_motivation(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1.0, 1.38], "wspace": 0.28}
    )

    # (a) Chunked-prefill step inflation
    probe = data["hardware_step_probe"]
    models = ["Qwen3-30B-A3B\n(MoE, TP2)", "Llama-3.1-8B\n(Dense, TP1)"]
    pure = [probe["moe_30b_tp2"]["pure_decode_ms"], probe["dense_8b_tp1"]["pure_decode_ms"]]
    mixed = [probe["moe_30b_tp2"]["mixed_8k_ms"], probe["dense_8b_tp1"]["mixed_8k_ms"]]
    ratios = [probe["moe_30b_tp2"]["ratio"], probe["dense_8b_tp1"]["ratio"]]

    x = np.arange(len(models))
    w = 0.34
    ax1.bar(x - w / 2, pure, width=w, color="#117A65", edgecolor="#2C3E50", linewidth=0.5, label="Pure decode step")
    ax1.bar(x + w / 2, mixed, width=w, color="#B03A2E", edgecolor="#2C3E50", linewidth=0.5, hatch="//", label="Mixed (+8K prefill)")
    for i in range(len(models)):
        ax1.text(x[i] - w / 2, pure[i] + 28, f"{pure[i]:.1f}", ha="center", va="bottom", fontsize=6.9, color="#145A32", fontweight="bold")
        ax1.text(x[i] + w / 2, mixed[i] + 28, f"{mixed[i]:.0f} ms\n({ratios[i]:.1f}×)", ha="center", va="bottom", fontsize=6.9, color="#78281F", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel("Iteration Latency (ms)")
    ax1.set_ylim(0, 1590)
    ax1.yaxis.grid(True, zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Chunked-Prefill Step Inflation", loc="left", pad=6)
    ax1.legend(loc="upper left", frameon=False)

    # (b) Normalized Mean JCT gap between queue-only, request-level gate, and Horizon (program-level gate)
    # Show 4 representative workloads from main/standalone6 where both ordering and program scope are isolated
    specs = [
        ("Llama-70B\nAll-6", data["mixed_ablations"]["llama70b_all6"]["arms"]),
        ("MoE-30B\nDeepRes", data["standalone6"]["moe_deep_research"]["arms"]),
        ("Llama-8B\nDeepRes", data["standalone6"]["8b_deep_research"]["arms"]),
        ("Llama-8B\nTreeSearch", data["standalone6"]["8b_tree_search"]["arms"]),
    ]
    labels = [s[0] for s in specs]
    arm_keys = ["fcfs", "v8_ord", "req_gate_ord_resid", "v8"]
    arm_labels = ["FCFS", "Queue-Only\n(No Gate)", "Req-Level\nGate", "Horizon\n(Prog. Gate)"]
    arm_colors = [COLORS["fcfs"], COLORS["v8_ord"], COLORS["req_gate_ord_resid"], COLORS["v8"]]
    arm_hatches = ["", "//", "..", ""]

    xb = np.arange(len(specs))
    wb = 0.19
    offsets = np.linspace(-1.5 * wb, 1.5 * wb, 4)
    for j, ak in enumerate(arm_keys):
        vals = [s[1][ak]["mean"] / s[1]["fcfs"]["mean"] for s in specs]
        bars = ax2.bar(
            xb + offsets[j], vals, width=wb,
            color=arm_colors[j], edgecolor="#2C3E50", linewidth=0.45,
            hatch=arm_hatches[j], label=arm_labels[j].replace("\n", " "),
        )
        if ak == "v8":
            for i, b in enumerate(bars):
                pct = (vals[i] - 1.0) * 100.0
                ax2.text(
                    b.get_x() + b.get_width() / 2 + 0.02, vals[i] + 0.032,
                    f"{pct:.0f}%", ha="center", va="bottom",
                    fontsize=5.8, fontweight="bold", color=COLORS["v8"],
                    bbox=dict(boxstyle="round,pad=0.07", fc="#FFFFFF", ec="none", alpha=0.92),
                    zorder=6,
                )
    ax2.axhline(1.0, color="#555555", linestyle=":", linewidth=0.8, zorder=1)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Normalized Mean JCT (FCFS = 1.0)")
    ax2.set_ylim(0, 1.24)
    ax2.yaxis.grid(True, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Why Queue Order or Request Gating Falls Short", loc="left", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, columnspacing=1.0, handlelength=1.4)

    save_fig(fig, "fig1_motivation")


def fig2_architecture(_data: dict) -> None:
    fig = plt.figure(figsize=(7.16, 2.75))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=1.0, r=1.1, ls="-"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.25,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2
        )
        ax.add_patch(p)
        return p

    def arrow(x1, y1, x2, y2, color="#2C3E50", lw=1.05, style="-|>", ls="-", rad=0.0):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style, mutation_scale=9.5,
            linewidth=lw, color=color, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}", zorder=4
        )
        ax.add_patch(a)

    # Outer frame labels (3 clean zones)
    box(1.0, 2.0, 25.0, 33.8, "#F8F9FA", "#95A5A6", lw=0.8, ls="--", r=1.2)
    ax.text(13.5, 34.4, "1. Engine Admission & Queues", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#2C3E50")

    box(28.2, 2.0, 36.2, 33.8, "#F4F8FB", "#1B4F72", lw=0.9, ls="--", r=1.2)
    ax.text(46.3, 34.4, "2. AsyncScheduler Iteration Loop", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1B4F72")

    box(66.6, 2.0, 32.4, 33.8, "#F7FAF8", "#117A65", lw=0.8, ls="--", r=1.2)
    ax.text(82.8, 34.4, "3. Horizon Control Plane (CPU)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#117A65")

    # Zone 1: Incoming Programs & Unified Waiting Queue
    box(2.5, 24.4, 22.0, 7.6, "#FFFFFF", "#5D6D7E", lw=0.85, r=0.8)
    ax.text(13.5, 29.8, "Active Agent Programs", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1C2833")
    # Small DAG visual inside
    dag_nodes = [(6.5, 26.8), (11.5, 28.0), (11.5, 25.6), (16.5, 26.8), (20.8, 26.8)]
    for (nx, ny) in dag_nodes:
        ax.add_patch(plt.Circle((nx, ny), 0.78, fc="#D6EAF8", ec="#1B4F72", lw=0.7, zorder=5))
    for (i, j) in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]:
        ax.plot([dag_nodes[i][0], dag_nodes[j][0]], [dag_nodes[i][1], dag_nodes[j][1]], color="#1B4F72", lw=0.7, zorder=4)
    ax.text(13.5, 22.9, r"Metadata: $\mathrm{prog\_id},\, N_{\mathrm{new}},\, s \in \{0,1\}$", ha="center", va="center", fontsize=5.7, color="#34495E",
            bbox=dict(boxstyle="round,pad=0.12", fc="#F8F9FA", ec="none", alpha=0.95), zorder=6)

    # Grammar-ready secondary queue badge
    box(2.5, 16.0, 22.0, 5.2, "#FEF9E7", "#B7950B", lw=0.75, r=0.7)
    ax.text(13.5, 19.2, "Grammar-Ready Requests", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#7D6608")
    ax.text(13.5, 17.1, "Merged from secondary JSON queue", ha="center", va="center", fontsize=5.8, color="#7D6608")

    # Unified Waiting Queue grouped by W_P^pf
    box(2.5, 4.3, 22.0, 9.6, "#FFFFFF", "#1B4F72", lw=0.9, r=0.8)
    ax.text(13.5, 12.1, r"Unified Waiting Queue $\mathcal{W}$", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1B4F72")
    ax.text(13.5, 10.1, r"Grouped by $P$, sorted by $W_P^{\mathrm{pf}}$", ha="center", va="center", fontsize=6.0, color="#34495E")
    # Queue slots (color coded by program)
    slot_specs = [(4.2, "#1B4F72", "P1"), (8.8, "#1B4F72", "P1"), (13.4, "#117A65", "P2"), (18.0, "#C05621", "P3")]
    for sx, sc, st in slot_specs:
        box(sx, 5.4, 3.8, 3.0, sc, "#FFFFFF", lw=0.4, r=0.4)
        ax.text(sx + 1.9, 6.9, st, ha="center", va="center", fontsize=6.0, fontweight="bold", color="#FFFFFF", zorder=5)

    arrow(13.5, 22.3, 13.5, 21.4, color="#7D6608", lw=0.8)
    arrow(13.5, 15.8, 13.5, 14.1, color="#1B4F72", lw=0.9)

    # Zone 2: Running Set Split (Active Decodes vs Deferred Prefills)
    box(30.0, 21.5, 32.6, 10.5, "#EBF5FB", "#1B4F72", lw=0.9, r=0.8)
    ax.text(46.3, 30.1, r"Active Decodes $\mathcal{D} \subset \mathcal{R}$  (HBM resident)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1B4F72")
    for idx, (lbl, wc) in enumerate([("P1 (d)", "#1B4F72"), ("P2 (d)", "#117A65"), ("P4 (d)", "#2E86C1")]):
        bx = 31.8 + idx * 10.0
        box(bx, 25.0, 8.6, 3.2, wc, "#FFFFFF", lw=0.4, r=0.45)
        ax.text(bx + 4.3, 26.6, lbl, ha="center", va="center", fontsize=6.1, color="#FFFFFF", fontweight="bold", zorder=5)
    ax.text(46.3, 23.0, "Advance every GPU forward pass", ha="center", va="center", fontsize=5.9, color="#1B4F72")

    # Deferred Prefills Track (hidden with HBM KV kept)
    box(30.0, 9.8, 32.6, 9.8, "#FDEDEC", "#B03A2E", lw=0.9, ls="--", r=0.8)
    ax.text(46.3, 17.7, r"Deferred Prefills $G$  (temporarily hidden)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#78281F")
    for idx, lbl in enumerate(["P3 chunk", "P5 new"]):
        bx = 32.8 + idx * 14.0
        box(bx, 13.0, 12.2, 3.0, "#FFFFFF", "#B03A2E", lw=0.7, r=0.45)
        ax.text(bx + 6.1, 14.5, lbl, ha="center", va="center", fontsize=6.0, color="#78281F", fontweight="bold", zorder=5)
    ax.text(46.3, 11.1, "HBM KV retained; zero recomputation on resume", ha="center", va="center", fontsize=5.8, color="#78281F")

    # Native super().schedule() bar
    box(30.0, 3.6, 32.6, 4.4, "#E8F6F3", "#117A65", lw=0.9, r=0.7)
    ax.text(46.3, 5.8, r"$\mathtt{super().schedule()}$ $\rightarrow$ Restore $G$ & slot cap in $\mathtt{finally}$", ha="center", va="center", fontsize=5.25, fontweight="bold", color="#0E6251")

    arrow(24.7, 9.1, 29.8, 13.8, color="#1B4F72", lw=0.9)
    arrow(24.7, 9.6, 29.8, 25.0, color="#117A65", lw=0.9, rad=-0.06)
    # Connect Running Set to super().schedule() along left/right gutters (never crossing text!)
    arrow(30.0, 23.0, 30.0, 6.2, color="#1B4F72", lw=0.85, rad=0.14)
    arrow(62.6, 13.5, 62.6, 6.2, color="#B03A2E", lw=0.8, ls="--", rad=-0.16)

    # Zone 3: Horizon Control Plane (mini survival plot + W_P + Horizon test)
    box(68.2, 19.6, 29.2, 12.6, "#FFFFFF", "#117A65", lw=0.85, r=0.8)
    ax.text(82.8, 30.6, "Online 4-Level Survival Estimator", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#0E6251")
    # Embedded miniature KM + Pareto(2) curve
    inset = fig.add_axes([0.708, 0.562, 0.238, 0.195])
    t = np.linspace(0, 10, 200)
    t_safe = np.maximum(t, 1e-6)
    s_km = np.where(t < 6.0, 1.0 - 0.11 * t - 0.015 * np.sin(3.5 * t) * (t < 5.5), 0.34 * (6.0 / t_safe) ** 2)
    s_km = np.clip(s_km, 0.05, 1.0)
    inset.step(t[t <= 6.0], s_km[t <= 6.0], where="post", color="#1B4F72", lw=1.25, label="KM")
    inset.plot(t[t >= 6.0], s_km[t >= 6.0], color="#C05621", lw=1.25, ls="--", label="Pareto(2)")
    mask = t >= 2.8
    inset.fill_between(t[mask], 0, s_km[mask], color="#5DADE2", alpha=0.28)
    inset.axvline(2.8, color="#2C3E50", lw=0.7, ls=":")
    inset.text(3.0, 0.86, r"$a$", fontsize=6.0, color="#2C3E50")
    inset.text(4.8, 0.20, r"$m(a)$", fontsize=5.8, color="#1B4F72", fontweight="bold")
    inset.text(7.2, 0.42, "Pareto(2)", fontsize=5.3, color="#C05621")
    inset.set_xlim(0, 10)
    inset.set_ylim(0, 1.08)
    inset.set_xticks([])
    inset.set_yticks([0, 1])
    inset.tick_params(axis="y", labelsize=5.2, length=1.8, pad=1.5)
    inset.set_ylabel(r"$S(t)$", fontsize=5.6, labelpad=1)
    inset.spines["top"].set_visible(False)
    inset.spines["right"].set_visible(False)
    inset.spines["left"].set_linewidth(0.5)
    inset.spines["bottom"].set_linewidth(0.5)

    # Phase Aggregation Box
    box(68.2, 11.4, 29.2, 6.4, "#FFFFFF", "#1B4F72", lw=0.85, r=0.8)
    ax.text(82.8, 16.0, r"Phase Remaining Time $W_P$", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#1B4F72")
    ax.text(82.8, 13.4, r"$W_P = \sum L_p s_{\mathrm{tok}} + \max\, m(a_r)\, t_d$", ha="center", va="center", fontsize=6.2, color="#1C2833")

    # Horizon Gate Box
    box(68.2, 3.6, 29.2, 6.2, "#EBF5FB", "#1B4F72", lw=0.95, r=0.8)
    ax.text(82.8, 8.0, "Lookahead Deferral Gate", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#1B4F72")
    ax.text(82.8, 5.4, r"Hold $v$ iff $\exists k:\; U(T_{d,k})\cdot T_p(v) > T_{d,k}$", ha="center", va="center", fontsize=6.2, color="#1C2833")

    arrow(82.8, 19.4, 82.8, 18.0, color="#117A65", lw=0.9)
    arrow(82.8, 11.2, 82.8, 10.0, color="#1B4F72", lw=0.9)
    # Feedback arrow from control plane back to deferred set & queue
    arrow(68.0, 6.7, 62.9, 13.0, color="#B03A2E", lw=0.95, rad=-0.08)
    ax.text(65.5, 8.5, "hold $G$", ha="center", va="center", fontsize=5.1, color="#B03A2E", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.09", fc="#FFFFFF", ec="none", alpha=0.95), zorder=6)
    # Completion feedback arrow from super().schedule() back to KM estimator
    arrow(62.8, 26.8, 68.0, 26.8, color="#117A65", lw=0.85, ls="--")
    ax.text(65.4, 28.6, r"$Y_r,\, a_d$", ha="center", va="center", fontsize=5.2, color="#0E6251",
            bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.9), zorder=6)

    save_fig(fig, "fig2_architecture")


def fig3_main_e2e(data: dict) -> None:
    fig, axes = plt.subplots(
        1, 4, figsize=(7.16, 2.72),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 0.85], "wspace": 0.22},
        sharey=False,
    )
    policies = ["fcfs", "autellix_nopreempt", "mars", "concur", "thunderagent", "v8"]
    models = [
        ("Llama-3.3-70B\n(8×A800, TP8)", "llama70b"),
        ("Qwen3-30B-A3B\n(2×A6000, TP2)", "moe"),
        ("Llama-3.1-8B\n(1×A6000, TP1)", "llama8b"),
    ]
    wls = [("All-6", "all6"), ("Suite\nMix", "suite"), ("SWE\nVerif.", "swe")]

    y_cap = 1.30
    w = 0.132
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(policies))

    for ax_idx, (title, mprefix) in enumerate(models):
        ax = axes[ax_idx]
        x = np.arange(len(wls))
        for j, pol in enumerate(policies):
            vals = []
            raw_vals = []
            for _, wkey in wls:
                arms = data["main_matrix"][f"{mprefix}_{wkey}"]["arms"]
                rv = arms[pol]["mean"] / arms["fcfs"]["mean"]
                raw_vals.append(rv)
                vals.append(min(rv, y_cap))
            bars = ax.bar(
                x + offsets[j], vals, width=w,
                color=COLORS[pol], edgecolor="#3A4652", linewidth=0.35,
                hatch=HATCHES[pol], label=LABEL_MAP[pol] if ax_idx == 0 else None,
            )
            for i, (b, rv) in enumerate(zip(bars, raw_vals)):
                if rv > y_cap:
                    ax.text(
                        b.get_x() + b.get_width() / 2, y_cap - 0.02,
                        f"{rv:.1f}×", ha="center", va="top",
                        fontsize=5.2, fontweight="bold", color="#FFFFFF", rotation=90,
                    )
                if pol == "v8":
                    pct = (rv - 1.0) * 100.0
                    dx = 0.06 if (ax_idx == 0 and i in (0, 1)) else 0.03
                    dy = 0.048 if (ax_idx == 0 and i in (0, 1)) else 0.028
                    ax.text(
                        b.get_x() + b.get_width() / 2 + dx, min(rv, y_cap) + dy,
                        f"{pct:.0f}%", ha="center", va="bottom",
                        fontsize=5.1, fontweight="bold", color=COLORS["v8"],
                        bbox=dict(boxstyle="round,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.92),
                        zorder=6,
                    )
        ax.axhline(1.0, color="#444444", linestyle=":", linewidth=0.75, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([wl[0] for wl in wls], fontsize=7.0)
        ax.set_ylim(0, 1.38)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25])
        if ax_idx == 0:
            ax.set_ylabel("Normalized Mean JCT (FCFS = 1.0)")
        else:
            ax.set_yticklabels([])
        ax.yaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(f"({chr(97 + ax_idx)}) {title}", fontsize=7.6, pad=5)

    # Panel (d): GLM-4.5-Air 106B-A12B MoE High-Load Large-N
    ax_g = axes[3]
    glm_specs = [
        ("All-6\nN=180", data["glm_largen"]["glm_all6_n180"]["arms"]),
        ("Suite\nN=240", data["glm_largen"]["glm_suite_n240"]["arms"]),
        ("SWE\nN=120", data["glm_largen"]["glm_swe_n120"]["arms"]),
    ]
    xg = np.arange(len(glm_specs))
    wg = 0.30
    fcfs_g = [1.0, 1.0, 1.0]
    v8_g = [s[1]["v8"]["mean"] / s[1]["fcfs"]["mean"] for s in glm_specs]
    ax_g.bar(xg - wg / 2, fcfs_g, width=wg, color=COLORS["fcfs"], edgecolor="#2C3E50", linewidth=0.45)
    bg = ax_g.bar(xg + wg / 2, v8_g, width=wg, color=COLORS["v8"], edgecolor="#2C3E50", linewidth=0.45)
    for i, b in enumerate(bg):
        pct = (v8_g[i] - 1.0) * 100.0
        ax_g.text(
            b.get_x() + b.get_width() / 2, v8_g[i] + 0.025,
            f"{pct:.0f}%", ha="center", va="bottom",
            fontsize=6.1, fontweight="bold", color=COLORS["v8"],
        )
    ax_g.axhline(1.0, color="#444444", linestyle=":", linewidth=0.75, zorder=1)
    ax_g.set_xticks(xg)
    ax_g.set_xticklabels([s[0] for s in glm_specs], fontsize=6.6)
    ax_g.set_ylim(0, 1.38)
    ax_g.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25])
    ax_g.set_yticklabels([])
    ax_g.yaxis.grid(True, zorder=0)
    ax_g.set_axisbelow(True)
    ax_g.set_title("(d) GLM-4.5-Air 106B\n(8×A800, High-Load)", fontsize=7.6, pad=5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.11),
        ncol=6, frameon=False, columnspacing=1.2, handlelength=1.4, fontsize=7.3,
    )
    save_fig(fig, "fig3_main_e2e")


def fig4_arrival_scaling(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.52), gridspec_kw={"wspace": 0.24})

    specs = [
        (ax1, "llama8b_suite", "(a) Llama-3.1-8B Dense (1×A6000, N=80)", 1100, 0.10),
        (ax2, "moe_suite", "(b) Qwen3-30B-A3B MoE (2×A6000, N=120)", 1220, 0.30),
    ]
    arm_style = [
        ("fcfs", "FCFS", COLORS["fcfs"], "s", "--"),
        ("thunderagent", "ThunderAgent", COLORS["thunderagent"], "^", "-."),
        ("mars", "MARS", COLORS["mars"], "D", ":"),
        ("v8", "Horizon (Ours)", COLORS["v8"], "o", "-"),
    ]

    for ax, gkey, title, ymax, anchor_r in specs:
        pts = data["sweeps"][gkey]
        rates = [p["rate"] for p in pts]
        ax.axvline(anchor_r, color="#BDC3C7", linestyle=":", linewidth=0.9, zorder=1)
        y_tag = ymax * (0.96 if gkey == "llama8b_suite" else 0.84)
        ax.text(anchor_r + (rates[-1] - rates[0]) * 0.015, y_tag, "main", ha="left", va="top", fontsize=5.2, color="#7F8C8D")
        for ak, lbl, col, mk, ls in arm_style:
            means = [p["arms"][ak]["mean"] for p in pts]
            oks = [p["arms"][ak]["ok"] == p["arms"][ak]["total"] for p in pts]
            ax.plot(rates, means, color=col, linestyle=ls, linewidth=1.6 if ak == "v8" else 1.25, label=lbl, zorder=3 if ak == "v8" else 2)
            for r, m, ok in zip(rates, means, oks):
                ax.scatter(
                    [r], [m], marker=mk, s=30 if ak == "v8" else 24,
                    facecolor=col if ok else "#FFFFFF", edgecolor=col, linewidth=1.1,
                    zorder=5 if ak == "v8" else 4,
                )
        # Annotate peak-load Horizon reduction vs FCFS
        f_last = pts[-1]["arms"]["fcfs"]["mean"]
        v_last = pts[-1]["arms"]["v8"]["mean"]
        pct = (v_last - f_last) / f_last * 100.0
        ax.annotate(
            f"{pct:.1f}%",
            xy=(rates[-1], v_last),
            xytext=(rates[-1] - (rates[-1] - rates[0]) * 0.22, v_last - ymax * 0.14),
            fontsize=7.2, fontweight="bold", color=COLORS["v8"],
            arrowprops=dict(arrowstyle="->", color=COLORS["v8"], lw=0.8),
        )
        ax.set_xticks(rates)
        ax.set_xlabel(r"Arrival Rate $\lambda$ (programs/s)")
        ax.set_ylabel("Mean Program JCT (s)")
        ax.set_ylim(0, ymax)
        ax.yaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", pad=6)

    # Note open markers on panel (b)
    ax2.text(
        0.02, 0.94, "Open markers: 119/120 ok",
        transform=ax2.transAxes, fontsize=6.1, color="#5D6D7E", va="top",
        bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec="#D5D8DC", lw=0.5),
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
        ncol=4, frameon=False, columnspacing=1.8, handlelength=2.2, fontsize=7.5,
    )
    save_fig(fig, "fig4_arrival_scaling")


def fig5_ablation_mechanism(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 3.18),
        gridspec_kw={"width_ratios": [1.34, 1.0], "wspace": 0.48},
    )

    # (a) Output-adjusted paired ablation heatmap across 12 standalone configs
    row_specs = [
        ("MoE Tree", "moe_tree_search"),
        ("MoE DeepRes", "moe_deep_research"),
        ("MoE MultiWave", "moe_dr_multiwave"),
        ("MoE Pipeline", "moe_pipeline"),
        ("MoE SWE-Loop", "moe_swe_loop"),
        ("MoE API-Agent", "moe_api_agent"),
        ("8B Tree", "8b_tree_search"),
        ("8B DeepRes", "8b_deep_research"),
        ("8B MultiWave", "8b_dr_multiwave"),
        ("8B Pipeline", "8b_pipeline"),
        ("8B SWE (N=20)", "8b_swe_loop"),
        ("8B API-Agent", "8b_api_agent"),
    ]
    col_specs = [
        ("Point\nEst.", "v8_point"),
        ("Flat\nKM", "v8_flatkm"),
        ("No\nCensor", "v8_nocensor"),
        ("No\nGate", "v8_ord"),
        ("Short\nHorizon", "v8_sprint2"),
        ("Req\nGate", "req_gate_ord_resid"),
    ]

    mat = np.zeros((len(row_specs), len(col_specs)))
    sigs = np.zeros((len(row_specs), len(col_specs)), dtype=bool)
    for i, (_, rkey) in enumerate(row_specs):
        arms = data["standalone6"][rkey]["arms"]
        for j, (_, ckey) in enumerate(col_specs):
            adj = arms[ckey].get("adj_vs_v8", {})
            mat[i, j] = adj.get("alpha_pct", 0.0)
            sigs[i, j] = bool(adj.get("sig", False))

    norm = TwoSlopeNorm(vmin=-30, vcenter=0, vmax=30)
    im = ax1.imshow(np.clip(mat, -30, 30), cmap="RdBu", norm=norm, aspect="auto")

    for i in range(len(row_specs)):
        for j in range(len(col_specs)):
            val = mat[i, j]
            if val > 100:
                txt = f"+{val:.0f}*"
            elif row_specs[i][1] == "moe_swe_loop" and col_specs[j][1] == "req_gate_ord_resid":
                txt = f"{val:+.1f}†"
            else:
                txt = f"{val:+.1f}{'*' if sigs[i, j] else ''}"
            tc = "#FFFFFF" if abs(val) > 19 else "#1C2833"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=5.7, color=tc, fontweight="bold" if sigs[i, j] else "normal")

    ax1.axhline(5.5, color="#1C2833", linewidth=1.2)
    ax1.set_xticks(np.arange(len(col_specs)))
    ax1.set_xticklabels([c[0] for c in col_specs], fontsize=6.6)
    ax1.set_yticks(np.arange(len(row_specs)))
    ax1.set_yticklabels([r[0] for r in row_specs], fontsize=6.5)
    ax1.set_title(r"(a) Output-Adjusted $\alpha$% (+ favors Horizon, * CI$\neq$0)", loc="left", fontsize=7.6, pad=6)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.038, pad=0.02)
    cbar.ax.tick_params(labelsize=5.8)
    cbar.set_label(r"$\alpha$ (%)", fontsize=6.2, labelpad=2)

    # (b) W_P mechanism microscope: Mean longest single-call latency (s) across 6 branching DAG classes
    br_specs = [
        ("MoE\nTree", "moe_tree_search"),
        ("MoE\nDR", "moe_deep_research"),
        ("MoE\nMWave", "moe_dr_multiwave"),
        ("8B\nTree", "8b_tree_search"),
        ("8B\nDR", "8b_deep_research"),
        ("8B\nMWave", "8b_dr_multiwave"),
    ]
    xb = np.arange(len(br_specs))
    wb = 0.34
    v8_lc = [data["standalone6"][k]["arms"]["v8"]["longest_call_mean_s"] for _, k in br_specs]
    rg_lc = [data["standalone6"][k]["arms"]["req_gate_ord_resid"]["longest_call_mean_s"] for _, k in br_specs]

    b1 = ax2.bar(xb - wb / 2, v8_lc, width=wb, color=COLORS["v8"], edgecolor="#2C3E50", linewidth=0.45, label="Horizon ($W_P$)")
    b2 = ax2.bar(xb + wb / 2, rg_lc, width=wb, color=COLORS["req_gate_ord_resid"], edgecolor="#2C3E50", linewidth=0.45, hatch="//", label="ReqGate")
    for i in range(len(br_specs)):
        pct = (v8_lc[i] - rg_lc[i]) / rg_lc[i] * 100.0
        ax2.text(
            xb[i] + wb / 2 + 0.02, rg_lc[i] + 12,
            f"{rg_lc[i]:.0f}s", ha="center", va="bottom", fontsize=5.4, color="#7E5109",
        )
        dy_pct = 30 if i == 5 else 22
        dx_pct = -0.10 if i == 5 else -0.06
        ax2.text(
            xb[i] - wb / 2 + dx_pct, v8_lc[i] + dy_pct,
            f"{pct:.0f}%", ha="center", va="bottom", fontsize=5.2, color=COLORS["v8"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.92), zorder=6,
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in br_specs], fontsize=6.7)
    ax2.set_ylabel("Mean Longest Call per Program (s)")
    ax2.set_ylim(0, 710)
    ax2.yaxis.grid(True, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Mean Per-Program Longest Call", loc="left", fontsize=7.6, pad=6)
    ax2.legend(loc="upper left", frameon=False, fontsize=6.8)

    save_fig(fig, "fig5_ablation_mechanism")


def fig6_locality_tail(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.58), gridspec_kw={"wspace": 0.28})

    # (a) Emergent HBM Prefix Hit Share (%) & PCIe Reload Reduction
    loc_specs = [
        ("70B\nAll-6", "llama70b_all6"),
        ("70B\nSuite", "llama70b_suite"),
        ("MoE\nAll-6", "moe_all6"),
        ("MoE\nSuite", "moe_suite"),
        ("8B\nAll-6", "llama8b_all6"),
        ("8B\nSuite", "llama8b_suite"),
    ]
    xl = np.arange(len(loc_specs))
    wl = 0.34
    fcfs_hit = [data["main_matrix"][k]["arms"]["fcfs"]["prom"]["hbm_hit_pct"] for _, k in loc_specs]
    v8_hit = [data["main_matrix"][k]["arms"]["v8"]["prom"]["hbm_hit_pct"] for _, k in loc_specs]
    pcie_f = [data["main_matrix"][k]["arms"]["fcfs"]["prom"]["pcie_load_tb"] for _, k in loc_specs]
    pcie_v = [data["main_matrix"][k]["arms"]["v8"]["prom"]["pcie_load_tb"] for _, k in loc_specs]

    ax1.bar(xl - wl / 2, fcfs_hit, width=wl, color=COLORS["fcfs"], edgecolor="#2C3E50", linewidth=0.45, label="FCFS")
    ax1.bar(xl + wl / 2, v8_hit, width=wl, color=COLORS["v8"], edgecolor="#2C3E50", linewidth=0.45, label="Horizon (Ours)")
    for i in range(len(loc_specs)):
        red = (pcie_v[i] - pcie_f[i]) / pcie_f[i] * 100.0 if pcie_f[i] > 0 else 0.0
        red_lbl = f"{red:.1f}%" if abs(red) > 99.0 else f"{red:.0f}%"
        ax1.text(
            xl[i] + wl / 2, v8_hit[i] + 1.5,
            f"{v8_hit[i]:.0f}%", ha="center", va="bottom",
            fontsize=5.4, fontweight="bold", color=COLORS["v8"],
        )
        ax1.text(
            xl[i], 103.5,
            red_lbl, ha="center", va="bottom",
            fontsize=5.1, color="#117A65", fontweight="bold",
            clip_on=False,
        )
    ax1.text(-0.52, 103.5, "PCIe:", ha="right", va="bottom", fontsize=5.0, color="#117A65", fontweight="bold", clip_on=False)
    ax1.set_xticks(xl)
    ax1.set_xticklabels([s[0] for s in loc_specs], fontsize=6.7)
    ax1.set_ylabel("GPU HBM Prefix Hit Share (%)")
    ax1.set_ylim(0, 102)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.yaxis.grid(True, zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Side Effect: HBM Hit & PCIe Load Drop", loc="left", fontsize=7.9, pad=14)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), frameon=False, ncol=2, fontsize=6.6)

    # (b) Empirical Program JCT CDF on Qwen3-30B-A3B Suite-Mixed (N=120, 100% ok)
    cdf_arms = data["main_matrix"]["moe_suite"]["arms"]
    styles = [
        ("v8", "Horizon (Ours)", COLORS["v8"], "-", 1.8),
        ("mars", "MARS", COLORS["mars"], ":", 1.35),
        ("thunderagent", "ThunderAgent", COLORS["thunderagent"], "-.", 1.35),
        ("concur", "CONCUR", COLORS["concur"], "--", 1.25),
        ("fcfs", "FCFS", COLORS["fcfs"], "--", 1.35),
    ]
    for ak, lbl, col, ls, lw in styles:
        vals = np.array(cdf_arms[ak]["jcts_sorted"], dtype=float)
        y = np.arange(1, len(vals) + 1) / len(vals)
        ax2.step(vals, y, where="post", color=col, linestyle=ls, linewidth=lw, label=lbl)

    p50_v = cdf_arms["v8"]["p50"]
    p50_f = cdf_arms["fcfs"]["p50"]
    ax2.axhline(0.5, color="#888888", linestyle=":", linewidth=0.7)
    ax2.annotate(
        f"P50: {p50_v:.0f}s vs {p50_f:.0f}s",
        xy=(p50_v, 0.5), xytext=(600, 0.28),
        fontsize=6.4, color=COLORS["v8"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#D5D8DC", lw=0.45, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=COLORS["v8"], lw=0.75),
    )
    ax2.set_xlabel("Program JCT (s)")
    ax2.set_ylabel("CDF (Fraction of Programs)")
    ax2.set_xlim(0, 2600)
    ax2.set_ylim(0, 1.03)
    ax2.yaxis.grid(True, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) JCT CDF (MoE-30B Suite-Mixed)", loc="left", fontsize=8.0, pad=6)
    ax2.legend(loc="lower right", frameon=False, fontsize=6.5)

    save_fig(fig, "fig6_locality_tail")


def main() -> None:
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    fig1_step_inflation(data)
    fig2_scheduling_gap(data)
    fig2_architecture(data)
    fig3_main_e2e(data)
    fig4_arrival_scaling(data)
    fig5_ablation_mechanism(data)
    fig6_locality_tail(data)
    print("\nALL 7 ATC FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
