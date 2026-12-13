"""Figures for the midway report, sized for the NeurIPS text width (5.5 in), Times-compatible serif (STIX).

  python scripts/report_figures.py            -> figures/report_main.pdf  (one 2x2 figure: k90 per arm, paired gap,
                                                  t99 vs lambda, k90 vs lambda)
  python scripts/report_figures.py --split    -> figures/report_k90.pdf, figures/report_sweep.pdf (old two-figure layout)
  python scripts/report_figures.py --row      -> figures/report_row.pdf   (1x4 strip, more compact, smaller text)

Reads runs/*/metrics.csv and figures/h1_stats.csv (run scripts/h1_stats.py first).
Hollow markers = runs that never reach 99% test accuracy within 80k epochs.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
INK, MUTED, FAINT, GRID = "#222222", "#6b6b6b", "#b5b5b5", "#ebebeb"
plt.rcParams.update({
    # Times-compatible serif text and math, matching the NeurIPS body font
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777777", "axes.linewidth": 0.7,
    "xtick.color": "#777777", "ytick.color": "#777777", "xtick.labelcolor": "#444444", "ytick.labelcolor": "#444444",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5, "axes.titlepad": 4,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.pad_inches": 0.02,
})
# Okabe-Ito categorical order (colorblind-safe); StableMax lambda=2 / lambda=0 colors are reused in the sweep panels
C_SMX_WD, C_SMX_0 = "#D55E00", "#009E73"
ARMS = [  # key, label, color
    ("softmax_wd2", "Softmax\n+WD", "#0072B2"),
    ("stablemax_wd2", "StableMax\n+WD", C_SMX_WD),
    ("stablemax_wd0", "StableMax\n$\\lambda$ = 0", C_SMX_0),
    ("softmax_wd0", "Softmax\n$\\lambda$ = 0", "#E69F00"),
    ("ortho_softmax", "⊥AdamW\n(softmax)", "#CC79A7"),
]
SEEDS = range(5)
LAMS = [(0, "stablemax_wd0"), (0.1, "stablemax_wd0.1"), (0.5, "stablemax_wd0.5"), (1, "stablemax_wd1"),
        (2, "stablemax_wd2")]
LAM_COLOR = {0: C_SMX_0, 2: C_SMX_WD}  # intermediate lambdas in neutral ink
X0 = 0.03  # plotting position for lambda=0 (left of a visible axis break)
CEIL = 2e5  # plotting position for runs that never reach 99% within 80k
MS = 18  # marker area


def run(name):
    return pd.read_csv(os.path.join(ROOT, "runs", name, "metrics.csv"))


def dot(ax, x, y, color, grokked, size=MS):
    ax.scatter(x, y, s=size, facecolor=color if grokked else "white", edgecolor=color, linewidth=1.0, zorder=3)


def title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=8.5, color=INK)


def panel_arms(ax, letter="a"):
    for i, (key, label, c) in enumerate(ARMS):
        vals = []
        for s in SEEDS:
            d = run(f"{key}_seed{s}")
            v = d.k90.iloc[-1]
            vals.append(v)
            dot(ax, i + (s - 2) * 0.09, v, c, (d.test_acc >= 0.99).any())
        ax.plot([i - 0.27, i + 0.27], [np.mean(vals)] * 2, color=INK, lw=1.1, zorder=4, solid_capstyle="butt")
    ax.axhline(50, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(4.45, 51.2, "random init", color=MUTED, fontsize=7, ha="right", va="bottom")
    ax.set_xticks(range(len(ARMS)), [a[1] for a in ARMS], linespacing=1.05)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(0, 58)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_ylabel("$k_{90}$ at 80k epochs (of 56)")
    title(ax, letter, "Fourier spread per arm (seeds 0–4, left to right)")


def panel_gap(ax, letter="b", legend=True):
    h = pd.read_csv(os.path.join(FIG, "h1_stats.csv"))
    for _, r in h.iterrows():
        dx = (r.seed - 2) * 0.05  # offset by seed so tied values stay visible
        ax.plot([dx, 1 + dx], [r.dk90_H1a, r.dk90_H1b], color=FAINT, lw=0.6, zorder=2)
        for x, v in ((dx, r.dk90_H1a), (1 + dx, r.dk90_H1b)):
            dot(ax, x, v, C_SMX_0, bool(r.lam0_grokked))
    for x, col in ((0, "dk90_H1a"), (1, "dk90_H1b")):
        v = h[col].values
        half = 2.776 * v.std(ddof=1) / np.sqrt(len(v))  # t_{0.975, df=4}
        ax.errorbar(x + 0.2, v.mean(), yerr=half, fmt="s", ms=3.2, color=INK, capsize=2, lw=0.9, capthick=0.9,
                    zorder=4)
    ax.axhline(5, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=2.5)
    ax.text(1.33, 5.7, "$\\Delta$ = 5", color=MUTED, fontsize=7, ha="right", va="bottom")
    ax.set_xticks([0, 1], ["fixed budget\n(80k, H1a)", "matched acc.\n(H1b)"], linespacing=1.05)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.3, 1.35)
    ax.set_ylim(0, 30)
    ax.set_ylabel("$\\Delta k_{90}$ ($\\lambda$=0 minus $\\lambda$=2)")
    title(ax, letter, "Paired gap, mean $\\pm$ 95% CI")
    if legend:
        ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=4, mfc=C_SMX_0, mec=C_SMX_0, label="$\\lambda = 0$ grokked"),
                           Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=C_SMX_0, label="$\\lambda = 0$ did not")],
                  frameon=False, loc="upper right", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3)


def sweep_points(ax_t, ax_k):
    for lam, key in LAMS:
        for s in SEEDS:
            p = os.path.join(ROOT, "runs", f"{key}_seed{s}", "metrics.csv")
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p)
            hit = d[d.test_acc >= 0.99]
            g = len(hit) > 0
            n = 5 if lam in (0, 2) else 3
            x = (lam if lam > 0 else X0) * np.exp((s - (n - 1) / 2) * 0.10)  # offset by seed
            c = LAM_COLOR.get(lam, "#4d4d4d")
            dot(ax_t, x, hit.epoch.iloc[0] if g else CEIL, c, g)
            dot(ax_k, x, d.k90.iloc[-1], c, g)


def lam_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.02, 3)
    ax.set_xticks([X0, 0.1, 0.5, 1, 2], ["0", "0.1", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.axvline(0.055, color=FAINT, lw=0.6, ls=(0, (2, 2)), zorder=0)  # axis break between lambda=0 and lambda>0
    ax.set_xlabel("weight decay $\\lambda$ (StableMax, log axis)")


def panel_t99(ax, letter="c"):
    lg = np.geomspace(0.08, 2.5, 50)
    ax.plot(lg, 700 / lg, color=MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(0.14, 700 / 0.14 * 1.6, "$\\propto 1/\\lambda$", color=MUTED, fontsize=7.5)
    ax.set_yscale("log")
    ax.axhline(80000, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    ax.text(2.7, 92000, "80k budget", color=MUTED, fontsize=7, ha="right", va="bottom")
    ax.text(X0 * 1.5, CEIL, "not by 80k", color=MUTED, fontsize=7, va="center", zorder=2,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.set_ylim(150, 4e5)
    ax.set_ylabel("$t_{99}$ (epoch, log scale)")
    title(ax, letter, "Time to grok ($t_{99}$)")
    lam_axis(ax)


def panel_k_lam(ax, letter="d"):
    ax.set_ylim(0, 50)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_ylabel("$k_{90}$ at 80k epochs")
    title(ax, letter, "Fourier spread at 80k")
    lam_axis(ax)


def main():
    if "--split" in sys.argv:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.2), gridspec_kw=dict(width_ratios=[1.7, 1]))
        panel_arms(a1, "a"); panel_gap(a2, "b")
        fig.tight_layout(w_pad=1.2); fig.savefig(os.path.join(FIG, "report_k90.pdf")); plt.close(fig)
        fig, (b1, b2) = plt.subplots(1, 2, figsize=(5.5, 2.0))
        sweep_points(b1, b2); panel_t99(b1, "a"); panel_k_lam(b2, "b")
        fig.tight_layout(w_pad=1.5); fig.savefig(os.path.join(FIG, "report_sweep.pdf")); plt.close(fig)
        print("wrote figures/report_k90.pdf, figures/report_sweep.pdf")
        return
    if "--row" in sys.argv:
        fig, ax = plt.subplots(1, 4, figsize=(5.5, 1.95), gridspec_kw=dict(width_ratios=[1.75, 0.95, 1, 1]))
        panel_arms(ax[0], "a"); panel_gap(ax[1], "b", legend=False)
        sweep_points(ax[2], ax[3]); panel_t99(ax[2], "c"); panel_k_lam(ax[3], "d")
        fig.tight_layout(w_pad=0.6); fig.savefig(os.path.join(FIG, "report_row.pdf")); plt.close(fig)
        print("wrote figures/report_row.pdf")
        return
    fig = plt.figure(figsize=(5.5, 3.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.06, 1], width_ratios=[1.6, 1])
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    gs2 = gs[1, :].subgridspec(1, 2, wspace=0.32)
    c, d = fig.add_subplot(gs2[0]), fig.add_subplot(gs2[1])
    panel_arms(a, "a"); panel_gap(b, "b")
    sweep_points(c, d); panel_t99(c, "c"); panel_k_lam(d, "d")
    fig.tight_layout(h_pad=0.8, w_pad=1.2)
    fig.align_ylabels([a, c])
    fig.savefig(os.path.join(FIG, "report_main.pdf")); plt.close(fig)
    print("wrote figures/report_main.pdf")


if __name__ == "__main__":
    main()
