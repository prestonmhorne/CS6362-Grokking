"""Figures for the final slides (large text, drawn at their on-slide size) and the final report.

  python scripts/final_figures.py [names...]   -> slides/images/final_<name>.png and figures/final_<name>.pdf

Slide PNGs are drawn at the pixel size they occupy on the 1920x1080 slide (figsize = px / 100, saved at 2x), with
tick labels of at least 18 pt (25 px on the slide), so they stay readable on a projector. Report PDFs use the same
code at report width. Inputs: runs*/ metrics.csv, figures/h1_stats.csv, figures/sweep.csv, figures/freq_single.csv,
figures/h2_q.csv. Names: grok, gap, sweep, switch, roles, modulus (default: all whose inputs exist).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from grok.metrics import freq_energy, k_frac, project_out  # noqa: E402

L0, L2, GRAY, INK, MUTED, GOLD = "#2c6fbb", "#c0392b", "#8a94a3", "#14213D", "#5A6577", "#b7791f"
SEEDS = range(5)


def style(fs):
    plt.rcParams.update({
        "font.size": fs, "axes.titlesize": fs + 2, "axes.labelsize": fs, "xtick.labelsize": fs - 2,
        "ytick.labelsize": fs - 2, "legend.fontsize": fs - 2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9AA6B8", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK, "lines.linewidth": 3,
        "font.family": "DejaVu Sans"})


def save(fig, name, mode):
    if mode == "slide":
        fig.savefig(os.path.join(ROOT, "slides", "images", f"final_{name}.png"), dpi=200, transparent=True)  # no off-white box in the PDF
    else:
        fig.savefig(os.path.join(ROOT, "figures", f"final_{name}.pdf"))
    plt.close(fig)


def m(path):
    return pd.read_csv(os.path.join(ROOT, path, "metrics.csv"))


def lam2_curve(s):
    a, b = m(f"runs_perepoch/stablemax_wd2_seed{s}"), m(f"runs/stablemax_wd2_seed{s}")
    return pd.concat([a, b[b.epoch > a.epoch.max()]])


# ------------------------------------------------------------------ grok: memorize, then the rule
def fig_grok(mode):
    sl = mode == "slide"  # slide: drawn at its on-slide size (1180x540 px), large text for the projector
    w, h, fs = ((11.8, 5.4, 24) if sl else (6.8, 2.6, 9))
    style(fs)
    if sl:
        plt.rcParams["axes.titlesize"] = fs - 1
    fig, ax = plt.subplots(1, 2, figsize=(w, h), layout="constrained")
    r0, r2 = m("runs/stablemax_wd0_seed1"), lam2_curve(1)
    a = ax[0]
    for r, c, lab in ((r0, L0, "no weight decay"), (r2, L2, "weight decay")):
        r = r[r.epoch >= 10]
        if c == L2:
            a.plot(r.epoch, 100 * r.train_acc, color=GRAY, lw=3)
        a.plot(r.epoch, 100 * r.test_acc, color=c, label=lab, lw=3.5)
    a.set_xscale("log"); a.set_xlim(10, 8e4); a.set_ylim(-3, 104)
    a.set_xlabel("training epoch (log scale)"); a.set_ylabel("accuracy (%)")
    a.set_title("Train first,\ntest much later" if sl else "Train first, test much later")
    a.text(12, 88, "training", color=MUTED, fontsize=fs - 2, bbox=dict(fc="white", ec="none", pad=1))
    if sl:  # two-line labels so they stay clear of the curves at this size
        a.set_xticks([10, 100, 1000, 10000])
        a.text(500, 45, "test,\nwith decay", color=L2, fontsize=fs - 2, linespacing=1.0)
        a.text(500, 6, "test,\nno decay", color=L0, fontsize=fs - 2, linespacing=1.0)
    else:
        a.text(450, 50, "test, with decay", color=L2, fontsize=fs - 2)
        a.text(450, 8, "test, no decay", color=L0, fontsize=fs - 2)
    b = ax[1]
    sd = lambda run, ep: torch.load(os.path.join(ROOT, "runs", run, "checkpoints", f"epoch_{ep:06d}.pt"))["layers.0.weight"]
    e_in = freq_energy(sd("stablemax_wd2_seed1", 0)); e_in /= e_in.sum()
    e_tr = freq_energy(project_out(sd("stablemax_wd2_seed1", 80000), sd("stablemax_wd2_seed1", 0))); e_tr /= e_tr.sum()
    f = np.arange(1, 57)
    b.bar(f, 100 * e_in, width=0.9, color=GRAY, label=f"random start: k90 = {k_frac(e_in)}")
    b.bar(f, 100 * e_tr, width=0.6, color=L2, label=f"trained, λ = 2: k90 = {k_frac(e_tr)}")
    b.set_xlabel("frequency f"); b.set_ylabel("energy share (%)")
    b.set_title("Energy per frequency"); b.set_xlim(0, 57); b.set_ylim(0, 13.5)
    if sl:
        b.set_ylim(0, 16); b.set_yticks([0, 5, 10, 15]); b.set_xticks([0, 20, 40])
        b.legend(frameon=False, loc="upper left", fontsize=fs - 4, borderaxespad=0.2, handlelength=1.2, handletextpad=0.5)
    else:
        b.legend(frameon=False, loc="upper left", fontsize=fs - 3)
    save(fig, "grok", mode)


# ------------------------------------------------------------------ gap: fixed budget vs matched accuracy
def fig_gap(mode):
    w, h, fs = ((16.6, 6.3, 25) if mode == "slide" else (6.8, 2.5, 9))
    style(fs)
    fig, ax = plt.subplots(1, 2, figsize=(w, h), gridspec_kw={"width_ratios": [1, 1.6]}, layout="constrained")
    h1 = pd.read_csv(os.path.join(ROOT, "figures", "h1_stats.csv"))
    a = ax[0]
    for j, (col, lab) in enumerate((("dk90_H1a", "same training\ntime (80k)"), ("dk90_H1b", "same test\naccuracy"))):
        d = h1[col].values
        x = j + np.linspace(-0.12, 0.12, 5)
        a.scatter(x, d, s=110 if mode == "slide" else 18, color=INK, zorder=3)
        mu, se = d.mean(), d.std(ddof=1) / np.sqrt(5)
        a.errorbar(j + 0.3, mu, yerr=2.776 * se, fmt="s", color=INK, ms=12 if mode == "slide" else 4, capsize=6, lw=3)
        a.text(j + 0.42, mu, f"{mu:.1f}", va="center", color=INK, fontweight="bold")
    for i in range(5):
        a.plot([0 - 0.12 + 0.06 * i, 1 - 0.12 + 0.06 * i], [h1.dk90_H1a[i], h1.dk90_H1b[i]], color="#D0D5DD", lw=1.5, zorder=1)
    a.axhline(5, ls="--", color=MUTED, lw=2); a.axhline(0, color="#9AA6B8", lw=1)
    a.text(1.62, 5.6, "threshold 5", color=MUTED, fontsize=fs - 3, ha="right")
    a.set_xticks([0, 1]); a.set_xticklabels(["same training\ntime (80k)", "same test\naccuracy"])
    a.set_xlim(-0.4, 1.7); a.set_ylabel("Δk90 (λ=0 minus λ=2)"); a.set_title("Gap per seed, 95% CI")
    b = ax[1]
    for s in SEEDS:
        r0, r2 = m(f"runs/stablemax_wd0_seed{s}"), lam2_curve(s)
        for r, c, z in ((r0, L0, 3), (r2, L2, 2)):
            r = r.dropna(subset=["k90"])
            b.plot(100 * r.test_acc, r.k90, color=c, lw=2.5, alpha=0.9, zorder=z)
        b.scatter(100 * r0.test_acc.iloc[-1], r0.k90.iloc[-1], color=L0, s=90 if mode == "slide" else 12, zorder=4)
    b.set_xlim(90, 100.3); b.set_ylim(5, 52)
    b.set_xlabel("test accuracy (%)"); b.set_ylabel("k90")
    b.set_title("k90 against test accuracy (≥90%)")
    b.text(90.3, 9, "λ=2 (red) prunes only at 99–100%", color=L2, fontsize=fs - 3)
    b.text(90.3, 45, "λ=0 (blue) runs end at the dots;\nseed 0 ends at 81%, off axis", color=L0, fontsize=fs - 3)
    save(fig, "gap", mode)


# ------------------------------------------------------------------ report only: gap + matched curve + sweep in one row
def fig_main(mode):
    if mode == "slide":
        return
    style(8.5)  # drawn at the NeurIPS text width (5.5 in), shown at 100%
    fig, ax = plt.subplots(1, 4, figsize=(5.5, 1.72), layout="constrained", gridspec_kw={"width_ratios": [1, 1.25, 0.95, 0.95]})
    h1 = pd.read_csv(os.path.join(ROOT, "figures", "h1_stats.csv"))
    a = ax[0]
    for j, col in enumerate(("dk90_H1a", "dk90_H1b")):
        d = h1[col].values
        a.scatter(j + np.linspace(-0.12, 0.12, 5), d, s=9, color=INK, zorder=3)
        mu, se = d.mean(), d.std(ddof=1) / np.sqrt(5)
        a.errorbar(j + 0.32, mu, yerr=2.776 * se, fmt="s", color="black", ms=3, capsize=2, lw=1.2)
    for i in range(5):
        a.plot([-0.12 + 0.06 * i, 0.88 + 0.06 * i], [h1.dk90_H1a[i], h1.dk90_H1b[i]], color="#D0D5DD", lw=0.7, zorder=1)
    a.axhline(5, ls="--", color=MUTED, lw=0.8); a.axhline(0, color="#9AA6B8", lw=0.5)
    a.set_xticks([0, 1]); a.set_xticklabels(["equal\ntime", "equal\naccuracy"]); a.set_xlim(-0.35, 1.55)
    a.set_ylabel("Δk90 (λ=0 − λ=2)"); a.set_title("(a) paired gap", fontsize=8.5)
    b = ax[1]
    for s_ in SEEDS:
        r0, r2 = m(f"runs/stablemax_wd0_seed{s_}"), lam2_curve(s_)
        for r, c in ((r2, L2), (r0, L0)):  # lambda=0 drawn last, on top
            r = r.dropna(subset=["k90"])
            b.plot(np.clip(100 - 100 * r.test_acc, 0.01, None), r.k90, color=c, lw=1.1 if c == L0 else 0.7, alpha=1.0 if c == L0 else 0.55)
        b.scatter(max(100 - 100 * r0.test_acc.iloc[-1], 0.01), r0.k90.iloc[-1], color=L0, s=8, zorder=4)
    # x = test error (%) on a reversed log axis, floored at 0.01% (below one test error) so that 100% is drawn
    b.set_xscale("log"); b.set_xlim(50, 0.008); b.minorticks_off()
    b.set_xticks([50, 10, 1, 0.1, 0.01]); b.set_xticklabels(["50", "90", "99", "99.9", "100"])
    b.set_ylim(5, 45); b.set_xlabel("test accuracy (%)"); b.set_ylabel("k90")
    b.set_title("(b) k90 vs. acc.", fontsize=8.5)
    sw = pd.read_csv(os.path.join(ROOT, "figures", "sweep.csv"))
    xs = {l: i for i, l in enumerate([0.0, 0.1, 0.5, 1.0, 2.0])}
    for _, r in sw.iterrows():
        x = xs[r.lam] + 0.07 * (r.seed - 2)
        c = L0 if r.lam == 0 else (L2 if r.lam == 2 else GRAY)
        ok = r.t99 == r.t99
        ax[2].scatter(x, r.t99 if ok else 1.5e5, s=7, color=c, facecolors=c if ok else "white", lw=0.8)
        ax[3].scatter(x, r.k90, s=7, color=c)
    ax[2].set_yscale("log"); ax[2].axhline(8e4, color=MUTED, ls=":", lw=0.8)
    ax[2].set_ylabel("t99 (epochs)"); ax[2].set_title("(c) grokking time", fontsize=8.5)
    ax[3].set_ylabel("k90 at 80k"); ax[3].set_ylim(0, 45); ax[3].set_title("(d) sparsity", fontsize=8.5)
    for a in ax[2:]:
        a.set_xticks(range(5)); a.set_xticklabels(["0", ".1", ".5", "1", "2"]); a.set_xlabel("λ")
    save(fig, "main", mode)


# ------------------------------------------------------------------ sweep: lambda sets timing, not sparsity
def fig_sweep(mode):
    w, h, fs = ((9.6, 5.2, 22) if mode == "slide" else (3.4, 2.4, 9))
    style(fs)
    sw = pd.read_csv(os.path.join(ROOT, "figures", "sweep.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(w, h), layout="constrained")
    lams = [0.0, 0.1, 0.5, 1.0, 2.0]
    xs = {l: i for i, l in enumerate(lams)}
    for s in SEEDS:
        g = sw[sw.seed == s]
        for _, r in g.iterrows():
            x = xs[r.lam] + 0.06 * (s - 2)
            c = L0 if r.lam == 0 else (L2 if r.lam == 2 else GRAY)
            t = r.t99 if r.t99 == r.t99 else 1.6e5
            ax[0].scatter(x, t, color=c, s=70 if mode == "slide" else 10, facecolors=c if r.t99 == r.t99 else "white", lw=2)
            ax[1].scatter(x, r.k90, color=c, s=70 if mode == "slide" else 10)
    ax[0].set_yscale("log"); ax[0].axhline(8e4, color=MUTED, ls=":", lw=2)
    ax[0].set_ylabel("first epoch ≥99% test"); ax[0].set_title("When it groks")
    ax[0].text(0.35, 1.3e5, "never", color=L0, fontsize=fs - 3)
    ax[1].set_ylabel("k90 at 80k"); ax[1].set_title("How sparse"); ax[1].set_ylim(0, 45)
    for a in ax:
        a.set_xticks(range(5)); a.set_xticklabels(["0", ".1", ".5", "1", "2"]); a.set_xlabel("λ")
    save(fig, "sweep", mode)


# ------------------------------------------------------------------ switch: what closes the gap
def fig_switch(mode):
    w, h, fs = ((16.6, 6.3, 25) if mode == "slide" else (6.9, 2.0, 8))
    style(fs)
    fig, ax = plt.subplots(1, 2, figsize=(w, h), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
    a = ax[0]
    arms = [("switch_wd2_seed{s}", "switch80k_wd2_seed{s}", L2, "λ=2 on"),
            ("switch_wd0_seed{s}", "switch80k_wd0_seed{s}", L0, "λ=0 continued"),
            ("exact40k_wd0_seed{s}", "exact40k_wd0_seed{s}", GOLD, "λ=0, exact gradients"),
            ("shrink40k_wd0_seed{s}", None, GRAY, "shrunk once, λ=0")]
    for grok_name, other, c, lab in arms:
        first = True
        for s in SEEDS:
            name = grok_name if s in (1, 3) else other
            if name is None:
                continue
            p = os.path.join(ROOT, "runs_switch", name.format(s=s), "metrics.csv")
            if not os.path.exists(p):
                continue
            r = pd.read_csv(p).dropna(subset=["k90"])
            r = r[r.k90 != ""]
            x = r.epoch - r.epoch.iloc[0] + 100
            a.plot(x, r.k90.astype(float), color=c, lw=3.5 if c == L0 else 2.5, zorder=5 if c == L0 else 2,
                   ls="-" if s in (1, 3) else ":", label=lab if first else None)
            first = False
    a.axhspan(11, 16, color=L2, alpha=0.10, lw=0)
    a.text(130, 11.6, "λ=2 trained from scratch", color=L2, fontsize=fs - 3)
    a.set_xscale("log"); a.set_xlim(100, 4.1e4); a.set_ylim(8, 56)
    a.set_xlabel("epochs after the switch (log scale)"); a.set_ylabel("k90")
    a.set_title("After the switch (solid: grokked start)")
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], color=c, lw=3) for _, _, c, _ in arms], [lab for *_, lab in arms],
             frameon=False, loc="upper left", ncol=2, fontsize=fs - 3, borderaxespad=0.1)
    b = ax[1]
    rows = []
    for s in SEEDS:
        def last(name, col="k90"):
            p = os.path.join(ROOT, "runs_switch", name, "metrics.csv")
            if not os.path.exists(p):
                return np.nan
            r = pd.read_csv(p)
            return float(r[col].iloc[-1])
        rows.append(dict(seed=s,
                         switch=last(f"switch_wd2_seed{s}" if s in (1, 3) else f"switch80k_wd2_seed{s}"),
                         control=last(f"switch_wd0_seed{s}" if s in (1, 3) else f"switch80k_wd0_seed{s}"),
                         exact=last(f"exact40k_wd0_seed{s}")))
    t = pd.DataFrame(rows)
    cats = [("control", L0, "λ=0\n+5k"), ("exact", GOLD, "λ=0 exact\n+40k"), ("switch", L2, "λ=2\n+5k")]
    for j, (col, c, lab) in enumerate(cats):
        v = t[col].values
        b.scatter(j + np.linspace(-0.15, 0.15, 5), v, color=c, s=110 if mode == "slide" else 14)
        b.plot([j - 0.25, j + 0.25], [np.nanmean(v)] * 2, color=c, lw=4)
    b.set_xticks(range(3)); b.set_xticklabels([c[2] for c in cats]); b.set_ylim(8, 56)
    b.set_ylabel("final k90"); b.set_title("End point")
    save(fig, "switch", mode)


# ------------------------------------------------------------------ roles: shared frequencies, same job?
def fig_roles(mode):
    w, h, fs = ((16.6, 6.4, 25) if mode == "slide" else (6.8, 2.5, 9))
    style(fs)
    sf = pd.read_csv(os.path.join(ROOT, "figures", "freq_single.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(w, h), layout="constrained", gridspec_kw={"width_ratios": [1, 1.25]})
    a = ax[0]
    g = sf[sf.pair == "matched"]
    cols = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    for s in SEEDS:
        h_ = g[g.seed == s]
        a.scatter(100 * h_.drop_lam0, 100 * h_.drop_lam2, color=INK, alpha=0.75, s=110 if mode == "slide" else 14)
    a.plot([0, 35], [0, 35], color=MUTED, ls="--", lw=2)
    a.set_xlim(0, 35); a.set_ylim(0, 35)
    a.set_xlabel("accuracy lost, λ=0 network (pts)"); a.set_ylabel("accuracy lost,\nλ=2 network (pts)")
    a.set_title("Remove one shared frequency")
    b = ax[1]
    q = pd.read_csv(os.path.join(ROOT, "figures", "h2_q.csv")).pivot(index="seed", columns="network", values="q")
    ref = q["stablemax_wd2 80k"]
    comps = [("stablemax_wd0 80k", L0, "λ=0 trained"), ("untrained (epoch 0)", GRAY, "untrained"),
             ("softmax_wd0 80k", GOLD, "never\ngeneralizes")]
    for j, (col, c, lab) in enumerate(comps):
        d = (q[col] - ref).values
        b.scatter(j + np.linspace(-0.12, 0.12, 5), d, color=c, s=110 if mode == "slide" else 14)
        mu, se = d.mean(), d.std(ddof=1) / np.sqrt(5)
        b.errorbar(j + 0.3, mu, yerr=2.776 * se, fmt="s", color=INK, ms=10 if mode == "slide" else 3, capsize=6, lw=2.5)
    b.axhspan(-0.05, 0.05, color="#E6E9EE", lw=0, zorder=0)
    b.text(2.55, 0.042, "equivalence\nmargin ±0.05", ha="right", va="top", color=MUTED, fontsize=fs - 3)
    b.axhline(0, color="#9AA6B8", lw=1)
    b.set_xticks(range(3)); b.set_xticklabels([c[2] for c in comps]); b.set_xlim(-0.4, 2.6)
    b.set_ylim(-0.06, 0.06); b.set_ylabel("q(network) − q(λ=2)")
    b.set_title("Clock/Pizza score q, paired by seed")
    save(fig, "roles", mode)


# ------------------------------------------------------------------ modulus: p = 113 vs 114 vs 97
def fig_modulus(mode):
    w, h, fs = ((16.6, 6.3, 25) if mode == "slide" else (6.8, 2.5, 9))
    style(fs)
    fig, ax = plt.subplots(1, 2, figsize=(w, h), layout="constrained")
    ls = {113: "-", 114: "--", 97: ":"}
    for p in (113, 114, 97):
        for wd, c in ((0, L0), (2, L2)):
            first = True
            for s in SEEDS:
                path = f"runs/stablemax_wd{wd}_seed{s}" if p == 113 else f"runs_mod/p{p}_stablemax_wd{wd}_seed{s}"
                if not os.path.exists(os.path.join(ROOT, path, "metrics.csv")):
                    continue
                r = m(path)
                r = r[r.epoch >= 100]
                lab = f"p={p}, λ={wd}" if first else None
                ax[0].plot(r.epoch, 100 * r.test_acc, color=c, ls=ls[p], lw=2.6, label=lab, alpha=0.85)
                rk = r.dropna(subset=["k90"])
                ax[1].plot(rk.epoch, rk.k90, color=c, ls=ls[p], lw=2.6, alpha=0.85)
                first = False
    for a in ax:
        a.set_xscale("log"); a.set_xlim(100, 8e4); a.set_xlabel("training epoch (log scale)")
    ax[0].set_ylabel("test accuracy (%)"); ax[0].set_title("Grokking at three moduli")
    ax[1].set_ylabel("k90"); ax[1].set_title("Sparsity")
    ax[0].axhline(99, color=MUTED, lw=1.5, ls=(0, (1, 2))); ax[0].text(120, 93, "99%", color=MUTED, fontsize=fs - 3)
    ax[0].legend(frameon=False, fontsize=fs - 4, loc="center", bbox_to_anchor=(0.55, 0.5), ncol=1, handlelength=2.2, labelspacing=0.3)
    save(fig, "modulus", mode)


# ------------------------------------------------------------------ report only: interventions, roles, H2, modulus in one row
def fig_combo(mode):
    if mode == "slide":
        return
    style(8.5)  # drawn at the NeurIPS text width (5.5 in), shown at 100%
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(1, 3, figsize=(5.5, 1.82), layout="constrained", gridspec_kw={"width_ratios": [1.8, 1, 0.95]})
    a = ax[0]
    arms = [("switch_wd2_seed{s}", "switch80k_wd2_seed{s}", L2, "λ=2 on"), ("switch_wd0_seed{s}", "switch80k_wd0_seed{s}", L0, "λ=0"),
            ("exact40k_wd0_seed{s}", "exact40k_wd0_seed{s}", GOLD, "λ=0 exact"), ("shrink40k_wd0_seed{s}", None, GRAY, "shrunk, λ=0")]
    for g1, g2, c, _ in arms:
        for s_ in SEEDS:
            name = g1 if s_ in (1, 3) else g2
            if name is None:
                continue
            r = pd.read_csv(os.path.join(ROOT, "runs_switch", name.format(s=s_), "metrics.csv")).dropna(subset=["k90"])
            a.plot(r.epoch - r.epoch.iloc[0] + 100, r.k90, color=c, lw=0.9, ls="-" if s_ in (1, 3) else ":")
    a.axhspan(11, 16, color=L2, alpha=0.10, lw=0)
    a.set_xscale("log"); a.set_xlim(100, 4.1e4); a.set_ylim(8, 54); a.set_ylabel("k90")
    # x is plotted as (epochs after the switch) + 100 so that the switch itself (0) fits on the log axis
    a.minorticks_off(); a.set_xticks([100, 1100, 10100]); a.set_xticklabels(["0", "1k", "10k"])
    a.set_xlabel("epochs after switch")
    a.legend([Line2D([], [], color=c, lw=1.2) for *_, c, _ in arms], [l for *_, l in arms], frameon=False, ncol=2,
             fontsize=6.5, loc="upper left", borderaxespad=0, handlelength=1.0, columnspacing=0.6)
    a.set_title("(a) interventions", fontsize=8.5)
    b = ax[1]
    sf = pd.read_csv(os.path.join(ROOT, "figures", "freq_single.csv")); g = sf[sf.pair == "matched"]
    cols = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    for s_ in SEEDS:
        h_ = g[g.seed == s_]
        b.scatter(100 * h_.drop_lam0, 100 * h_.drop_lam2, s=5, color=cols[s_])
    b.plot([0, 35], [0, 35], color=MUTED, ls="--", lw=0.7); b.set_xlim(0, 35); b.set_ylim(0, 35)
    b.set_xlabel("acc. lost, λ=0 (pts)"); b.set_ylabel("acc. lost, λ=2 (pts)"); b.set_title("(b) one freq.", fontsize=8.5)
    d_ = ax[2]
    mp = os.path.join(ROOT, "figures", "modulus.csv")
    if os.path.exists(mp):
        md = pd.read_csv(mp)
        for j, p in enumerate((97, 113, 114)):
            for wd, cc, off in ((0, L0, -0.15), (2, L2, 0.15)):
                v = md[(md.p == p) & (md.wd == wd)]
                d_.scatter(j + off + np.linspace(-0.06, 0.06, len(v)), v.k90_final, s=5, color=cc,
                           facecolors=[cc if t == t else "white" for t in v.t99], lw=0.6)
        d_.set_xticks(range(3)); d_.set_xticklabels(["97", "113", "114"]); d_.set_xlabel("modulus p")
    d_.set_ylabel("k90 at 80k"); d_.set_ylim(0, 50); d_.set_title("(c) moduli", fontsize=8.5)
    save(fig, "combo", mode)



# ------------------------------------------------------------------ report appendix: H2 paired difference in q
def fig_h2app(mode):
    if mode == "slide":
        return
    style(8.5)
    fig, c_ = plt.subplots(figsize=(2.9, 1.9), layout="constrained")
    q = pd.read_csv(os.path.join(ROOT, "figures", "h2_q.csv")).pivot(index="seed", columns="network", values="q")
    ref = q["stablemax_wd2 80k"]
    comps = [("stablemax_wd0 80k", L0, "λ=0"), ("untrained (epoch 0)", GRAY, "init"), ("softmax_wd0 80k", GOLD, "Softmax\nλ=0")]
    for j, (col, cc, _) in enumerate(comps):
        d = (q[col] - ref).values
        c_.scatter(j + np.linspace(-0.12, 0.12, 5), d, s=5, color=cc)
        mu, se = d.mean(), d.std(ddof=1) / np.sqrt(5)
        c_.errorbar(j + 0.3, mu, yerr=2.776 * se, fmt="s", color=INK, ms=2, capsize=1.5, lw=0.8)
    c_.axhspan(-0.05, 0.05, color="#E6E9EE", lw=0, zorder=0); c_.axhline(0, color="#9AA6B8", lw=0.5)
    c_.set_xticks(range(3)); c_.set_xticklabels([x[2] for x in comps], fontsize=6.5, linespacing=0.95); c_.set_xlim(-0.4, 2.55); c_.set_ylim(-0.06, 0.06)
    c_.set_ylabel("q − q(λ=2)"); c_.set_title("H2: paired Δq", fontsize=8.5)
    save(fig, "h2app", mode)


# ------------------------------------------------------------------ slide 7, simplified: one line per intervention
def fig_switch2(mode):
    """Median over seeds (band: min-max) of k90 after each intervention; labels at the line ends instead of a legend."""
    w, h, fs = (16.6, 6.3, 25)
    style(fs)
    fig, ax = plt.subplots(1, 2, figsize=(w, h), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]})
    a = ax[0]
    arms = [("switch_wd2_seed{s}", "switch80k_wd2_seed{s}", L2, "weight decay\nswitched on"),
            ("switch_wd0_seed{s}", "switch80k_wd0_seed{s}", L0, "no decay,\ncontinued"),
            ("exact40k_wd0_seed{s}", "exact40k_wd0_seed{s}", GOLD, "no decay,\nexact gradients"),
            ("shrink40k_wd0_seed{s}", None, GRAY, "shrunk once,\nno decay")]
    grid = np.unique(np.round(np.logspace(2, np.log10(4.01e4), 220)))
    for grok_name, other, c, lab in arms:
        ys = []
        for s in SEEDS:
            name = grok_name if s in (1, 3) else other
            if name is None:
                continue
            fp = os.path.join(ROOT, "runs_switch", name.format(s=s), "metrics.csv")
            if not os.path.exists(fp):
                continue
            r = pd.read_csv(fp).dropna(subset=["k90"])
            x = (r.epoch - r.epoch.iloc[0] + 100).values
            y = r.k90.astype(float).values
            yi = np.interp(grid, x, y, right=np.nan)
            ys.append(yi)
        Y = np.array(ys)
        ok = ~np.isnan(Y).any(axis=0)
        g, med, lo, hi = grid[ok], np.median(Y[:, ok], 0), Y[:, ok].min(0), Y[:, ok].max(0)
        a.plot(g, med, color=c, lw=4.5 if c == L0 else 4, zorder=4 if c == L0 else 3)
        pos = {L2: (560, 25.5), L0: (5600, 40.5), GOLD: (4.4e4, 31.5), GRAY: (4.4e4, 18.5)}[c]
        a.text(*pos, lab, color=c, fontsize=fs - 3, va="center", linespacing=0.95, fontweight="bold")
    a.fill_between([100, 4e4], 11, 16, color=L2, alpha=0.08, lw=0)
    a.text(6000, 12.0, "range with decay from the start", color=L2, fontsize=fs - 5)
    a.set_xscale("log"); a.set_xlim(100, 2.2e5); a.set_ylim(8, 46); a.minorticks_off()
    a.set_xticks([1e2, 1e3, 1e4]); a.spines["bottom"].set_bounds(100, 4e4)
    a.set_xlabel("epochs after the change (log scale)"); a.set_ylabel("k90  (lower = sparser)")
    a.set_title("k90 after the change (median of 5 seeds)")
    b = ax[1]
    rows = []
    for s in SEEDS:
        def last(name):
            fp = os.path.join(ROOT, "runs_switch", name, "metrics.csv")
            return float(pd.read_csv(fp).k90.iloc[-1]) if os.path.exists(fp) else np.nan
        rows.append(dict(control=last(f"switch_wd0_seed{s}" if s in (1, 3) else f"switch80k_wd0_seed{s}"),
                         exact=last(f"exact40k_wd0_seed{s}"),
                         switch=last(f"switch_wd2_seed{s}" if s in (1, 3) else f"switch80k_wd2_seed{s}")))
    t = pd.DataFrame(rows)
    cats = [("control", L0, "no\ndecay"), ("exact", GOLD, "exact\ngradients"), ("switch", L2, "decay\non")]
    for j, (col, c, lab) in enumerate(cats):
        v = t[col].values
        b.scatter(j + np.linspace(-0.15, 0.15, 5), v, color=c, s=120)
        b.plot([j - 0.25, j + 0.25], [np.nanmedian(v)] * 2, color=c, lw=4)
    b.set_xticks(range(3)); b.set_xticklabels([c[2] for c in cats]); b.set_ylim(8, 46); b.set_xlim(-0.5, 2.5)
    b.set_ylabel("final k90"); b.set_title("Where each seed ends")
    save(fig, "switch", mode)


# ------------------------------------------------------------------ slide 9, simplified: the slide-6 gap plot at each modulus
def fig_modgap(mode):
    """Slide 9: one grouped bar chart. Per modulus, the k90 gap after 80k epochs and at equal test accuracy."""
    w, h, fs = (16.6, 6.3, 26)
    style(fs)
    mc = pd.read_csv(os.path.join(ROOT, "figures", "modulus.csv"))
    mods = (113, 114, 97)
    res = {"80k": [], "matched": []}
    for p in mods:
        g80, gm = [], []
        for s in SEEDS:
            r0 = mc[(mc.p == p) & (mc.wd == 0) & (mc.seed == s)].iloc[0]
            r2 = mc[(mc.p == p) & (mc.wd == 2) & (mc.seed == s)].iloc[0]
            g80.append(r0.k90_final - r2.k90_final)
            pe = os.path.join(ROOT, "runs_perepoch", f"stablemax_wd2_seed{s}" if p == 113 else f"p{p}_stablemax_wd2_seed{s}")
            r2e = pd.read_csv(os.path.join(pe, "metrics.csv")).dropna(subset=["k90"])
            gm.append(r0.k90_final - r2e[r2e.test_acc >= r0.test_final].k90.iloc[0])
        for key, d in (("80k", g80), ("matched", gm)):
            d = np.array(d, float)
            res[key].append((d.mean(), 2.776 * d.std(ddof=1) / np.sqrt(5)))
    fig, a = plt.subplots(figsize=(w, h), layout="constrained")
    x = np.arange(3); bw = 0.34
    for k, (key, c, lab) in enumerate((("80k", "#2c6fbb", "after 80k epochs"), ("matched", "#9cc0e6", "at equal test accuracy"))):
        mu = np.array([m for m, _ in res[key]]); ci = np.array([e for _, e in res[key]])
        xs = x + (k - 0.5) * bw
        a.bar(xs, mu, bw * 0.92, color=c, label=lab, zorder=2)
        a.errorbar(xs, mu, yerr=ci, fmt="none", ecolor=INK, capsize=8, lw=2.5, zorder=3)
        for xi, m, e in zip(xs, mu, ci):
            a.text(xi, m + e + 0.8, f"{m:.1f}", ha="center", va="bottom", color=INK, fontweight="bold", zorder=4,
                   bbox=dict(facecolor="white", edgecolor="none", pad=2))
    a.axhline(5, ls="--", color=MUTED, lw=2, zorder=1)
    a.text(2.62, 5.5, "threshold 5", color=MUTED, fontsize=fs - 4, ha="right", va="bottom")
    a.set_xticks(x); a.set_xticklabels(["p = 113 (main)", "p = 114", "p = 97"])
    a.set_ylim(0, 30); a.set_xlim(-0.55, 2.65)
    a.set_ylabel("extra frequencies\nwithout weight decay")
    a.legend(frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.08))
    a.tick_params(axis="x", length=0)
    save(fig, "modulus", mode)


# ------------------------------------------------------------------ simple one-message slide charts (slides 6-8)
def _bars(a, labels, vals, lo, hi, colors, fs, fmt="{:.1f}"):
    x = np.arange(len(vals))
    a.bar(x, vals, 0.62, color=colors, zorder=2)
    a.errorbar(x, vals, yerr=[np.array(vals) - lo, np.array(hi) - vals], fmt="none", ecolor=INK, capsize=9, lw=2.5, zorder=3)
    for xi, v, h in zip(x, vals, hi):
        a.text(xi, h + 0.8, fmt.format(v), ha="center", va="bottom", fontweight="bold", color=INK, zorder=4,
               bbox=dict(facecolor="white", edgecolor="none", pad=2))
    a.set_xticks(x); a.set_xticklabels(labels); a.tick_params(axis="x", length=0)


def fig_gap_simple(mode):
    style(26)
    h1 = pd.read_csv(os.path.join(ROOT, "figures", "h1_stats.csv"))
    fig, a = plt.subplots(figsize=(10.4, 6.4), layout="constrained")
    vals, lo, hi = [], [], []
    for col in ("dk90_H1a", "dk90_H1b"):
        d = h1[col].values.astype(float); mu, e = d.mean(), 2.776 * d.std(ddof=1) / np.sqrt(5)
        vals.append(mu); lo.append(mu - e); hi.append(mu + e)
    _bars(a, ["after 80k epochs", "at equal\ntest accuracy"], vals, lo, hi, ["#2c6fbb", "#9cc0e6"], 26)
    a.axhline(5, ls="--", color=MUTED, lw=2, zorder=1)
    a.text(1.95, 5.5, "threshold 5", color=MUTED, fontsize=22, ha="right", va="bottom")
    a.set_ylim(0, 30); a.set_xlim(-0.55, 2.0)
    a.set_ylabel("extra frequencies\nwithout weight decay")
    save(fig, "gap", mode)


def fig_switch_simple(mode):
    style(26)
    names = {"before": None,
             "control": lambda s: f"switch_wd0_seed{s}" if s in (1, 3) else f"switch80k_wd0_seed{s}",
             "exact": lambda s: f"exact40k_wd0_seed{s}",
             "switch": lambda s: f"switch_wd2_seed{s}" if s in (1, 3) else f"switch80k_wd2_seed{s}"}
    def k90(name, first):
        r = pd.read_csv(os.path.join(ROOT, "runs_switch", name, "metrics.csv")).dropna(subset=["k90"])
        return float(r.k90.iloc[0] if first else r.k90.iloc[-1])
    vals, lo, hi = [], [], []
    for key in ("before", "control", "exact", "switch"):
        if key == "before":
            d = np.array([k90(names["switch"](s), True) for s in SEEDS])
        else:
            d = np.array([k90(names[key](s), False) for s in SEEDS])
        vals.append(d.mean()); lo.append(d.min()); hi.append(d.max())
    fig, a = plt.subplots(figsize=(10.4, 6.4), layout="constrained")
    a.axhspan(11, 16, color=L2, alpha=0.10, lw=0, zorder=0)
    a.text(3, 21, "range with decay\nfrom the start", color=L2, fontsize=20, ha="center", va="bottom")
    _bars(a, ["before", "no decay\n+5k epochs", "exact gradients\n+40k epochs", "decay on\n+5k epochs"],
          vals, lo, hi, [GRAY, L0, GOLD, L2], 26)
    a.set_ylim(0, 50); a.set_xlim(-0.55, 3.55)
    a.set_ylabel("k90  (lower = sparser)")
    save(fig, "switch", mode)


def fig_roles_simple(mode):
    style(26)
    sf = pd.read_csv(os.path.join(ROOT, "figures", "freq_single.csv"))
    g = sf[sf.pair == "matched"]
    fig, a = plt.subplots(figsize=(9.6, 6.4), layout="constrained")
    a.plot([0, 35], [0, 35], color=MUTED, ls="--", lw=2, zorder=1)
    a.scatter(100 * g.drop_lam0, 100 * g.drop_lam2, color=INK, alpha=0.8, s=140, zorder=2)
    a.set_xlim(0, 35); a.set_ylim(0, 35); a.set_aspect("equal"); a.set_xticks([10, 20, 30])  # keep the corner clear
    a.set_xlabel("accuracy lost, no-decay network (pts)")
    a.set_ylabel("accuracy lost,\nwith-decay network (pts)")
    save(fig, "roles", mode)


# ------------------------------------------------------------------ slide 7 (time course) and slide 9 (dumbbell)
def fig_switch_lines(mode):
    style(26)
    fig, a = plt.subplots(figsize=(10.4, 6.4), layout="constrained")
    arms = [("switch_wd0_seed{s}", "switch80k_wd0_seed{s}", L0, "no decay"),
            ("exact40k_wd0_seed{s}", "exact40k_wd0_seed{s}", GOLD, "no decay,\nexact gradients"),
            ("switch_wd2_seed{s}", "switch80k_wd2_seed{s}", L2, "decay\nswitched on")]
    grid = np.unique(np.round(np.logspace(2, np.log10(4.01e4), 220)))
    for grok_name, other, c, lab in arms:
        ys = []
        for s in SEEDS:
            r = pd.read_csv(os.path.join(ROOT, "runs_switch", (grok_name if s in (1, 3) else other).format(s=s),
                                         "metrics.csv")).dropna(subset=["k90"])
            ys.append(np.interp(grid, (r.epoch - r.epoch.iloc[0] + 100).values, r.k90.astype(float).values, right=np.nan))
        Y = np.array(ys); ok = ~np.isnan(Y).any(0)
        lw, z = {L0: (3, 4), GOLD: (6, 3)}.get(c, (5, 2))  # blue drawn thin on top: it overlaps gold for ~5k epochs
        a.plot(grid[ok], np.median(Y[:, ok], 0), color=c, lw=lw, zorder=z)
        pos = {L0: (1800, 32.6), GOLD: (4.4e4, 32.0), L2: (800, 26)}[c]
        a.text(*pos, lab, color=c, fontsize=24, fontweight="bold", va="center", linespacing=0.95)
    a.fill_between([100, 4e4], 11, 16, color=L2, alpha=0.10, lw=0)
    a.text(4.4e4, 13.5, "trained with\ndecay from\nthe start", color=L2, fontsize=20, va="center", linespacing=1.15)
    a.set_xscale("log"); a.set_xlim(100, 3e5); a.set_ylim(8, 44); a.minorticks_off()
    # x is (epochs after the change) + 100, so x = 100 is the moment of the change
    a.set_xticks([100, 1100, 10100]); a.set_xticklabels(["0", "1,000", "10,000"]); a.spines["bottom"].set_bounds(100, 4e4)
    a.set_xlabel("epochs after the change (log scale, shifted by 100)"); a.set_ylabel("k90  (lower = sparser)")
    save(fig, "switch", mode)


def fig_mod_dumbbell(mode):
    style(26)
    mc = pd.read_csv(os.path.join(ROOT, "figures", "modulus.csv"))
    mods = (113, 114, 97)
    fig, a = plt.subplots(figsize=(10.4, 6.4), layout="constrained")
    for row, p in enumerate(mods):
        y = len(mods) - 1 - row
        g80, gm = [], []
        for s in SEEDS:
            r0 = mc[(mc.p == p) & (mc.wd == 0) & (mc.seed == s)].iloc[0]
            r2 = mc[(mc.p == p) & (mc.wd == 2) & (mc.seed == s)].iloc[0]
            g80.append(r0.k90_final - r2.k90_final)
            pe = os.path.join(ROOT, "runs_perepoch", f"stablemax_wd2_seed{s}" if p == 113 else f"p{p}_stablemax_wd2_seed{s}")
            r2e = pd.read_csv(os.path.join(pe, "metrics.csv")).dropna(subset=["k90"])
            gm.append(r0.k90_final - r2e[r2e.test_acc >= r0.test_final].k90.iloc[0])
        m80, mm = np.mean(g80), np.mean(gm)
        e80, em = (2.776 * np.std(g, ddof=1) / np.sqrt(len(g)) for g in (g80, gm))  # 95% t-interval, df 4
        a.plot([mm, m80], [y, y], color="#C9D3E3", lw=8, zorder=1, solid_capstyle="round")
        for mu, e in ((m80, e80), (mm, em)):
            a.errorbar(mu, y, xerr=e, fmt="none", ecolor=INK, elinewidth=2.5, capsize=10, capthick=2.5, zorder=2)
        a.scatter([m80], [y], s=600, color="#2c6fbb", zorder=3)
        a.scatter([mm], [y], s=600, color="#9cc0e6", edgecolor="#2c6fbb", lw=2, zorder=3)
        a.text(m80, y + 0.2, f"{m80:.1f}", va="bottom", ha="center", fontweight="bold", color=INK)
        a.text(mm, y + 0.2, f"{mm:.1f}", va="bottom", ha="center", fontweight="bold", color=INK)
    top = len(mods) - 1
    a.text(19.8, top + 0.72, "after 80k epochs", color="#2c6fbb", ha="center", fontsize=22)
    a.text(0.6, top + 0.62, "at equal\naccuracy", color="#5d8fc9", ha="center", fontsize=22, va="bottom", linespacing=0.95)
    a.axvline(5, ls="--", color=MUTED, lw=2, zorder=0)
    a.text(5.4, -0.55, "threshold 5", color=MUTED, fontsize=20, va="center")
    a.text(27.8, -0.55, "whiskers: 95% CI", color=MUTED, fontsize=20, va="center", ha="right")
    a.set_yticks(range(len(mods))); a.set_yticklabels([f"p = {p}" + (" (main)" if p == 113 else "") for p in reversed(mods)])
    a.set_xlim(-3.5, 28); a.set_ylim(-0.8, top + 1.25)
    a.set_xlabel("extra frequencies without weight decay")
    a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
    save(fig, "modulus", mode)


FIGS = dict(combo=fig_combo, main=fig_main, h2app=fig_h2app, grok=fig_grok, gap=fig_gap_simple, sweep=fig_sweep, switch=fig_switch_lines, switch_bars=fig_switch_simple, roles=fig_roles_simple, gap_old=fig_gap, roles_old=fig_roles, switch2=fig_switch2, modulus=fig_mod_dumbbell, modulus_bars=fig_modgap, switch_old=fig_switch, modulus_old=fig_modulus)

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        for mode in ("slide", "report"):
            FIGS[n](mode)
        print("wrote", n)
