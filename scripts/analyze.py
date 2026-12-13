"""Curves and the key figure from runs/*/metrics.csv.

  python scripts/analyze.py [runs_dir]  -> figures/curves_seed0.png, figures/key_k90.png, prints a table

k90 is read at three points per run (proposal Sec. 3): the first logged epoch with test acc >= 99%
(t99), the first logged epoch >= 2*t99, and the final epoch (equal steps). Runs that never reach
99% get NaN at t99 and 2*t99.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

ARMS = [  # (arm key, label, color)
    ("softmax_wd2", "Softmax + WD\n(baseline)", "#2f6db5"),
    ("stablemax_wd2", "StableMax + WD", "#5aa05a"),
    ("stablemax_wd0", "StableMax, λ=0", "#d1782c"),
    ("softmax_wd0", "Softmax, λ=0\n(control)", "#999999"),
    ("ortho_softmax", "⊥AdamW", "#8a5cb8"),
]


# two-sided 95% t critical values by df (proposal: t-interval, n=5 seeds -> df=4)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs")


def load():
    runs = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*", "metrics.csv"))):
        cfg = json.load(open(os.path.join(os.path.dirname(d), "config.json")))
        df = pd.read_csv(d)
        arm = cfg["name"].rsplit("_seed", 1)[0]
        runs.append(dict(arm=arm, seed=cfg["seed"], wd=cfg["wd"], epochs=cfg["epochs"], df=df))
    return runs


def readouts(df):
    hit = df.index[df.test_acc >= 0.99]
    out = dict(t99=np.nan, k90_t99=np.nan, k90_2t99=np.nan, final_epoch=int(df.epoch.iloc[-1]),
               k90_final=df.k90.iloc[-1], test_final=df.test_acc.iloc[-1])
    if len(hit):
        t = int(df.epoch[hit[0]])
        out["t99"], out["k90_t99"] = t, df.k90[hit[0]]
        later = df.index[df.epoch >= 2 * t]
        if len(later):
            out["k90_2t99"] = df.k90[later[0]]
    return out


def main():
    runs = load()
    if not runs:
        print("no runs yet"); return
    rows = [dict(arm=r["arm"], seed=r["seed"], **readouts(r["df"])) for r in runs]
    tab = pd.DataFrame(rows).sort_values(["arm", "seed"])
    print(tab.to_string(index=False))
    tab.to_csv(os.path.join(FIG, "readouts.csv"), index=False)

    # curves for seed 0: test acc, k90, weight norm
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for key, lab, c in ARMS:
        r = [r for r in runs if r["arm"] == key and r["seed"] == 0]
        if not r:
            continue
        df = r[0]["df"]
        lab1 = lab.replace("\n", " ")
        axs[0].plot(df.epoch, df.test_acc, color=c, label=lab1)
        axs[0].plot(df.epoch, df.train_acc, color=c, ls=":", lw=1)
        axs[1].plot(df.epoch[1:], df.k90[1:], color=c, label=lab1)
        axs[2].plot(df.epoch, df.weight_norm, color=c, label=lab1)
    axs[0].set_ylabel("accuracy (solid test, dotted train)")
    axs[1].set_ylabel("k90 (lower = sparser)"); axs[1].set_ylim(0, 57)
    axs[2].set_ylabel("‖θ‖₂"); axs[2].set_yscale("log")
    for ax in axs:
        ax.set_xscale("log"); ax.set_xlim(100, None); ax.set_xlabel("epoch (log scale)")
    axs[1].legend(frameon=False, fontsize=9)
    fig.suptitle("Seed 0, all arms (full batch, float64)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "curves_seed0.png"), dpi=200); plt.close(fig)

    # key figure: k90 per arm, one dot per seed, three readouts
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, col, title in zip(axs, ["k90_t99", "k90_2t99", "k90_final"],
                              ["at first epoch with ≥99% test acc", "at 2× that epoch", "at final epoch (equal steps)"]):
        for i, (key, lab, c) in enumerate(ARMS):
            v = tab.loc[tab.arm == key, col].dropna().values
            jitter = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else np.zeros(len(v))
            ax.scatter(i + jitter, v, color=c, s=30, zorder=3)
            if len(v) > 1:
                ax.errorbar(i + 0.25, v.mean(), yerr=T975[len(v) - 1] * v.std(ddof=1) / np.sqrt(len(v)), fmt="_", color=c, capsize=4)
        ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([a[1] for a in ARMS], fontsize=9)
        ax.axhline(50, color="k", lw=0.7, ls="--"); ax.set_title(title, fontsize=11)
    axs[0].text(4.4, 50.8, "random init", fontsize=8, ha="right")
    axs[0].set_ylabel("k90 (lower = sparser)"); axs[0].set_ylim(0, 57)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "key_k90.png"), dpi=200); plt.close(fig)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
