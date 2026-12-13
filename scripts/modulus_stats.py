"""Modulus ablation: does the picture at p = 113 hold for p = 114 (composite) and p = 97 (prime)?

  python scripts/modulus_stats.py   -> figures/modulus.csv (one row per p, lambda, seed), prints a summary

Runs: runs_mod/p{114,97}_stablemax_wd{0,2}_seed{0..4} (scripts/run_final.sh) and, for comparison, the p = 113 runs in
runs/. Per run: t99 (first logged epoch with >= 99% test accuracy), final test accuracy, final k90, weight norm, and the
top-10 first-layer frequencies at 80k. Per p: paired gap in k90 (lambda=0 minus lambda=2) at 80k and at matched test
accuracy (lambda=2 read at its first logged epoch with test accuracy >= the lambda=0 run's final accuracy; logged every
100 epochs, so coarser than the per-epoch H1b readout at p = 113). For p = 114 the prediction from the cosine argument
is that the frequencies used must not all share a factor with 114 = 2 * 3 * 19; we report the share of first-layer
energy at frequencies coprime to 114 (random weights: the coprime share of the 57 folded frequencies).
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from grok.metrics import freq_energy, k_frac, project_out  # noqa: E402

T975_4 = 2.776


def run_dir(p, wd, s):
    return os.path.join(ROOT, "runs" if p == 113 else "runs_mod",
                        f"stablemax_wd{wd}_seed{s}" if p == 113 else f"p{p}_stablemax_wd{wd}_seed{s}")


def ci(d):
    d = np.asarray(d, float)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    return m, m - T975_4 * se, m + T975_4 * se


def main():
    rows = []
    for p in (113, 114, 97):
        for wd in (0, 2):
            for s in range(5):
                d = run_dir(p, wd, s)
                if not os.path.exists(os.path.join(d, "metrics.csv")):
                    continue
                r = pd.read_csv(os.path.join(d, "metrics.csv"))
                last = r.iloc[-1]
                hit = r[r.test_acc >= 0.99]
                ck = os.path.join(d, "checkpoints", f"epoch_{int(last.epoch):06d}.pt")
                top, coprime = "", np.nan
                if os.path.exists(ck):
                    W = torch.load(ck)["layers.0.weight"]
                    W0 = torch.load(os.path.join(d, "checkpoints", "epoch_000000.pt"))["layers.0.weight"]
                    e = freq_energy(project_out(W, W0), p)
                    order = np.argsort(e)[::-1][:10] + 1
                    top = " ".join(map(str, order))
                    cop = np.array([math.gcd(f, p) == 1 for f in range(1, len(e) + 1)])
                    coprime = float(e[cop].sum() / e.sum())
                rows.append(dict(p=p, wd=wd, seed=s, epochs=int(last.epoch), t99=int(hit.epoch.iloc[0]) if len(hit) else np.nan,
                                 test_final=last.test_acc, k90_final=last.k90, norm=last.weight_norm,
                                 coprime_energy_share=coprime, top10=top))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "figures", "modulus.csv"), index=False)
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))
    print()
    for p in (113, 114, 97):
        a, b = df[(df.p == p) & (df.wd == 0)].set_index("seed"), df[(df.p == p) & (df.wd == 2)].set_index("seed")
        seeds = sorted(set(a.index) & set(b.index))
        if len(seeds) < 2:
            continue
        gap = (a.k90_final - b.k90_final).loc[seeds]
        matched = []
        for s in seeds:
            # matched accuracy needs every-epoch logs of the lambda=2 run (k90 falls ~1.5 per 10 epochs there)
            pe = os.path.join(ROOT, "runs_perepoch", f"stablemax_wd2_seed{s}" if p == 113 else f"p{p}_stablemax_wd2_seed{s}")
            r2 = pd.read_csv(os.path.join(pe, "metrics.csv")).dropna(subset=["k90"])
            hit = r2[r2.test_acc >= a.loc[s, "test_final"]]
            matched.append(a.loc[s, "k90_final"] - hit.k90.iloc[0] if len(hit) else np.nan)
        m80, lo80, hi80 = ci(gap)
        mm, lom, him = ci([x for x in matched if x == x])
        print(f"p={p}: k90 gap at 80k {gap.tolist()} mean {m80:.1f} [{lo80:.1f}, {hi80:.1f}];  at matched accuracy "
              f"{matched} mean {mm:.1f} [{lom:.1f}, {him:.1f}]")
        print(f"   t99 lambda=0 {a.t99.loc[seeds].tolist()}, lambda=2 {b.t99.loc[seeds].tolist()}; final test lambda=0 "
              f"{np.round(100 * a.test_final.loc[seeds], 1).tolist()}")
        if p == 114:
            cop = np.array([math.gcd(f, 114) == 1 for f in range(1, 58)])
            print(f"   coprime-to-114 energy share: lambda=0 {np.round(a.coprime_energy_share.loc[seeds], 3).tolist()}, "
                  f"lambda=2 {np.round(b.coprime_energy_share.loc[seeds], 3).tolist()} (uniform: {cop.mean():.3f})")


if __name__ == "__main__":
    main()
