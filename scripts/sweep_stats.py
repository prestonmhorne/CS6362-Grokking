"""H1lambda (dose response), StableMax lambda in {0, 0.1, 0.5, 1, 2}, seeds 0-4, final (80k) k90.

  python scripts/sweep_stats.py   -> figures/sweep.csv, prints per-seed Spearman rho and the verdict

Rule (midway report): supported if per-seed Spearman rho(lambda, k90) < 0 for every seed, refuted if rho >= 0 for
most seeds, otherwise inconclusive. Also: rho over lambda > 0 only, and t99 (first logged epoch >= 99% test).
"""
import math
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAMS = [0, 0.1, 0.5, 1, 2]


def spearman(x, y):
    rx, ry = pd.Series(x).rank(), pd.Series(y).rank()  # average ranks for ties
    return float(rx.corr(ry))


rows = []
for s in range(5):
    for lam in LAMS:
        df = pd.read_csv(os.path.join(ROOT, "runs", f"stablemax_wd{lam:g}_seed{s}", "metrics.csv"))
        hit = df.epoch[df.test_acc >= 0.99]
        rows.append(dict(seed=s, lam=lam, k90=int(df.k90.iloc[-1]), test=df.test_acc.iloc[-1],
                         t99=int(hit.iloc[0]) if len(hit) else None, norm=df.weight_norm.iloc[-1]))
d = pd.DataFrame(rows)
d.to_csv(os.path.join(ROOT, "figures", "sweep.csv"), index=False)
print(d.pivot(index="lam", columns="seed", values="k90").to_string())
print(d.pivot(index="lam", columns="seed", values="t99").to_string())

rho = [spearman(g.lam, g.k90) for _, g in d.groupby("seed")]
rho_pos = [spearman(g.lam, g.k90) for _, g in d[d.lam > 0].groupby("seed")]
neg = sum(r < 0 for r in rho)
n = len(rho)
p = sum(math.comb(n, j) for j in range(neg, n + 1)) / 2 ** n
verdict = "supported" if neg == n else ("refuted" if n - neg > n / 2 else "inconclusive")
print("rho all lambda:", [round(r, 2) for r in rho], f"-> {neg}/{n} negative, sign-test p = {p:.3f}: {verdict}")
print("rho lambda > 0:", [round(r, 2) for r in rho_pos])
pos = d[d.lam > 0]
print(f"lambda > 0 final k90 range: {pos.k90.min()}-{pos.k90.max()}")
