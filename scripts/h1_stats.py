"""H1a/b/c paired statistics, StableMax lambda=0 vs lambda=2, seeds 0-4.

  python scripts/h1_stats.py  -> prints per-seed values and summaries, writes figures/h1_stats.csv

H1a  fixed budget:      dk90 = k90(lambda=0, 80k) - k90(lambda=2, 80k)
H1b  matched accuracy:  k90 of the lambda=2 run at the first epoch (per-epoch run, runs_perepoch/) whose test acc
                        reaches the lambda=0 run's final test acc, compared with k90(lambda=0, 80k)
H1c  functional:        dk_func at the final checkpoint (figures/kfunc.csv, threshold 0.99); lambda=0 runs that never
                        reach the threshold are censored (k_func > 113) and reported separately
Summaries: mean, sd, paired 95% t-interval, exact one-sided sign test (P[all n positive] = 2^-n).
"""
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = range(5)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def metrics(d, run):
    return pd.read_csv(os.path.join(ROOT, d, run, "metrics.csv"))


def summary(name, x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    n = len(x)
    m, s = x.mean(), x.std(ddof=1)
    half = T975[n - 1] * s / np.sqrt(n)
    k = int((x > 0).sum())
    p = sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n  # one-sided sign test, ties counted as failures
    print(f"{name:28s} n={n}  values={x.tolist()}  mean={m:.1f}  sd={s:.1f}  "
          f"95% CI=[{m - half:.1f}, {m + half:.1f}]  positive={k}/{n}  sign-test p={p:.3f}")


rows = []
kf = pd.read_csv(os.path.join(ROOT, "figures", "kfunc.csv"))
for s in SEEDS:
    m0 = metrics("runs", f"stablemax_wd0_seed{s}")
    m2 = metrics("runs", f"stablemax_wd2_seed{s}")
    pe = metrics("runs_perepoch", f"stablemax_wd2_seed{s}")
    f0, f2 = m0.iloc[-1], m2.iloc[-1]
    hit = pe[pe.test_acc >= f0.test_acc]
    match_epoch = int(hit.epoch.iloc[0]) if len(hit) else np.nan
    k90_match = float(hit.k90.iloc[0]) if len(hit) else np.nan

    def kfunc(run):
        r = kf[(kf.run == run) & (kf.readout == "final")]
        return float(r.k_func.iloc[0]) if len(r) else np.nan

    rows.append(dict(
        seed=s, lam0_test_final=f0.test_acc, lam0_grokked=bool((m0.test_acc >= 0.99).any()),
        k90_lam0_final=f0.k90, k90_lam2_final=f2.k90, dk90_H1a=f0.k90 - f2.k90,
        lam2_match_epoch=match_epoch, k90_lam2_match=k90_match, dk90_H1b=f0.k90 - k90_match,
        kfunc_lam0_final=kfunc(f"stablemax_wd0_seed{s}"), kfunc_lam2_final=kfunc(f"stablemax_wd2_seed{s}"),
    ))
tab = pd.DataFrame(rows)
tab["dkfunc_H1c"] = tab.kfunc_lam0_final - tab.kfunc_lam2_final
pd.set_option("display.width", 200)
print(tab.to_string(index=False))
print()
summary("H1a dk90 at 80k", tab.dk90_H1a)
summary("H1b dk90 at matched acc", tab.dk90_H1b)
summary("H1c dk_func (uncensored)", tab.dkfunc_H1c)
print(f"H1c censored (lambda=0 never reaches 0.99 full acc): seeds {tab.seed[tab.kfunc_lam0_final.isna()].tolist()}")
g = tab[tab.lam0_grokked]
summary("H1a, lambda=0 grokked only", g.dk90_H1a)
tab.to_csv(os.path.join(ROOT, "figures", "h1_stats.csv"), index=False)
