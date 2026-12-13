"""H2 as a paired comparison (midway feedback: overlapping intervals do not show two algorithms are the same).

  python scripts/h2_paired.py   (needs figures/h2_q.csv from h2_pizza.py)  -> figures/h2_paired.csv

For each seed, the paired difference in distance irrelevance d_s = q(lambda=0) - q(lambda=2), both at 80k. Reported:
mean, 95% t-interval (df 4), and an equivalence test (TOST): the two networks count as "equivalent on q" if the 90%
t-interval of d lies inside (-delta, +delta). delta = 0.05, i.e. 5% of the distance between a synthetic Clock
(q = 0.994) and a synthetic Pizza (q = 0.000). For scale, the same paired difference is also computed for
  untrained (epoch 0) minus lambda=2 at 80k, and Softmax lambda=0 (never generalizes) minus lambda=2,
so a reader can see whether the lambda gap is larger than the gap between a trained and an untrained network.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T975_4, T95_4 = 2.776, 2.132  # t quantiles, df = 4
DELTA = 0.05


def summary(d, name):
    d = np.asarray(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    lo90, hi90 = m - T95_4 * se, m + T95_4 * se
    return dict(comparison=name, per_seed=" ".join(f"{x:+.4f}" for x in d), mean=m,
                ci95_lo=m - T975_4 * se, ci95_hi=m + T975_4 * se, ci90_lo=lo90, ci90_hi=hi90,
                equivalent_within_delta=bool(-DELTA < lo90 and hi90 < DELTA))


def main():
    q = pd.read_csv(os.path.join(ROOT, "figures", "h2_q.csv")).pivot(index="seed", columns="network", values="q")
    ref = q["stablemax_wd2 80k"]
    rows = [summary(q["stablemax_wd0 80k"] - ref, "StableMax lambda=0 minus lambda=2 (80k)"),
            summary(q["untrained (epoch 0)"] - ref, "untrained minus lambda=2 (scale reference)"),
            summary(q["softmax_wd0 80k"] - ref, "Softmax lambda=0 (no generalization) minus lambda=2")]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "figures", "h2_paired.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))
    print(f"\nEquivalence margin delta = {DELTA} on q (synthetic Clock 0.994, synthetic Pizza 0.000).")


if __name__ == "__main__":
    main()
