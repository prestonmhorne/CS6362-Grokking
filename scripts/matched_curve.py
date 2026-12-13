"""k90 against test accuracy for every StableMax run, lambda=0 vs lambda=2 (midway plan, item 4; H1b caveat).

  python scripts/matched_curve.py   -> figures/matched_curve.png / .pdf

lambda=0: runs/stablemax_wd0_seed{s} (logged every 100 epochs). lambda=2: runs_perepoch/stablemax_wd2_seed{s}
(every epoch, first 1000 epochs) followed by runs/stablemax_wd2_seed{s} after epoch 1000. Points are drawn in time
order, so each line is one run's trajectory; the right panel zooms into test accuracy >= 90%.
Reading: the two arms follow the same curve up to about 98% test accuracy. Almost all of lambda=2's drop (k90 ~31 to
11-16) happens at 99-100%, a range lambda=0 runs barely reach (max ~99.4%), where they stay flat at 32-33; so the
figure cannot say whether lambda=0 would follow lambda=2 into the pruning phase.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = {0: "#2c6fbb", 2: "#c0392b"}


def load(lam, s):
    if lam == 0:
        return pd.read_csv(os.path.join(ROOT, "runs", f"stablemax_wd0_seed{s}", "metrics.csv"))
    a = pd.read_csv(os.path.join(ROOT, "runs_perepoch", f"stablemax_wd2_seed{s}", "metrics.csv"))
    b = pd.read_csv(os.path.join(ROOT, "runs", f"stablemax_wd2_seed{s}", "metrics.csv"))
    return pd.concat([a, b[b.epoch > a.epoch.max()]])


fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for s in range(5):
    for lam in (0, 2):
        df = load(lam, s).dropna(subset=["k90"])
        df = df[df.epoch > 0]
        for a in ax:
            a.plot(100 * df.test_acc, df.k90, c=C[lam], lw=0.8, alpha=0.7,
                   label=f"λ={lam}" if s == 0 else None)
        last = df.iloc[-1]
        ax[1].plot(100 * last.test_acc, last.k90, "o", c=C[lam], ms=4)
ax[0].set(xlabel="test accuracy (%)", ylabel="k90 (lower = sparser)", title="all epochs")
ax[1].set(xlabel="test accuracy (%)", xlim=(90, 100.3), title="test accuracy ≥ 90% (dots: 80k)")
ax[0].legend(frameon=False)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
    a.set_ylim(0, 55)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures", "matched_curve.png"), dpi=200)
fig.savefig(os.path.join(ROOT, "figures", "matched_curve.pdf"))
