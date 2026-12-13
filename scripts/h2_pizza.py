"""H2 (Clock vs. Pizza): distance irrelevance q (Zhong et al., NeurIPS 2023), our own implementation.

  python scripts/h2_pizza.py   -> figures/h2_q.csv, prints intervals

Correct logit Q[a, b] = logit of class (a + b) mod p on input (a, b), over all p^2 pairs.
  q = mean_d std(Q[a, b] : a - b = d mod p) / std(Q[a, b] over all pairs)
Clock: the correct logit does not depend on the distance a - b, so q is near 1. Pizza: it scales with
|cos(w (a - b) / 2)|, so most of its variance is between distances and q is near 0.
H2 (proposal): Clock if q >= 0.4. Refuted if the 95% t-intervals over seeds with and without weight decay
are disjoint; supported if they overlap and both lie on the same side of 0.4; otherwise inconclusive.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from grok.data import all_pairs, one_hot_inputs, P  # noqa: E402
from grok.model import MLP  # noqa: E402

torch.set_default_dtype(torch.float64)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}  # t quantiles, no scipy dependency
pairs, labels = all_pairs(P)
X = one_hot_inputs(pairs, P)
a_idx, b_idx = pairs[:, 0], pairs[:, 1]


def distance_irrelevance(logits):
    """logits: (p^2, p) in the order of all_pairs."""
    L = np.asarray(logits)
    Q = L[np.arange(len(L)), (a_idx + b_idx) % P]
    d = (a_idx - b_idx) % P
    within = np.mean([Q[d == k].std() for k in range(P)])
    return float(within / Q.std())


def sanity():
    rng = np.random.default_rng(0)
    c = np.arange(P)
    out = {}
    for name in ("clock", "pizza"):
        L = np.zeros((P * P, P))
        for w in (2 * np.pi * k / P for k in (4, 17, 32)):
            base = np.cos(w * ((a_idx + b_idx)[:, None] - c[None, :]))
            # Clock: amplitude random per pair, independent of distance; Pizza: amplitude |cos(w (a-b)/2)|
            amp = rng.uniform(0.5, 1.5, (P * P, 1)) if name == "clock" else np.abs(np.cos(w * (a_idx - b_idx) / 2))[:, None]
            L += amp * base
        out[name] = distance_irrelevance(L)
    # The Pizza case is the real test. The Clock case is near 1 by construction (random per-pair amplitude); an ideal
    # Clock has a constant correct logit, where q is 0/0. So q near 1 means "not Pizza", not proof of a Clock.
    assert out["clock"] > 0.9 and out["pizza"] < 0.2, out
    print("sanity: synthetic clock q = %.3f, pizza q = %.3f" % (out["clock"], out["pizza"]))


def q_of(path):
    m = MLP()
    m.load_state_dict(torch.load(path))
    with torch.no_grad():
        return distance_irrelevance(m(X).numpy())


def ci(x):
    x = np.asarray(x, float)
    h = T975[len(x) - 1] * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def main():
    sanity()
    ck = lambda run, ep, base="runs": os.path.join(ROOT, base, run, "checkpoints", f"epoch_{ep:06d}.pt")
    rows = []
    for s in range(5):
        for arm in ("stablemax_wd0", "stablemax_wd2", "softmax_wd2", "ortho_softmax", "softmax_wd0"):
            rows.append(dict(seed=s, network=f"{arm} 80k", q=q_of(ck(f"{arm}_seed{s}", 80000))))
        # untrained baseline: the shared epoch-0 network of this seed (same init for every arm)
        rows.append(dict(seed=s, network="untrained (epoch 0)", q=q_of(ck(f"stablemax_wd2_seed{s}", 0))))
    for s, t0 in ((1, 71400), (3, 73200)):
        rows.append(dict(seed=s, network="stablemax_wd0 grokked (t99)", q=q_of(ck(f"stablemax_wd0_seed{s}", t0))))
        rows.append(dict(seed=s, network="switch lambda=2 +5k", q=q_of(ck(f"switch_wd2_seed{s}", t0 + 5000, "runs_switch"))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "figures", "h2_q.csv"), index=False)
    print(df.pivot(index="network", columns="seed", values="q").round(3).to_string())
    print()
    res = {}
    for net in ("stablemax_wd0 80k", "stablemax_wd2 80k", "softmax_wd2 80k", "ortho_softmax 80k", "softmax_wd0 80k",
                "untrained (epoch 0)"):
        res[net] = ci(df[df.network == net].q)
        print("%-20s mean q %.3f  95%% CI [%.3f, %.3f]" % ((net,) + res[net]))
    (_, l0, h0), (_, l2, h2) = res["stablemax_wd0 80k"], res["stablemax_wd2 80k"]
    disjoint = h0 < l2 or h2 < l0
    same_side = (h0 < 0.4 and h2 < 0.4) or (l0 >= 0.4 and l2 >= 0.4)
    verdict = "refuted" if disjoint else ("supported" if same_side else "inconclusive")
    print(f"\nH2 (StableMax lambda=0 vs 2, 80k, n=5): {verdict}")


if __name__ == "__main__":
    main()
