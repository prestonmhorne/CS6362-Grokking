"""Does the StableMax loss keep meaningful gradients at the logits our lambda=0 runs reach?

  python scripts/check_exact_loss.py [--ckpt PATH] [--seed S] [--n 400]

Takes a saturated lambda=0 checkpoint (default: seed 1 at 80k, largest logit ~2e9), computes the training logits,
and for n training samples compares the gradient of the loss with respect to the logits from
  old    grok.model.stablemax_ce        (log s(z_y) - log sum s(z_c); what all main runs used)
  exact  grok.model.stablemax_ce_exact  (log1p(sum_{c != y} s(z_c) / s(z_y)))
against a 50-digit reference computed with mpmath. Prints, for each loss: the fraction of samples whose loss is
exactly 0, whose correct-logit gradient is exactly 0, and the median / max relative error of the whole logit
gradient. Writes figures/exact_loss_check.csv.
"""
import argparse
import os
import sys

import mpmath as mp
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from grok.data import make_split  # noqa: E402
from grok.model import MLP, stablemax_ce, stablemax_ce_exact  # noqa: E402

mp.mp.dps = 50


def s_mp(x):
    return x + 1 if x >= 0 else 1 / (1 - x)


def ds_mp(x):
    return mp.mpf(1) if x >= 0 else 1 / (1 - x) ** 2


def ref_grad(z, y):
    """d/dz of -log(s(z_y) / sum_c s(z_c)) in 50-digit arithmetic."""
    z = [mp.mpf(float(v)) for v in z]
    S = mp.fsum(s_mp(v) for v in z)
    g = [ds_mp(v) / S for v in z]
    g[y] -= ds_mp(z[y]) / s_mp(z[y])
    loss = -mp.log(s_mp(z[y]) / S)
    return np.array([float(v) for v in g]), float(loss)


def torch_grad(fn, z, y):
    z = z.clone().requires_grad_(True)
    loss = fn(z, y, reduction="none")
    loss.sum().backward()
    return z.grad.detach().numpy(), loss.detach().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs/stablemax_wd0_seed1/checkpoints/epoch_080000.pt"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)

    d = make_split(113, 0.4, a.seed)
    m = MLP()
    m.load_state_dict(torch.load(a.ckpt))
    with torch.no_grad():
        Z = m(d["x_train"])
    idx = np.random.RandomState(0).choice(len(Z), a.n, replace=False)
    z, y = Z[idx], d["y_train"][idx]
    print(f"{os.path.relpath(a.ckpt, ROOT)}: largest |logit| {Z.abs().max().item():.3g}, "
          f"median correct logit {Z.gather(1, d['y_train'][:, None]).median().item():.3g}")

    ref = [ref_grad(z[i].numpy(), int(y[i])) for i in range(a.n)]
    G = np.stack([r[0] for r in ref])
    L = np.array([r[1] for r in ref])
    rows = []
    for name, fn in (("old", stablemax_ce), ("exact", stablemax_ce_exact)):
        g, loss = torch_grad(fn, z, y)
        rel = np.linalg.norm(g - G, axis=1) / np.linalg.norm(G, axis=1)
        gy = g[np.arange(a.n), y.numpy()]
        Gy = G[np.arange(a.n), y.numpy()]
        rel_y = np.abs(gy - Gy) / np.abs(Gy)
        row = dict(loss=name, zero_loss_frac=float(np.mean(loss == 0)),
                   zero_correct_grad_frac=float(np.mean(gy == 0)),
                   median_rel_err=float(np.median(rel)), max_rel_err=float(rel.max()),
                   median_rel_err_correct=float(np.median(rel_y)), max_rel_err_correct=float(rel_y.max()),
                   max_rel_err_loss=float(np.max(np.abs(loss - L) / L)))
        rows.append(row)
        print(f"  {name:5s}: loss exactly 0 in {row['zero_loss_frac']:.1%}; correct-logit gradient exactly 0 in "
              f"{row['zero_correct_grad_frac']:.1%}; relative error of the logit gradient: median "
              f"{row['median_rel_err']:.1e}, max {row['max_rel_err']:.1e} (correct logit: median "
              f"{row['median_rel_err_correct']:.1e}, max {row['max_rel_err_correct']:.1e}); loss max rel err "
              f"{row['max_rel_err_loss']:.1e}")
    print(f"  reference loss over these samples: median {np.median(L):.2e}, min {L.min():.2e}")
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    import csv
    with open(os.path.join(ROOT, "figures", "exact_loss_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
