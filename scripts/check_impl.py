"""Sanity checks for our implementation (run: python scripts/check_impl.py).

1. StableMax CE equals Softmax CE applied to g(z) (Prieto et al. Prop. 1).
2. ⊥AdamW gradient is orthogonal to the weights and keeps the gradient norm.
3. k90: a pure 5-frequency matrix gives k90 <= 5; projecting W0 out of W0 + sparse signal recovers it.
4. Dataset: 12,769 pairs, 5,107 train / 7,662 test at 40%, splits identical across calls.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grok.data import make_split  # noqa: E402
from grok.metrics import k90, freq_energy, k_frac  # noqa: E402
from grok.model import MLP, stablemax_ce, softmax_ce, OrthoAdamW  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)

# 1. StableMax == Softmax(g(z))
z = torch.randn(64, 113) * 30
y = torch.randint(0, 113, (64,))
g = torch.where(z >= 0, torch.log1p(z), -torch.log1p(-z))
assert torch.allclose(stablemax_ce(z, y), softmax_ce(g, y), atol=1e-10)
z.requires_grad_(True); stablemax_ce(z, y).backward(); assert torch.isfinite(z.grad).all()
print("1. StableMax CE == Softmax CE on g(z), finite gradients: OK")

# 2. ⊥AdamW projection
m = MLP()
x = torch.randn(32, 226); yy = torch.randint(0, 113, (32,))
softmax_ce(m(x), yy).backward()
before = [p.grad.norm().item() for p in m.parameters()]
opt = OrthoAdamW(m.parameters(), lr=0.0)  # lr 0: we only inspect the projected grads
w_before = [p.detach().clone() for p in m.parameters()]
opt.step()
for p, w0, n0 in zip(m.parameters(), w_before, before):
    cos = (p.grad.reshape(-1) @ w0.reshape(-1)) / (p.grad.norm() * w0.norm())
    assert abs(cos) < 1e-10 and abs(p.grad.norm().item() - n0) < 1e-10 * max(1, n0)
print("2. ⊥AdamW: gradient orthogonal to weights, norm preserved: OK")

# 3. k90 on synthetic matrices
P = 113
rng = np.random.RandomState(0)
freqs = [3, 17, 29, 40, 55]
rows = [np.cos(2 * np.pi * f * np.arange(P) / P + rng.uniform(0, 6.28)) for f in freqs for _ in range(40)]
S = np.concatenate([np.array(rows), np.array(rows)], axis=1)  # (200, 226)
assert k90(S) <= 5, k90(S)
top = np.argsort(freq_energy(S))[::-1][:5] + 1
assert sorted(top) == freqs, top
W0 = rng.randn(200, 226)
assert k90(W0) > 40
assert k90(10 * W0 + S, W0) <= 5  # init residue removed exactly (S nearly orthogonal to W0)
print(f"3. k90: sparse toy = {k90(S)}, random = {k90(W0)}, (10*W0 + sparse) after projection = {k90(10*W0 + S, W0)}: OK")

# 4. data
d1, d2 = make_split(seed=3), make_split(seed=3)
assert len(d1["train_idx"]) + len(d1["test_idx"]) == 12769
assert (d1["train_idx"] == d2["train_idx"]).all()
assert set(d1["train_idx"]).isdisjoint(d1["test_idx"])
assert (d1["x_train"].sum(1) == 2).all()
assert ((d1["x_train"][:, :P].argmax(1) + d1["x_train"][:, P:].argmax(1)) % P == d1["y_train"]).all()
print(f"4. data: {len(d1['train_idx'])} train / {len(d1['test_idx'])} test, deterministic, disjoint, labels correct: OK")
