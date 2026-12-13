"""Data inspection figures and numbers for the Nov 4 idea/data presentation (no training needed).

Outputs to figures/ and prints a summary:
  data_samples.png      sample rows + the one-hot input of one example
  split_heatmap.png     which (a, b) cells are train vs test for seed 0
  label_counts.png      label counts in train / test for seed 0
  init_spectrum.png     first-layer Fourier energy at random init (dense end of k90)
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grok.data import all_pairs, split_indices, one_hot_inputs, P  # noqa: E402
from grok.metrics import freq_energy, k_frac  # noqa: E402
from grok.model import MLP  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
TRAIN_C, TEST_C = "#2f6db5", "#d9d9d9"

pairs, labels = all_pairs(P)
N = len(pairs)
tr, te = split_indices(N, 0.4, seed=0)

# ---- summary numbers
print(f"p = {P}; total pairs = {N}; train = {len(tr)}; test = {len(te)}")
mask = np.zeros(N, bool); mask[tr] = True
M = mask.reshape(P, P)
swap_in_train = M.T[~M]  # for each test (a,b): is (b,a) in train?
diag = np.eye(P, dtype=bool)[~M]
print(f"test pairs whose swap (b,a) is in train: {swap_in_train.mean():.1%} "
      f"(excluding a=b: {swap_in_train[~diag].mean():.1%})")
tc = np.bincount(labels[tr], minlength=P)
print(f"train label counts: min {tc.min()}, max {tc.max()}, mean {tc.mean():.1f}")
rng = np.random.RandomState(1)
show = rng.choice(N, 6, replace=False)
print("sample rows (a, b -> y):", [(int(pairs[i, 0]), int(pairs[i, 1]), int(labels[i])) for i in show])

# ---- figure: samples + one-hot
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw=dict(width_ratios=[1, 2.2]))
ax0.axis("off")
rows = [[str(pairs[i, 0]), str(pairs[i, 1]), str(labels[i]), "train" if mask[i] else "test"] for i in show]
tbl = ax0.table(cellText=rows, colLabels=["a", "b", "y", "split"], loc="center", cellLoc="center")
tbl.scale(1, 1.5); tbl.auto_set_font_size(False); tbl.set_fontsize(10)
ax0.set_title("Sample rows: y = (a+b) mod 113")
i0 = show[0]
x = one_hot_inputs(pairs[[i0]], P)[0].numpy()
ax1.bar(np.arange(2 * P), x, width=1.0, color=TRAIN_C)
ax1.axvline(P - 0.5, color="k", lw=0.8, ls="--")
ax1.set_xlim(-1, 2 * P); ax1.set_yticks([0, 1]); ax1.set_xlabel("input index (0–112: one-hot a, 113–225: one-hot b)")
ax1.set_title(f"Model input for (a={pairs[i0,0]}, b={pairs[i0,1]}): 226-dim, two ones")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "data_samples.png"), dpi=200); plt.close(fig)

# ---- figure: split heatmap + label structure
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4.6))
ax0.imshow(M, cmap=matplotlib.colors.ListedColormap([TEST_C, TRAIN_C]), origin="lower", interpolation="nearest")
ax0.set_xlabel("b"); ax0.set_ylabel("a")
ax0.set_title(f"Train (blue, {len(tr)}) vs test (grey, {len(te)})")
im = ax1.imshow(labels.reshape(P, P), cmap="twilight", origin="lower", interpolation="nearest")
ax1.set_xlabel("b"); ax1.set_ylabel("a"); ax1.set_title("Label (a+b) mod 113: constant on anti-diagonals")
fig.colorbar(im, ax=ax1, fraction=0.046)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "split_heatmap.png"), dpi=200); plt.close(fig)

# ---- figure: label counts
fig, ax = plt.subplots(figsize=(8, 3))
ax.bar(np.arange(P), tc, width=1.0, color=TRAIN_C, label="train (seed 0)")
ax.axhline(len(tr) / P, color="k", lw=1, ls="--", label=f"uniform = {len(tr)/P:.1f}")
ax.set_xlabel("label y"); ax.set_ylabel("# train pairs"); ax.legend(frameon=False, loc="lower right")
ax.set_title(f"Train label counts: {tc.min()}–{tc.max()} per class (113 per class in the full set)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "label_counts.png"), dpi=200); plt.close(fig)

# ---- figure: random-init spectrum and k90 (the dense reference point)
ks, specs = [], []
for s in range(5):
    torch.manual_seed(s)
    W = MLP().double().W1.detach()
    e = freq_energy(W, P)
    specs.append(e / e.sum()); ks.append(k_frac(e, 0.9))
# a perfectly sparse toy: 5 frequencies only
cols = []
rng = np.random.RandomState(0)
for f in [14, 35, 41, 42, 52]:
    for _ in range(40):
        ph = rng.uniform(0, 2 * np.pi)
        cols.append(np.cos(2 * np.pi * f * np.arange(P) / P + ph))
Wt = np.concatenate([np.array(cols), np.array(cols)], axis=1)
et = freq_energy(Wt, P)
print(f"k90 at random init (seeds 0-4): {ks}  (max possible 56)")
print(f"k90 of a 5-frequency toy weight matrix: {k_frac(et, 0.9)}")

fig, ax = plt.subplots(figsize=(8, 3.2))
f = np.arange(1, 57)
ax.bar(f, np.mean(specs, 0), width=0.8, color="#888888", label=f"random init, k90 = {int(np.median(ks))}")
ax.bar(f, et / et.sum(), width=0.8, color=TRAIN_C, label=f"5-frequency toy, k90 = {k_frac(et, 0.9)}")
ax.set_xlabel("frequency f (folded with 113 − f)"); ax.set_ylabel("share of first-layer energy")
ax.set_title("k90 endpoints: dense random init vs. a sparse Fourier solution", pad=28)
ax.legend(frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "init_spectrum.png"), dpi=200); plt.close(fig)
print("figures written to", OUT)
