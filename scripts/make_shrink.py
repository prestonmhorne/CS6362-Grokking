"""Starting checkpoints for the shrink-only control (seeds 1 and 3).

  python scripts/make_shrink.py           -> runs_switch/src_scaled_seed{1,3}/checkpoints/
  python scripts/make_shrink.py --check   compare against the existing files, write nothing

Takes the grokked lambda=0 checkpoint (seed 1 at epoch 71,400, seed 3 at 73,200, the first epoch with >=99% test
accuracy) and multiplies every layer by one common factor so the total weight norm is 200, about where the lambda=2
switched runs end. One factor for all layers keeps the network's predictions (argmax) unchanged, because the
bias-free 3-layer ReLU MLP is homogeneous: f(c*theta) = c^3 f(theta). The run's epoch-0 checkpoint is copied
beside it so train.py --init-from projects out the right initialization for k90. Then:

  python train.py --loss stablemax --wd 0 --seed 1 --epochs 5000 --out runs_switch --name shrink_wd0_seed1 \
      --init-from runs_switch/src_scaled_seed1/checkpoints/epoch_071400.pt
"""
import argparse
import os
import shutil

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_NORM = 200.0
STARTS = {1: 71400, 3: 73200}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for s, ep in STARTS.items():
        src = os.path.join(ROOT, "runs", f"stablemax_wd0_seed{s}", "checkpoints")
        dst = os.path.join(ROOT, "runs_switch", f"src_scaled_seed{s}", "checkpoints")
        sd = torch.load(os.path.join(src, f"epoch_{ep:06d}.pt"))
        norm = torch.sqrt(sum((v ** 2).sum() for v in sd.values())).item()
        c = TARGET_NORM / norm
        scaled = {k: v * c for k, v in sd.items()}
        print(f"seed {s}: norm {norm:,.1f} -> {TARGET_NORM:.0f} (factor {c:.6f})")
        name = f"epoch_{ep:06d}.pt"
        if a.check:
            old = torch.load(os.path.join(dst, name))
            diff = max((old[k] - scaled[k]).abs().max().item() for k in scaled)
            init_same = all(torch.equal(torch.load(os.path.join(dst, "epoch_000000.pt"))[k], v)
                            for k, v in torch.load(os.path.join(src, "epoch_000000.pt")).items())
            print(f"  max abs difference from existing file: {diff:.2e}; epoch-0 copy identical: {init_same}")
            continue
        os.makedirs(dst, exist_ok=True)
        torch.save(scaled, os.path.join(dst, name))
        shutil.copy(os.path.join(src, "epoch_000000.pt"), os.path.join(dst, "epoch_000000.pt"))


if __name__ == "__main__":
    main()
