"""Do equal k90 counts mean the same frequencies? StableMax lambda=0 vs lambda=2, seeds 0-4.

  python scripts/freq_overlap.py [--scratch DIR]  -> prints a summary, writes figures/freq_overlap.csv

For each seed, first-layer energy e_f (f = 1..56) after projecting out the run's own initialization, for
  A  lambda=0 at 80k              (runs/stablemax_wd0_seed{s}/checkpoints/epoch_080000.pt)
  M  lambda=2 at the H1b matched epoch (figures/h1_stats.csv, lam2_match_epoch). No checkpoint is saved there, so
     it is regenerated with train.py into --scratch (training is deterministic; checked bit-exact against the
     saved epoch-400 checkpoint of seed 0)
  B  lambda=2 at 80k              (runs/stablemax_wd2_seed{s}/checkpoints/epoch_080000.pt)
Comparisons: (a) A vs M same seed, (b) A vs B same seed, (c) B seed s vs B seed s' (s != s', all 10 pairs) as a
between-seed baseline. For each: Jaccard overlap of the top-10 frequency sets, Jaccard of the two runs' own k90
sets, and cosine similarity of the energy vectors.
"""
import argparse
import glob
import itertools
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from grok.metrics import freq_energy, k_frac, project_out  # noqa: E402

SEEDS = range(5)
K = 10
KEY = "layers.0.weight"  # first-layer weight of grok.model.MLP, shape (200, 226)


def load_W1(path):
    return torch.load(path, map_location="cpu")[KEY]


def energy(ckpt, init):
    return freq_energy(project_out(load_W1(ckpt), load_W1(init)))


def top(e, k):
    return set((np.argsort(e)[::-1][:k] + 1).tolist())


def jac(a, b):
    return len(a & b) / len(a | b)


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def compare(kind, s, s2, ea, eb):
    return dict(comparison=kind, seed_a=s, seed_b=s2,
                k90_a=k_frac(ea), k90_b=k_frac(eb),
                jaccard_top10=jac(top(ea, K), top(eb, K)),
                jaccard_k90=jac(top(ea, k_frac(ea)), top(eb, k_frac(eb))),
                cosine=cos(ea, eb),
                top10_a=" ".join(map(str, sorted(top(ea, K)))), top10_b=" ".join(map(str, sorted(top(eb, K)))))


def matched_ckpt(s, epoch, scratch):
    path = os.path.join(scratch, f"stablemax_wd2_seed{s}", "checkpoints", f"epoch_{epoch:06d}.pt")
    if not os.path.exists(path):
        subprocess.run([sys.executable, os.path.join(ROOT, "train.py"), "--loss", "stablemax", "--wd", "2",
                        "--seed", str(s), "--epochs", str(epoch), "--out", scratch,
                        "--log-every", "1000000", "--ckpt-every", "1000000"], check=True, cwd=ROOT)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.path.join(ROOT, "runs_overlap"))
    a = ap.parse_args()
    h1 = pd.read_csv(os.path.join(ROOT, "figures", "h1_stats.csv")).set_index("seed")
    run = lambda arm, s, ep: os.path.join(ROOT, "runs", f"stablemax_{arm}_seed{s}", "checkpoints", f"epoch_{ep:06d}.pt")

    A, M, B, rows = {}, {}, {}, []
    for s in SEEDS:
        A[s] = energy(run("wd0", s, 80000), run("wd0", s, 0))
        B[s] = energy(run("wd2", s, 80000), run("wd2", s, 0))
        ep = int(h1.loc[s, "lam2_match_epoch"])
        M[s] = energy(matched_ckpt(s, ep, a.scratch), run("wd2", s, 0))
        assert k_frac(M[s]) == h1.loc[s, "k90_lam2_match"], (s, k_frac(M[s]))  # same network as H1b
        rows.append(compare("a_lam0_80k_vs_lam2_matched", s, s, A[s], M[s]))
        rows.append(compare("b_lam0_80k_vs_lam2_80k", s, s, A[s], B[s]))
    for s, s2 in itertools.combinations(SEEDS, 2):
        rows.append(compare("c_lam2_80k_between_seeds", s, s2, B[s], B[s2]))
    for s, s2 in itertools.combinations(SEEDS, 2):
        rows.append(compare("d_lam0_80k_between_seeds", s, s2, A[s], A[s2]))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "figures", "freq_overlap.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.drop(columns=["top10_a", "top10_b"]).round(3).to_string(index=False))
    print()
    print(df.groupby("comparison")[["jaccard_top10", "jaccard_k90", "cosine"]].agg(["mean", "min", "max"]).round(3).to_string())
    # chance level for two random 10-of-56 sets: E|A&B| = 100/56
    print(f"\nchance Jaccard for random top-{K} sets of 56: ~{(K*K/56)/(2*K-K*K/56):.3f}")


if __name__ == "__main__":
    main()
