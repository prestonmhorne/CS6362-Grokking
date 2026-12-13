"""Do the frequencies shared by paired networks play the same role? (midway feedback)

  python scripts/freq_ablation.py [--scratch DIR] [--draws 200]  -> figures/freq_ablation.csv, figures/freq_single.csv

For each seed, pair X = StableMax lambda=0 at 80k with Y = StableMax lambda=2, read either at the H1b matched-accuracy
epoch ("matched"; regenerated with train.py, as in freq_overlap.py) or at 80k ("80k"). Each network's top-10
frequencies are ranked by first-layer energy after projecting out its initialization. S = frequencies in both top-10
sets (shared), U = frequencies in only this network's top-10 (unique). For each network we remove (zero in the first
layer, grok.metrics.filter_W1; later layers untouched) and record test accuracy:
  shared       S
  unique       U
  rand_top     random subsets of the network's own top-10 with |S| (or |U|) elements: same size, similar energy
  rand_any     random subsets of all 56 frequencies with |S| (or |U|) elements
Single-frequency removal: for every f in S, the test-accuracy drop when only f is removed, in X and in Y. If shared
frequencies do the same job in both networks, these drops should be similar (rank correlation across f).
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from grok.data import make_split  # noqa: E402
from grok.metrics import filter_W1, freq_energy, project_out  # noqa: E402
from grok.model import MLP  # noqa: E402

KEY = "layers.0.weight"
NF = 56


def ckpt(arm, s, ep):
    return os.path.join(ROOT, "runs", f"stablemax_{arm}_seed{s}", "checkpoints", f"epoch_{ep:06d}.pt")


def matched_ckpt(s, epoch, scratch):
    path = os.path.join(scratch, f"stablemax_wd2_seed{s}", "checkpoints", f"epoch_{epoch:06d}.pt")
    if not os.path.exists(path):
        subprocess.run([sys.executable, os.path.join(ROOT, "train.py"), "--loss", "stablemax", "--wd", "2",
                        "--seed", str(s), "--epochs", str(epoch), "--out", scratch,
                        "--log-every", "1000000", "--ckpt-every", "1000000"], check=True, cwd=ROOT,
                       stdout=subprocess.DEVNULL)
    return path


class Net:
    def __init__(self, path, init_path, d):
        self.m = MLP()
        self.m.load_state_dict(torch.load(path))
        self.W = self.m.W1.detach().numpy().copy()
        e = freq_energy(project_out(self.W, torch.load(init_path)[KEY]))
        self.order = list(np.argsort(e)[::-1] + 1)
        self.top10 = set(self.order[:10])
        self.x, self.y = d["x_test"], d["y_test"]
        self.base = self.acc_without([])

    def acc_without(self, remove):
        keep = [f for f in range(1, NF + 1) if f not in set(remove)]
        with torch.no_grad():
            self.m.W1.copy_(torch.from_numpy(filter_W1(self.W, keep)))
            acc = (self.m(self.x).argmax(1) == self.y).double().mean().item()
            self.m.W1.copy_(torch.from_numpy(self.W))
        return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.path.join(ROOT, "runs_overlap"))
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    h1 = pd.read_csv(os.path.join(ROOT, "figures", "h1_stats.csv")).set_index("seed")
    rng = np.random.RandomState(0)
    rows, single = [], []
    for s in range(5):
        d = make_split(113, 0.4, s)
        X = Net(ckpt("wd0", s, 80000), ckpt("wd0", s, 0), d)
        Ys = {"matched": matched_ckpt(s, int(h1.loc[s, "lam2_match_epoch"]), a.scratch), "80k": ckpt("wd2", s, 80000)}
        for pair, ypath in Ys.items():
            Y = Net(ypath, ckpt("wd2", s, 0), d)
            S = sorted(X.top10 & Y.top10)
            for net_name, N in (("lam0_80k", X), (f"lam2_{pair}", Y)):
                U = sorted(N.top10 - set(S))
                row = dict(pair=pair, seed=s, network=net_name, n_shared=len(S), n_unique=len(U), base_acc=N.base,
                           acc_no_shared=N.acc_without(S), acc_no_unique=N.acc_without(U) if U else N.base)
                for tag, size in (("shared", len(S)), ("unique", len(U))):
                    top = sorted(N.top10)
                    rt = [N.acc_without(rng.choice(top, size, replace=False)) for _ in range(a.draws)] if size else [N.base]
                    ra = [N.acc_without(rng.choice(np.arange(1, NF + 1), size, replace=False))
                          for _ in range(a.draws)] if size else [N.base]
                    row[f"acc_rand_top_{tag}_mean"] = float(np.mean(rt))
                    row[f"acc_rand_top_{tag}_p05"] = float(np.percentile(rt, 5))
                    row[f"acc_rand_top_{tag}_p95"] = float(np.percentile(rt, 95))
                    row[f"acc_rand_any_{tag}_mean"] = float(np.mean(ra))
                    row[f"acc_rand_any_{tag}_p05"] = float(np.percentile(ra, 5))
                rows.append(row)
            for f in S:
                single.append(dict(pair=pair, seed=s, freq=int(f),
                                   rank_lam0=X.order.index(f) + 1, rank_lam2=Y.order.index(f) + 1,
                                   drop_lam0=X.base - X.acc_without([f]), drop_lam2=Y.base - Y.acc_without([f])))
            print(f"seed {s} {pair:7s}: shared {S}", flush=True)
    df, sf = pd.DataFrame(rows), pd.DataFrame(single)
    df.to_csv(os.path.join(ROOT, "figures", "freq_ablation.csv"), index=False)
    sf.to_csv(os.path.join(ROOT, "figures", "freq_single.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["pair", "seed", "network", "n_shared", "n_unique", "base_acc", "acc_no_shared", "acc_rand_top_shared_mean",
            "acc_rand_any_shared_mean", "acc_no_unique", "acc_rand_top_unique_mean", "acc_rand_any_unique_mean"]
    print(df[cols].round(3).to_string(index=False))
    rho = lambda u, v: float(np.corrcoef(pd.Series(u).rank(), pd.Series(v).rank())[0, 1])  # Spearman
    for pair, g in sf.groupby("pair"):
        r = rho(g.drop_lam0.values, g.drop_lam2.values)
        # permutation p-value: shuffle the lambda=2 drops within each seed
        null = [rho(g.drop_lam0.values, np.concatenate([rng.permutation(h.drop_lam2.values) for _, h in g.groupby("seed")]))
                for _ in range(2000)]
        p = (1 + sum(n >= r for n in null)) / (1 + len(null))
        per = [rho(h.drop_lam0.values, h.drop_lam2.values) for _, h in g.groupby("seed") if len(h) > 2]
        print(f"{pair}: single-frequency drop, lambda=0 vs lambda=2 over {len(g)} shared frequencies: Spearman "
              f"{r:.2f} (permutation p={p:.3g}); per seed {np.round(per, 2).tolist()}")


if __name__ == "__main__":
    main()
