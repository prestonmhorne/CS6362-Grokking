"""Weight decay switched on after grokking (midway plan, item 1).

  python scripts/switch_analysis.py   -> figures/switch.csv, figures/switch_overlap.csv, figures/switch.png

Runs (from train.py --init-from, 5k epochs, fresh Adam moments) in runs_switch/:
  switch_wd2_seed{s}     lambda=2 from the grokked lambda=0 checkpoint (seed 1 at its first >=99% epoch, 71,400;
                         seed 3 at 73,200)
  switch_wd0_seed{s}     lambda=0 from the same checkpoint (control for "too little time")
  switch80k_wd{2,0}_seed{s}  the same for seeds 0, 2, 4, which never grok at lambda=0, from their 80k checkpoint
  shrink_wd0_seed{s}     shrink-only control, seeds 1 and 3: every layer of the grokked checkpoint scaled by one factor
                         to total norm 200 (where the lambda=2 runs end), then lambda=0. Shrinking undoes logit
                         saturation without weight decay. shrink40k_wd0_seed{s}: the same for 40k epochs, if present
For each network: test accuracy, k90 (init projected out), k_func. Top-10 frequency overlap (Jaccard) of the
switched network with (i) its starting checkpoint and (ii) lambda=2 trained from scratch to 80k, same seed.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from grok.data import all_pairs, one_hot_inputs, make_split, P  # noqa: E402
from grok.metrics import freq_energy, k_frac, k_func, project_out  # noqa: E402
from grok.model import MLP  # noqa: E402

torch.set_default_dtype(torch.float64)
START = {1: 71400, 3: 73200, 0: 80000, 2: 80000, 4: 80000}
SW = {1: "switch", 3: "switch", 0: "switch80k", 2: "switch80k", 4: "switch80k"}
STEPS = 5000
K = 10
pairs, labels = all_pairs(P)
X, Y = one_hot_inputs(pairs, P), torch.from_numpy(labels)


def ck(run, ep, base="runs"):
    return os.path.join(ROOT, base, run, "checkpoints", f"epoch_{ep:06d}.pt")


def describe(path, W0, seed):
    sd = torch.load(path)
    m = MLP()
    m.load_state_dict(sd)
    d = make_split(P, 0.4, seed)
    with torch.no_grad():
        test = (m(d["x_test"]).argmax(1) == d["y_test"]).double().mean().item()
    e = freq_energy(project_out(sd["layers.0.weight"], W0))
    kf, _ = k_func(m, X, Y, P, W0)
    return dict(test_acc=test, k90=k_frac(e, 0.9), k_func=kf), e


def top(e, k=K):
    return set((np.argsort(e)[::-1][:k] + 1).tolist())


def jac(a, b):
    return len(a & b) / len(a | b)


def main():
    rows, ov = [], []
    for s, t0 in START.items():
        W0 = torch.load(ck(f"stablemax_wd0_seed{s}", 0))["layers.0.weight"]
        nets = {
            "start (lambda=0)": ck(f"stablemax_wd0_seed{s}", t0),
            "switch lambda=2, +5k": ck(f"{SW[s]}_wd2_seed{s}", t0 + STEPS, "runs_switch"),
            "control lambda=0, +5k": ck(f"{SW[s]}_wd0_seed{s}", t0 + STEPS, "runs_switch"),
            "lambda=2 from scratch, 80k": ck(f"stablemax_wd2_seed{s}", 80000),
        }
        for name, n in (("shrink-only lambda=0, +5k", 5000), ("shrink-only lambda=0, +40k", 40000)):
            path = ck(f"shrink{'' if n == 5000 else '40k'}_wd0_seed{s}", t0 + n, "runs_switch")
            if os.path.exists(path):
                nets[name] = path
        E = {}
        for name, path in nets.items():
            r, E[name] = describe(path, W0, s)
            rows.append(dict(seed=s, network=name, epoch=int(os.path.basename(path)[6:12])) | r)
            print(rows[-1], flush=True)
        sw = E["switch lambda=2, +5k"]
        for other in ("start (lambda=0)", "lambda=2 from scratch, 80k", "control lambda=0, +5k"):
            ov.append(dict(seed=s, a="switch lambda=2, +5k", b=other, jaccard_top10=jac(top(sw), top(E[other])),
                           shared_top10=len(top(sw) & top(E[other]))))
        ov.append(dict(seed=s, a="start (lambda=0)", b="lambda=2 from scratch, 80k",
                       jaccard_top10=jac(top(E["start (lambda=0)"]), top(E["lambda=2 from scratch, 80k"])),
                       shared_top10=len(top(E["start (lambda=0)"]) & top(E["lambda=2 from scratch, 80k"]))))
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "figures", "switch.csv"), index=False)
    o = pd.DataFrame(ov)
    o.to_csv(os.path.join(ROOT, "figures", "switch_overlap.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(o.to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    lab = set()
    for s, t0 in START.items():
        for run, c, name in ((f"{SW[s]}_wd2_seed{s}", "#c0392b", "λ=2 switched on"),
                             (f"{SW[s]}_wd0_seed{s}", "#2c6fbb", "λ=0 continued"),
                             (f"shrink_wd0_seed{s}", "0.45", "weights shrunk, λ=0")):
            f = os.path.join(ROOT, "runs_switch", run, "metrics.csv")
            if not os.path.exists(f):
                continue
            df = pd.read_csv(f)
            ls = "-" if t0 < 80000 else ":"
            kw = dict(c=c, ls=ls, lw=1.2, label=name if name not in lab else None)
            lab.add(name)
            ax[0].plot(df.epoch - t0, df.k90, **kw)
            ax[1].plot(df.epoch - t0, 100 * df.test_acc, c=c, ls=ls, lw=1.2)
    ref = [pd.read_csv(os.path.join(ROOT, "runs", f"stablemax_wd2_seed{s}", "metrics.csv")).k90.iloc[-1] for s in START]
    ax[0].axhspan(min(ref), max(ref), color="#c0392b", alpha=0.08, lw=0)
    ax[0].text(STEPS, min(ref) - 0.5, "λ=2 from scratch, 80k (range over seeds)", ha="right", va="top", fontsize=8, c="0.4")
    ax[0].set(xlabel="epochs after the switch", ylabel="k90 (lower = sparser)", ylim=(8, 45),
              title="solid: grokked start (seeds 1, 3); dotted: 80k start (seeds 0, 2, 4)")
    ax[0].title.set_fontsize(9)
    ax[1].set(xlabel="epochs after the switch", ylabel="test accuracy (%)", ylim=(75, 100.5))
    ax[0].legend(fontsize=8, frameon=False, loc="center right", bbox_to_anchor=(1, 0.35))
    k40 = {}
    for s in (1, 3):
        f = os.path.join(ROOT, "runs_switch", f"shrink40k_wd0_seed{s}", "metrics.csv")
        if os.path.exists(f):
            k40[s] = int(pd.read_csv(f).k90.iloc[-1])
    if k40:  # the 40k continuation is off this axis; without it the gray lines suggest shrinking barely prunes
        ax[0].text(STEPS, 27.8, "weights shrunk, λ=0, after 40k: k90 " + " / ".join(f"{v} (seed {s})" for s, v in k40.items()),
                   ha="right", va="top", fontsize=7.5, c="0.35")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "switch.png"), dpi=200)
    fig.savefig(os.path.join(ROOT, "figures", "switch.pdf"))


if __name__ == "__main__":
    main()
