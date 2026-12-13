"""k_func for every run at its readout epochs, from saved checkpoints (nearest checkpoint at or after
each readout). Usage: python scripts/kfunc.py  -> figures/kfunc.csv"""
import glob, json, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grok.data import all_pairs, one_hot_inputs, P
from grok.metrics import k_func
from grok.model import MLP

torch.set_default_dtype(torch.float64)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pairs, labels = all_pairs(P)
X, Y = one_hot_inputs(pairs, P), torch.from_numpy(labels)
rows = []
for run in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "config.json"))):
    d = os.path.dirname(run); cfg = json.load(open(run))
    cks = sorted(glob.glob(os.path.join(d, "checkpoints", "epoch_*.pt")))
    if len(cks) < 2:
        continue
    eps = np.array([int(os.path.basename(c)[6:12]) for c in cks])
    df = pd.read_csv(os.path.join(d, "metrics.csv"))
    hit = df.epoch[df.test_acc >= 0.99]
    targets = {"final": eps[-1]}
    if len(hit):
        t = int(hit.iloc[0]); targets |= {"t99": t, "2t99": 2 * t}
    W0 = torch.load(cks[0])["layers.0.weight"].numpy()
    m = MLP()
    for tag, t in targets.items():
        j = np.searchsorted(eps, t)
        if j >= len(eps):
            continue
        m.load_state_dict(torch.load(cks[j]))
        k, accs = k_func(m, X, Y, P, W0)
        rows.append(dict(run=cfg["name"], readout=tag, ckpt_epoch=int(eps[j]), k_func=k, full_acc=accs[-1]))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(ROOT, "figures", "kfunc.csv"), index=False)
