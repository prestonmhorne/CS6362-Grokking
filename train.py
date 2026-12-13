"""Train one arm / seed of the grokking experiment, full batch, float64 on CPU.

Examples
  python train.py --loss stablemax --wd 0   --seed 0          # StableMax, no weight decay
  python train.py --loss stablemax --wd 2   --seed 0          # StableMax + WD (the one-knob pair)
  python train.py --loss softmax   --wd 2   --seed 0          # baseline: Softmax + WD
  python train.py --loss softmax   --wd 0   --seed 0          # control (expected to hit Softmax Collapse)
  python train.py --loss softmax   --wd 0   --ortho --seed 0  # ⊥AdamW (H3)
  python train.py --loss stablemax --wd 2 --seed 1 --epochs 5000 \
      --init-from runs/stablemax_wd0_seed1/checkpoints/epoch_071400.pt --name switch_wd2_seed1
      # continue a checkpoint (fresh Adam moments); k90 still projects out the run's epoch-0 weights

Writes runs/<name>/metrics.csv, config.json, and checkpoints/epoch_XXXXXX.pt (full state_dict).
"""
import argparse
import csv
import json
import os
import time

import torch

from grok.data import make_split, P
from grok.metrics import k90, freq_energy, k_frac, project_out
from grok.model import MLP, LOSSES, make_optimizer


def arm_name(a):
    if a.ortho:
        base = f"ortho_{a.loss}"
    else:
        base = f"{a.loss}_wd{a.wd:g}"
    if a.p != P:
        base = f"p{a.p}_{base}"
    return f"{base}_seed{a.seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=list(LOSSES), default="stablemax")
    ap.add_argument("--wd", type=float, default=0.0, help="AdamW decoupled weight decay lambda")
    ap.add_argument("--ortho", action="store_true", help="use ⊥AdamW")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=80_000)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--eps", type=float, default=1e-25)
    ap.add_argument("--p", type=int, default=P, help="modulus (default 113); also the input/output size")
    ap.add_argument("--train-frac", type=float, default=0.4)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--name", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--init-from", default=None,
                    help="start from this checkpoint (state_dict); Adam moments start at zero")
    ap.add_argument("--init-ref", default=None,
                    help="epoch-0 checkpoint whose W1 is projected out for k90 "
                         "(default: epoch_000000.pt beside --init-from)")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.set_default_dtype(torch.float64)
    name = a.name or arm_name(a)
    out = os.path.join(a.out, name)
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(vars(a) | {"name": name}, f, indent=2)

    d = make_split(a.p, a.train_frac, a.seed)
    torch.manual_seed(a.seed)  # same init for every arm with this seed
    model = MLP(2 * a.p, 200, a.p)
    W1_0 = model.W1.detach().clone()
    offset = 0  # logged epoch = offset + steps taken here
    if a.init_from:
        ref = a.init_ref or os.path.join(os.path.dirname(a.init_from), "epoch_000000.pt")
        ref_sd = torch.load(ref)
        init_sd = torch.load(a.init_from)
        # the seed must reproduce the source run's init up to rounding across machines (the seed-4 main arms
        # and the seed 0-2 lambda sweep were trained elsewhere; their W1 differs from this machine's by ~1e-17,
        # about 1 ulp), and k90 projects out the source run's own epoch-0 W1
        assert torch.allclose(ref_sd["layers.0.weight"], W1_0, rtol=0, atol=1e-12), "--init-ref does not match this seed's init"
        W1_0 = ref_sd["layers.0.weight"].clone()
        model.load_state_dict(init_sd)
        offset = int(os.path.basename(a.init_from).split("_")[1].split(".")[0])
    torch.save(model.state_dict(), os.path.join(out, "checkpoints", f"epoch_{offset:06d}.pt"))
    opt = make_optimizer(model, a.lr, a.wd, a.beta2, a.eps, a.ortho)
    loss_fn = LOSSES[a.loss]

    fields = ["epoch", "train_loss", "train_acc", "test_loss", "test_acc", "weight_norm",
              "logit_max", "zero_loss_frac", "k90", "k80", "k95", "k90_raw", "sec"]
    fcsv = open(os.path.join(out, "metrics.csv"), "w", newline="")
    w = csv.DictWriter(fcsv, fieldnames=fields)
    w.writeheader()
    t0 = time.time()
    t99 = None

    for epoch in range(a.epochs + 1):
        log = epoch % a.log_every == 0 or epoch == a.epochs
        if log:
            with torch.no_grad():
                lt = model(d["x_train"])
                le = model(d["x_test"])
                per = loss_fn(lt, d["y_train"], reduction="none")
                Wp = project_out(model.W1, W1_0) if epoch + offset > 0 else None
                e = freq_energy(Wp, a.p) if Wp is not None else None
                row = dict(
                    epoch=epoch + offset,
                    train_loss=per.mean().item(),
                    train_acc=(lt.argmax(1) == d["y_train"]).double().mean().item(),
                    test_loss=loss_fn(le, d["y_test"]).item(),
                    test_acc=(le.argmax(1) == d["y_test"]).double().mean().item(),
                    weight_norm=torch.sqrt(sum((p ** 2).sum() for p in model.parameters())).item(),
                    logit_max=lt.abs().max().item(),
                    zero_loss_frac=(per == 0).double().mean().item(),  # Softmax only: collapse indicator. For StableMax, log(s)-log(sum s) rounds losses <~2e-15 to 0 (not collapse)
                    k90=k_frac(e, 0.9) if e is not None else "",
                    k80=k_frac(e, 0.8) if e is not None else "",
                    k95=k_frac(e, 0.95) if e is not None else "",
                    k90_raw=k90(model.W1, None, a.p),
                    sec=round(time.time() - t0, 1),
                )
            w.writerow(row)
            fcsv.flush()
            if epoch % (a.log_every * 20) == 0 or epoch == a.epochs:
                print(f"[{name}] ep {epoch + offset:6d}  train {row['train_acc']:.3f}  test {row['test_acc']:.3f}  "
                      f"loss {row['train_loss']:.2e}  |W| {row['weight_norm']:.1f}  k90 {row['k90']}  "
                      f"{row['sec']:.0f}s", flush=True)
            if t99 is None and not a.init_from and row["test_acc"] >= 0.99:
                t99 = epoch  # first logged epoch with >= 99% test acc: checkpoint here and at 2x
                print(f"[{name}] t99 = {t99}", flush=True)
        at_readout = t99 is not None and epoch in (t99, 2 * t99)
        early = epoch <= 5000 and epoch % 500 == 0
        if epoch > 0 and (epoch % a.ckpt_every == 0 or epoch == a.epochs or at_readout or early):
            torch.save(model.state_dict(), os.path.join(out, "checkpoints", f"epoch_{epoch + offset:06d}.pt"))
        if epoch == a.epochs:
            break
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(d["x_train"]), d["y_train"])
        loss.backward()
        opt.step()

    fcsv.close()
    print(f"[{name}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
