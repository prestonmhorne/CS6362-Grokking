#!/bin/bash
# Final-report runs (Dec 8). Run from the repository root. 7 jobs at a time, 2 threads each.
#  1. Exact-gradient lambda=0 control: continue the lambda=0 StableMax checkpoints used for the switch experiment
#     (seeds 1, 3 at their first >=99% epoch; 0, 2, 4 at 80k) for 40k epochs with lambda=0 and stablemax_exact,
#     whose loss and gradients stay accurate at the observed logits (scripts/check_exact_loss.py).
#  2. Modulus ablation: p = 114 (composite), StableMax, lambda in {0, 2}, seeds 0-4, 80k epochs.
#  3. Modulus ablation: p = 97 (prime, smaller), same arms.
set -e
start() { case $1 in 1) echo 071400;; 3) echo 073200;; *) echo 080000;; esac; }
{
for s in 1 3 0 2 4; do
  echo "--loss stablemax_exact --wd 0 --seed $s --epochs 40000 --out runs_switch --name exact40k_wd0_seed$s --init-from runs/stablemax_wd0_seed$s/checkpoints/epoch_$(start $s).pt"
done
for p in 114 97; do for wd in 0 2; do for s in 0 1 2 3 4; do
  echo "--p $p --loss stablemax --wd $wd --seed $s --out runs_mod"
done; done; done
} | xargs -P 7 -L 1 sh -c 'mkdir -p runs_logs; .venv/bin/python train.py "$@" > "runs_logs/$(echo "$@" | tr " /" "__" | cut -c1-120).log" 2>&1' _
