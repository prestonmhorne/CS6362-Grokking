#!/usr/bin/env bash
# λ ablation (proposal §3): StableMax at λ ∈ {0.1, 0.5, 1} for the given seeds, in parallel
# (one process per run, 2 threads each). λ=0 and λ=2 come from run_arms.sh.
# Usage: scripts/run_sweep.sh 0 1 2   (from the repo root)
#   LAMBDAS="0.1 0.5 1" EPOCHS=80000 MAXJOBS=6 scripts/run_sweep.sh 0 1 2
set -u
PY=.venv/bin/python
EPOCHS=${EPOCHS:-80000}
LAMBDAS=${LAMBDAS:-"0.1 0.5 1"}
MAXJOBS=${MAXJOBS:-6}
mkdir -p runs/logs
for S in "$@"; do
  for L in $LAMBDAS; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 5; done
    $PY train.py --loss stablemax --wd "$L" --seed "$S" --epochs "$EPOCHS" \
      > "runs/logs/stablemax_wd${L}_seed$S.log" 2>&1 &
  done
done
wait
echo "ALL DONE: lambdas $LAMBDAS, seeds $*"
