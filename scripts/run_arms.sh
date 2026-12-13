#!/usr/bin/env bash
# Run all five arms for the given seeds (2 threads per process).
# MAXJOBS caps how many runs go at once (default 5 = one seed's arms in parallel; MAXJOBS=1 = one at a time,
# e.g. to keep a laptop cool).
# Usage: scripts/run_arms.sh 0 [1 2 ...]   (from the repo root)
#        MAXJOBS=1 scripts/run_arms.sh 4
set -u
PY=.venv/bin/python
EPOCHS=${EPOCHS:-80000}
MAXJOBS=${MAXJOBS:-5}
mkdir -p runs/logs
launch() {  # launch <logname> <train.py args...>
  local log=$1; shift
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 5; done
  $PY train.py "$@" --epochs "$EPOCHS" > "runs/logs/$log.log" 2>&1 &
}
for S in "$@"; do
  launch "stablemax_wd2_seed$S" --loss stablemax --wd 2 --seed "$S"
  launch "stablemax_wd0_seed$S" --loss stablemax --wd 0 --seed "$S"
  launch "softmax_wd2_seed$S"   --loss softmax   --wd 2 --seed "$S"
  launch "softmax_wd0_seed$S"   --loss softmax   --wd 0 --seed "$S"
  launch "ortho_softmax_seed$S" --loss softmax   --wd 0 --ortho --seed "$S"
done
wait
echo "ALL DONE: seeds $*"
