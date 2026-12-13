#!/usr/bin/env bash
# Experiment D: short runs logged every epoch, to pin down t99 and k90 exactly (the 100-epoch grid of the
# main runs only brackets them). Arms that grok early: Softmax+WD, StableMax+WD, ⊥AdamW.
# Writes to runs_perepoch/ so the 80k runs in runs/ are untouched.
# Usage: scripts/run_perepoch.sh 0 1 2 3 4   (from the repo root)
#        MAXJOBS=5 EPOCHS=1000 scripts/run_perepoch.sh 0 1 2 3 4
set -u
PY=.venv/bin/python
EPOCHS=${EPOCHS:-1000}
MAXJOBS=${MAXJOBS:-5}
OUT=runs_perepoch
mkdir -p "$OUT/logs"
launch() {  # launch <logname> <train.py args...>
  local log=$1; shift
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 5; done
  $PY train.py "$@" --epochs "$EPOCHS" --log-every 1 --out "$OUT" > "$OUT/logs/$log.log" 2>&1 &
}
for S in "$@"; do
  launch "stablemax_wd2_seed$S" --loss stablemax --wd 2 --seed "$S"
  launch "softmax_wd2_seed$S"   --loss softmax   --wd 2 --seed "$S"
  launch "ortho_softmax_seed$S" --loss softmax   --wd 0 --ortho --seed "$S"
done
wait
echo "ALL DONE: per-epoch seeds $*"
