#!/bin/bash
# Lane G, step 6 (G5): the learning pilot on math-desktop's 3080 Ti. Two Genesis Plays from scratch, one after the other:
# 1 substep, then 2. Same seed (42), hand (variant A), base (the port's old one), count (1,536 envs, SAPG blocks of 256)
# and the long run's learner (one minibatch per epoch = 1,536 x 16 = 24,576; reward.fingertip_distance_from_pad=true).
# Budget per arm: 0.6 B env-steps (24,415 epochs of 24,576) or 20 h, whichever first. Checkpoints at 300 k^2 epochs.
#   bash scripts/p2p/g/g5_chain.sh        (from the genesis-diag worktree, detached; don't edit while it runs)
# Log ~/p2p-leap/logs/lane-g/g5_chain.log, G5_CHAIN_DONE at its end. Guard: stops only G's run when the card has under
# 1 GiB free or the machine under 4 GB of RAM available (and logs once when the card goes under 3 GiB free).
. ~/p2p-leap/env.sh
cd ~/p2p-leap/wt/p2p/genesis-diag || exit 1
L=$P2P/logs/lane-g; R=$P2P/runs/lane-g; mkdir -p $L
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 $P2P_DEXSUITE/bin/python"
log() { echo "[g5] $(date '+%m-%d %H:%M:%S') $*" >> $L/g5_chain.log; }
N=1536; BLOCK=256; MB=24576; EPOCHS=24415; HOURS=20
log "chain start, commit $(git rev-parse --short HEAD), envs $N blocks $BLOCK minibatch $MB, budget $EPOCHS epochs or $HOURS h"

( warned=0
  while sleep 10; do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if [ "$f" -lt 3072 ] && [ $warned = 0 ]; then log "note: card free $f MiB (under 3 GiB); $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"; warned=1; fi
    if [ "$f" -lt 1024 ] || [ "$a" -lt 4 ]; then
      log "GUARD: card free $f MiB, RAM avail $a GB: stopping G's run"
      pkill -INT -f "train_sapg.*--run-dir $R/g5_sub"; sleep 60; pkill -KILL -f "train_sapg.*--run-dir $R/g5_sub"
    fi
  done ) &
GUARD=$!

for k in 1 2; do
  dir=$R/g5_sub$k
  [ -f $dir/DONE ] && { log "sub$k already done, skipped"; continue; }
  mkdir -p $dir
  t0=$(date +%s); try=1; ck=""
  while [ $try -le 2 ]; do
    log "sub$k try $try start (gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), who: $(who | awk '{print $1}' | sort -u | tr '\n' ' '))"
    nice -n 5 $PY -m scripts.p2p.train_sapg --task p2p_play --num-envs $N --max-epochs $EPOCHS --max-hours $HOURS \
      --started-at $t0 --minibatch-size $MB --run-dir $dir --name 0_g5 --seed 42 --play2perfect $P2P/play2perfect \
      --save-frequency 300 --agent-set params.config.expl_coef_block_size=$BLOCK $ck \
      --set sim.substeps=$k reward.fingertip_distance_from_pad=true --out $dir/train_try$try.json > $dir/train_try$try.log 2>&1
    rc=$?
    ep=$(python3 -c "import json;d=json.load(open('$dir/train_try$try.json'));print(d.get('epochs_done'))" 2>/dev/null)
    log "sub$k try $try exit $rc, epochs $ep, $(python3 -c "print(round(($(date +%s)-$t0)/3600,2))") h"
    if [ $rc = 0 ] && [ -n "$ep" ] && [ "$ep" != None ]; then touch $dir/DONE; log "sub$k DONE"; break; fi
    last=$(find $dir -name 'last_*_ep_*.pth' | awk -F'_ep_' '{split($2,a,"_"); print a[1], $0}' | sort -n | tail -1 | cut -d' ' -f2)
    [ -n "$last" ] && ck="--checkpoint $last" || ck=""
    try=$((try + 1))
  done
  [ -f $dir/DONE ] || log "sub$k FAILED"
done
kill $GUARD 2>/dev/null
log G5_CHAIN_DONE
