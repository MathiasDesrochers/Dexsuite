#!/bin/bash
# Lane G, step 7 (G6, decision 21): the hand's collision shapes, a learning pilot on math-desktop's 3080 Ti.
# G5's 1-substep arm exactly (seed 42, variant A, the old base, 1,536 envs / SAPG 256, one minibatch of 24,576, the pad
# reward, no fall penalty), with only the shapes changed: robot.hand_collision=hulls (the URDF's convex hulls, Isaac's).
# Budget: 0.6 B env-steps (24,415 epochs of 24,576) or 20 h, whichever first. Checkpoints at 300 k^2 epochs.
#   bash scripts/p2p/g/g6_chain.sh       (run a copy; don't edit while it runs)
# Log ~/p2p-leap/logs/lane-g/g6_chain.log, G6_CHAIN_DONE at its end. Every 30 min it logs the policy's action noise read
# from tensorboard (losses/entropy and the geometric-mean sigma per action, exp((H - 23 * 1.4189) / 23); 1.0 at the start).
# Guard: stops only G's run when the card has under 1 GiB free, the machine under 4 GB of RAM, or ~ under 3 GB of disk.
. ~/p2p-leap/env.sh
cd ~/p2p-leap/wt/p2p/genesis-diag || exit 1
L=$P2P/logs/lane-g; R=$P2P/runs/lane-g; mkdir -p $L
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 $P2P_DEXSUITE/bin/python"
log() { echo "[g6] $(date '+%m-%d %H:%M:%S') $*" >> $L/g6_chain.log; }
N=1536; BLOCK=256; MB=24576; EPOCHS=24415; HOURS=20; dir=$R/g6_hulls
log "chain start, commit $(git rev-parse --short HEAD), envs $N blocks $BLOCK minibatch $MB, budget $EPOCHS epochs or $HOURS h, hand_collision=hulls"

( while sleep 10; do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    d=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)
    if [ "$f" -lt 1024 ] || [ "$a" -lt 4 ] || [ "$d" -lt 3 ]; then
      log "GUARD: card free $f MiB, RAM avail $a GB, disk free $d GB: stopping G's run"
      pkill -INT -f "train_sapg.*--run-dir $R/g6_hulls"; sleep 60; pkill -KILL -f "train_sapg.*--run-dir $R/g6_hulls"
    fi
  done ) &
GUARD=$!
( while sleep 1800; do
    line=$($PY - "$dir" <<'PYEOF' 2>/dev/null
import glob, math, os, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
fs = sorted(glob.glob(os.path.join(sys.argv[1], "**", "events.out.tfevents.*"), recursive=True))
ea = EventAccumulator(fs[-1], size_guidance={"scalars": 0}); ea.Reload()
def last(t, k=50):
    xs = [e for e in ea.Scalars(t) if math.isfinite(e.value)][-k:]
    return (xs[-1].step, sum(e.value for e in xs) / len(xs)) if xs else (0, float("nan"))
s, h = last("losses/entropy")
_, lb = last("episode_cumulative/lift_bonus_rew")
_, fa = last("episode_final/done_fall")
nan = sum(1 for e in ea.Scalars("losses/entropy") if not math.isfinite(e.value))
print(f"env-steps {s/1e9:.3f} B, entropy {h:.2f} (sigma {math.exp((h - 23 * 1.4189385) / 23):.2f}), lift bonus {lb:.1f}, falls {fa:.2f}, nan losses {nan}")
PYEOF
)
    [ -n "$line" ] && log "watch: $line"
  done ) &
WATCH=$!

if [ ! -f $dir/DONE ]; then
  mkdir -p $dir
  t0=$(date +%s); try=1; ck=""
  while [ $try -le 2 ]; do
    log "hulls try $try start (gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), who: $(who | awk '{print $1}' | sort -u | tr '\n' ' '))"
    nice -n 5 $PY -m scripts.p2p.train_sapg --task p2p_play --num-envs $N --max-epochs $EPOCHS --max-hours $HOURS \
      --started-at $t0 --minibatch-size $MB --run-dir $dir --name 0_g6 --seed 42 --play2perfect $P2P/play2perfect \
      --save-frequency 300 --agent-set params.config.expl_coef_block_size=$BLOCK $ck \
      --set sim.substeps=1 reward.fingertip_distance_from_pad=true robot.hand_collision=hulls --out $dir/train_try$try.json \
      > $dir/train_try$try.log 2>&1
    rc=$?
    ep=$(python3 -c "import json;d=json.load(open('$dir/train_try$try.json'));print(d.get('epochs_done'))" 2>/dev/null)
    log "hulls try $try exit $rc, epochs $ep, $(python3 -c "print(round(($(date +%s)-$t0)/3600,2))") h"
    if [ $rc = 0 ] && [ -n "$ep" ] && [ "$ep" != None ]; then touch $dir/DONE; log "hulls DONE"; break; fi
    last=$(find $dir -name 'last_*_ep_*.pth' | awk -F'_ep_' '{split($2,a,"_"); print a[1], $0}' | sort -n | tail -1 | cut -d' ' -f2)
    [ -n "$last" ] && ck="--checkpoint $last" || ck=""
    try=$((try + 1))
  done
  [ -f $dir/DONE ] || log "hulls FAILED"
fi
kill $GUARD $WATCH 2>/dev/null
log G6_CHAIN_DONE
