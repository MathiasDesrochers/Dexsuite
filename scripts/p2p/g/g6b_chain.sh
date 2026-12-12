#!/bin/bash
# Lane G, step 7, second arm (G6b, lane G's call on the sheet): G6's arm plus robot.hand_drive=explicit (the hand's drive
# without Genesis' kv x dt inertia term, P2P code review section 3), run on math-desktop's 3080 Ti after G6, and only if G6
# didn't take off (decision 21's order: if the hulls make Genesis lift, they are the answer and this arm is skipped).
# Take-off = G6's lift bonus reached 50 per episode (50-epoch running mean, past 20 M env-steps), as G5 and G6 count it.
#   bash scripts/p2p/g/g6b_chain.sh      (run a copy; it waits for G6_CHAIN_DONE)
# Log ~/p2p-leap/logs/lane-g/g6b_chain.log, G6B_CHAIN_DONE at its end (also when skipped). Same budget, guard and sigma watch.
. ~/p2p-leap/env.sh
cd ~/p2p-leap/wt/p2p/genesis-diag || exit 1
L=$P2P/logs/lane-g; R=$P2P/runs/lane-g; mkdir -p $L
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 $P2P_DEXSUITE/bin/python"
log() { echo "[g6b] $(date '+%m-%d %H:%M:%S') $*" >> $L/g6b_chain.log; }
N=1536; BLOCK=256; MB=24576; EPOCHS=24415; HOURS=20; dir=$R/g6b_hulls_explicit
log "chain start, commit $(git rev-parse --short HEAD): waiting for G6_CHAIN_DONE"
until grep -q G6_CHAIN_DONE $L/g6_chain.log 2>/dev/null; do sleep 60; done
took=$($PY - "$R/g6_hulls" <<'PYEOF' 2>/dev/null
import glob, os, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
fs = sorted(glob.glob(os.path.join(sys.argv[1], "**", "events.out.tfevents.*"), recursive=True))
ea = EventAccumulator(fs[-1], size_guidance={"scalars": 0}); ea.Reload()
xs = sorted((e.step, e.value) for e in ea.Scalars("episode_cumulative/lift_bonus_rew"))
w, acc, hit, best = 50, 0.0, None, 0.0
for i, (s, v) in enumerate(xs):
    acc += v
    if i >= w:
        acc -= xs[i - w][1]
    m = acc / min(i + 1, w)
    if i >= w and s >= 2e7:
        best = max(best, m)
        if hit is None and m >= 50:
            hit = s
print(f"{hit if hit is not None else 'none'} {best:.1f}")
PYEOF
)
log "G6 read: lift bonus >= 50 first at ${took% *} env-steps (best 50-epoch mean ${took#* })"
if [ -z "$took" ]; then log "could not read G6's tensorboard: arm 2 not started"; log G6B_CHAIN_DONE; exit 0; fi
if [ "${took% *}" != none ]; then log "G6 took off: the hulls are the answer, arm 2 skipped"; log G6B_CHAIN_DONE; exit 0; fi

( while sleep 10; do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    d=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)
    if [ "$f" -lt 1024 ] || [ "$a" -lt 4 ] || [ "$d" -lt 3 ]; then
      log "GUARD: card free $f MiB, RAM avail $a GB, disk free $d GB: stopping G's run"
      pkill -INT -f "train_sapg.*--run-dir $dir"; sleep 60; pkill -KILL -f "train_sapg.*--run-dir $dir"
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
    log "hulls+explicit try $try start (gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), who: $(who | awk '{print $1}' | sort -u | tr '\n' ' '))"
    nice -n 5 $PY -m scripts.p2p.train_sapg --task p2p_play --num-envs $N --max-epochs $EPOCHS --max-hours $HOURS \
      --started-at $t0 --minibatch-size $MB --run-dir $dir --name 0_g6b --seed 42 --play2perfect $P2P/play2perfect \
      --save-frequency 300 --agent-set params.config.expl_coef_block_size=$BLOCK $ck \
      --set sim.substeps=1 reward.fingertip_distance_from_pad=true robot.hand_collision=hulls robot.hand_drive=explicit \
      --out $dir/train_try$try.json > $dir/train_try$try.log 2>&1
    rc=$?
    ep=$(python3 -c "import json;d=json.load(open('$dir/train_try$try.json'));print(d.get('epochs_done'))" 2>/dev/null)
    log "hulls+explicit try $try exit $rc, epochs $ep, $(python3 -c "print(round(($(date +%s)-$t0)/3600,2))") h"
    if [ $rc = 0 ] && [ -n "$ep" ] && [ "$ep" != None ]; then touch $dir/DONE; log "hulls+explicit DONE"; break; fi
    last=$(find $dir -name 'last_*_ep_*.pth' | awk -F'_ep_' '{split($2,a,"_"); print a[1], $0}' | sort -n | tail -1 | cut -d' ' -f2)
    [ -n "$last" ] && ck="--checkpoint $last" || ck=""
    try=$((try + 1))
  done
  [ -f $dir/DONE ] || log "hulls+explicit FAILED"
fi
kill $GUARD $WATCH 2>/dev/null
log G6B_CHAIN_DONE
