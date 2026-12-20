#!/bin/bash
# Lane TD's long chain (P2P TD - DexSuite trainings, "The long run (decision 17)"), one detached session on hormoz:
#   setsid nohup bash $P2P/wt/lane-td-L/scripts/p2p/td/chain_td_long.sh > $P2P/logs/chain_td_long.log 2>&1 < /dev/null &
# Settings (decision 17): hand B, the table-mounted base, sim.substeps=2, one minibatch per epoch (98,304 at 6,144 envs),
# reward.fingertip_distance_from_pad=true; 6,144 envs / SAPG blocks of 1,024, seed 42, everywhere.
# Start gate: the pilot chain (chain_td.sh in wt/p2p/train-dexsuite) logs TD3's checkpoint evals done (or is gone); then
# this chain stops that chain's session (only it: its fine-tunes and scratch rerun are dropped) and goes.
# Decision 18 (12-07): after stopping the pilot it waits for the overview's settings file $RD/GO.env (bash, four values:
# HAND_CAP, FALL_PENALTY, SUBSTEPS, ARM_NOISE_SCALES: the test round's pick), then goes on with them.
# Decision 22 (12-17): two optional keys, HAND_COLLISION (boxes | hulls) and HAND_DRIVE (implicit | explicit), default the
# port's; the new run (runs/lane-td-L2) sets hulls and explicit. Its guard (run_guard.py) runs beside it.
# Then: probes (20 epochs each: Play and task 1 at 10 mm, alone of ours, to measure the card and RAM at these settings),
# play 120 h -> ft10 6 h -> ft4 6 h (from ft10) -> ft2 6 h (from ft4) -> flip 6 h (from play) -> scratch10 6 h, each
# followed by its checkpoint evals (PA: every checkpoint, 640 envs, seed 0; Play: checkpoints >= 4 h apart plus the last,
# seed 42), the last one recorded. Fine-tunes and scratch also save a checkpoint every 30 min of wall clock.
# Every GPU job waits for decision 7's room (card free >= its peak + 8 GiB, MemAvailable >= its RAM + 12 GB, lanes CE's and
# TO's Isaac arms and anas counted; never stops them) and runs under a guard that kills only our job if MemAvailable < 6 GB
# or the card has < 2 GiB free. A training that dies before its budget resumes from its newest checkpoint (3 tries).
# A file $RD/STOP stops the chain before its next stage (the overview's, e.g. a relaunch at 1 substep).
# Decision 19 (12-07 16:45): the long run moves to math-desktop's 3080 Ti (MACHINE=md: 1,536 envs / SAPG 256, one
# minibatch of 24,576; no pilot gate; it waits for lane G's G5_CHAIN_DONE, then GO.env in md:~/p2p-leap/runs/lane-td-L).
# On hormoz it only stops the pilot after TD3's evals (ONLY_STOP_PILOT=1). A relaunch resumes: a stage with DONE is
# skipped, a stage begun resumes from its newest checkpoint (or rl_games' rolling last/model.pth, every 200 epochs) with
# the time it already trained counted against its budget; evals with EVALS_DONE are skipped.
#   md: MACHINE=md setsid nohup bash ~/p2p-leap/wt/lane-td-L/scripts/p2p/td/chain_td_long.sh >> ~/p2p-leap/logs/td/chain_td_long.log 2>&1 < /dev/null &
# Toy test (md, CPU): every capitalised setting below can be set from the environment.
set -u
MACHINE=${MACHINE:-hormoz}
if [ "$MACHINE" = md ]; then
  ENV_SH=${ENV_SH:-$HOME/p2p-leap/env.sh}; PILOT_LOG=${PILOT_LOG-}
  N=${N:-1536}; B=${B:-256}; MB=${MB:-24576}
  CARD_MARGIN_MIB=${CARD_MARGIN_MIB:-3072}; RAM_MARGIN_GB=${RAM_MARGIN_GB:-8}; PROBE_NEED_MIB=${PROBE_NEED_MIB:-9000}; EVAL_NEED_MIB=${EVAL_NEED_MIB:-4000}
  WAIT_LOG=${WAIT_LOG-$HOME/p2p-leap/logs/lane-g/g5_chain.log}; WAIT_MARK=${WAIT_MARK:-G5_CHAIN_DONE}; WAIT_PROC=${WAIT_PROC-$HOME/p2p-leap/runs/lane-g/g5_chain_run.sh}
fi
ENV_SH=${ENV_SH:-/usr/local/data/mdesro4/p2p-leap/env.sh}
. $ENV_SH >/dev/null 2>&1
WT=${WT:-$P2P/wt/lane-td-L}
RD=${RD:-$P2P/runs/lane-td-L}
PILOT_LOG=${PILOT_LOG-$P2P/logs/chain_td.log}  # empty: no pilot gate
ONLY_STOP_PILOT=${ONLY_STOP_PILOT:-0}
WAIT_LOG=${WAIT_LOG-}; WAIT_MARK=${WAIT_MARK:-}; WAIT_PROC=${WAIT_PROC-}  # another lane's run to wait for (md: lane G's G5)
PLAY_SAVE_EVERY_H=${PLAY_SAVE_EVERY_H:-2}
PILOT_PAT=${PILOT_PAT:-$P2P/wt/p2p/train-dexsuite/scripts/p2p/td/chain_td.sh}
N=${N:-6144}; B=${B:-1024}; MB=${MB:-98304}; SEED=${SEED:-42}
H_PLAY=${H_PLAY:-120}; H_FT=${H_FT:-6}; H_SCRATCH=${H_SCRATCH:-6}
# Env-step budgets (decision 22, 12-20: L3 on hormoz): Play to PLAY_FRAMES env-steps in all, each PA stage FT_FRAMES from
# its start checkpoint (0: off, the wall-clock hours above rule). With them on, the hours are only a backstop.
PLAY_FRAMES=${PLAY_FRAMES:-0}; FT_FRAMES=${FT_FRAMES:-0}
PROBE_EPOCHS=${PROBE_EPOCHS:-20}
EVAL_N=${EVAL_N:-640}; EVAL_STEPS=${EVAL_STEPS:-2500}; PLAY_EVAL_GAP_H=${PLAY_EVAL_GAP_H:-4}; SAVE_EVERY_H=${SAVE_EVERY_H:-0.5}
CARD_MARGIN_MIB=${CARD_MARGIN_MIB:-8192}; RAM_MARGIN_GB=${RAM_MARGIN_GB:-12}; GATE_SLEEP=${GATE_SLEEP:-60}
RL_DEVICE=${RL_DEVICE:-cuda:0}
PROBE_NEED_MIB=${PROBE_NEED_MIB:-24000}; EVAL_NEED_MIB=${EVAL_NEED_MIB:-6144}; GPU_NEED_OVERRIDE=${GPU_NEED_OVERRIDE:-}
GO=${GO:-}
# The settings before GO.env (logged only); set from GO.env below, before any GPU job
L="robot.base=table robot.hand_ranges=B sim.substeps=? reward.fingertip_distance_from_pad=true robot.hand_effort_limit=? reward.fall_penalty=? reset.reset_dof_pos_arm_scales=? sim.collision_broad_phase_multiplier=16 sim.gpu_split_narrowphase=false"
mkdir -p $RD
GO=${GO:-$RD/GO.env}
cd $WT || exit 1
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 ${PY_PREFIX:-} $P2P_DEXSUITE/bin/python"
TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
log() { echo "[tdL] $(date '+%m-%d %T') $*"; }
card_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
ram_avail_gb() { awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo; }
others() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' '{printf "%s:%s ", $1, $2}'; }
stop_requested() { [ -e $RD/STOP ] && { log "STOP file found: the chain ends before its next stage"; log "CHAIN_TD_L_STOPPED"; exit 0; }; }
room() {  # room <gpu_peak_MiB> <ram_peak_GB>
  local free=$(( TOTAL_MIB - $(card_used) )); local ram=$(ram_avail_gb)
  [ "$free" -ge $(( $1 + CARD_MARGIN_MIB )) ] && awk -v a=$ram -v b=$2 -v m=$RAM_MARGIN_GB 'BEGIN{exit !(a >= b + m)}'; }
gate() {  # gate <name> <gpu_peak_MiB> <ram_peak_GB>: decision 7's room, others' jobs counted, never stopped
  local n=0
  stop_requested
  until room $2 $3; do
    [ $((n % 30)) -eq 0 ] && log "$1 waits for room: card used $(card_used) of $TOTAL_MIB MiB, RAM avail $(ram_avail_gb) GB; needs $2 MiB + $CARD_MARGIN_MIB and $3 + $RAM_MARGIN_GB GB; on the card: $(others)"
    n=$((n + 1)); sleep $GATE_SLEEP
  done
  log "$1 GO: card used $(card_used) MiB, RAM avail $(ram_avail_gb) GB; on the card: $(others); who: $(who | awk '{print $1}' | sort -u | tr '\n' ' ')"
}
guarded() {  # guarded <name> <cmd...>: our job under decision 7's guard; writes <name>.mon (t card_MiB ram_avail_GB rss_MiB)
  local name=$1; shift
  "$@" > $RD/$name.log 2>&1 &
  local pid=$! peak=0 rammin=999 rssmax=0 lsize=-1 lchange=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    local m=$(card_used) ram=$(ram_avail_gb) rss=$(ps -o rss= -p $pid 2>/dev/null | awk '{print int($1/1024)}')
    local sz=$(stat -c %s $RD/$name.log 2>/dev/null || echo 0)
    if [ "$sz" != "$lsize" ]; then lsize=$sz; lchange=$(date +%s); fi
    if [ $(( $(date +%s) - lchange )) -gt 3600 ]; then
      log "$name KILLED by the hang watchdog: its log unchanged for 60 min (card $m MiB)"
      kill $pid 2>/dev/null; sleep 10; kill -9 $pid 2>/dev/null
    fi
    echo "$(date +%s) $m $ram ${rss:-0}" >> $RD/$name.mon
    [ "$m" -gt "$peak" ] && peak=$m
    [ "${rss:-0}" -gt "$rssmax" ] && rssmax=${rss:-0}
    rammin=$(awk -v a=$ram -v b=$rammin 'BEGIN{print (a<b)?a:b}')
    if awk -v a=$ram 'BEGIN{exit !(a<6)}' || [ $(( TOTAL_MIB - m )) -lt 2048 ]; then
      log "$name KILLED by the guard: card $m MiB, RAM avail $ram GB; on the card: $(others)"
      kill $pid 2>/dev/null; sleep 10; kill -9 $pid 2>/dev/null
    fi
    sleep 5
  done
  wait $pid; local rc=$?
  log "$name end rc=$rc card_peak_MiB=$peak ram_avail_min_GB=$rammin rss_peak_MiB=$rssmax"
  echo "$peak $rammin $rssmax" > $RD/$name.peak
  return $rc
}
jget() { python3 -c "import json,sys; d=json.load(open('$1')); print(d.get('$2'))" 2>/dev/null; }
ckpts_sorted() { find "$1" -name 'last_*_ep_*.pth' 2>/dev/null | awk -F'_ep_' '{split($2,a,"_"); print a[1], $0}' | sort -n | cut -d' ' -f2; }
newest_ckpt() { ckpts_sorted "$1" | tail -1; }
resume_ckpt() {  # the newest by file time of the saved checkpoints and rl_games' rolling last/model.pth
  { ckpts_sorted "$1"; find "$1" -path '*/last/model.pth' 2>/dev/null; } | while read -r f; do [ -s "$f" ] && echo "$(stat -c %Y "$f") $f"; done | sort -n | tail -1 | cut -d' ' -f2; }
used_s() {  # seconds a stage already trained, from its tries' guard logs (one line every 5 s)
  for f in $RD/$1_try*.mon; do [ -s "$f" ] && awk 'NR==1{a=$1}{b=$1}END{print b-a}' "$f"; done | awk '{s+=$1}END{print int(s)}'; }
# train <name> <task> <hours> <from-ckpt|-> <save-every-h> [env overrides...]
train() {
  local name=$1 task=$2 h=$3 from=$4 sev=$5; shift 5
  local dir=$RD/$name fpe=$((N * 16))
  local frames=$FT_FRAMES; [ "$name" = play ] && frames=$PLAY_FRAMES
  local e0=0; [ "$from" != "-" ] && e0=$(basename "$from" | sed -nE 's/.*_ep_([0-9]+)_.*/\1/p'); e0=${e0:-0}
  local target=1000000; [ "$frames" != 0 ] && target=$(( e0 + (frames + fpe - 1) / fpe ))
  if [ -s $dir/DONE ]; then log "$name already done ($(cat $dir/DONE)): skipped"; return 0; fi
  mkdir -p $dir
  local prev=$(ls $RD/${name}_try*.mon 2>/dev/null | wc -l) used=$(used_s $name)
  local t0=$(( $(date +%s) - ${used:-0} )) try=$((prev + 1)) ck=$from
  local last=$((prev + 3))
  if [ $prev -gt 0 ]; then
    ck=$(resume_ckpt $dir); [ -z "$ck" ] && ck=$from
    log "$name RESUMES after a stop: $prev tries before, $(python3 -c "print(round(${used:-0}/3600, 2))") h of $h trained; from $ck; target epoch $target"
  fi
  echo "commit $(git rev-parse --short HEAD) host $(hostname) task $task envs $N block $B minibatch $MB seed $SEED hours $h from $from save_every_h $sev frames $frames target_epoch $target set [$L $*] start $t0 $(date -Is) (try $try, ${used:-0} s already trained)" >> $dir/meta.txt
  while [ $try -le $last ]; do
    local ckarg=""; [ "$ck" != "-" ] && ckarg="--checkpoint $ck"
    guarded ${name}_try$try $PY -m scripts.p2p.train_sapg --task $task --num-envs $N --run-dir $dir --name 0_td \
      --play2perfect $P2P/play2perfect --max-epochs $target --max-hours $h --started-at $t0 --save-frequency 5 \
      --save-every-hours $sev --minibatch-size $MB --seed $SEED --rl-device $RL_DEVICE \
      --agent-set params.config.expl_coef_block_size=$B $ckarg --set $L "$@" --out $dir/train_try$try.json
    local bh=$(jget $dir/train_try$try.json budget_hit_epoch)
    if [ -n "$bh" ] && [ "$bh" != "None" ]; then
      echo "end $(date +%s) $(date -Is) tries $try" >> $dir/meta.txt; echo "epoch $bh, try $try, $(date -Is)" > $dir/DONE
      log "$name DONE (budget, try $try, epoch $bh)"; return 0; fi
    local ne=$(basename "$(newest_ckpt $dir)" | sed -nE 's/.*_ep_([0-9]+)_.*/\1/p')
    if [ "$frames" != 0 ] && [ -n "$ne" ] && [ "$ne" -ge "$target" ]; then
      echo "end $(date +%s) $(date -Is) tries $try (frames)" >> $dir/meta.txt; echo "epoch $ne (frames $frames), try $try, $(date -Is)" > $dir/DONE
      log "$name DONE (env-step budget: epoch $ne >= $target, try $try)"; return 0; fi
    ck=$(resume_ckpt $dir); [ -z "$ck" ] && ck=$from
    log "$name try $try ended before its budget ($(python3 -c "print(round(($(date +%s) - $t0)/3600, 2))") h of $h); resuming from ${ck}"
    try=$((try + 1))
    gate ${name}_retry $GPU_NEED $RAM_NEED
  done
  echo "end $(date +%s) $(date -Is) FAILED" >> $dir/meta.txt; log "$name FAILED"; return 1
}
# Play's checkpoints at least PLAY_EVAL_GAP_H apart (by file time, from the first), plus the last
play_pick() {
  python3 - "$PLAY_EVAL_GAP_H" $(ckpts_sorted $RD/$1) <<'PYEOF'
import os, sys
gap, cks = float(sys.argv[1]) * 3600, sys.argv[2:]
pick, last_t = [], None
for c in cks:
    t = os.path.getmtime(c)
    if last_t is None or t - last_t >= gap:
        pick.append(c); last_t = t
if cks and cks[-1] not in pick:
    pick.append(cks[-1])
print(" ".join(pick))
PYEOF
}
# evals <name> <task> <problem> <seed> <all|play>: checkpoints in epoch order on one build, the last one recorded
evals() {
  local name=$1 task=$2 prob=$3 seed=$4 which=$5 cks
  if [ -e $RD/$name/EVALS_DONE ]; then log "$name evals already done: skipped"; return 0; fi
  [ -e $RD/$name/ckpt_evals.jsonl ] && mv $RD/$name/ckpt_evals.jsonl $RD/$name/ckpt_evals.partial.$(date +%s).jsonl
  if [ $which = play ]; then cks=$(play_pick $name); else cks=$(ckpts_sorted $RD/$name | tr '\n' ' '); fi
  [ -z "$cks" ] && { log "$name evals FAILED: no checkpoint"; return 1; }
  echo $cks | tr ' ' '\n' > $RD/$name/ckpts_evaluated.txt
  gate ${name}_evals $EVAL_NEED_MIB 6
  guarded ${name}_evals $PY -m scripts.p2p.eval_policy --task $task --problem $prob --checkpoint $cks --num-envs $EVAL_N \
    --steps $EVAL_STEPS --seed $seed --rl-device $RL_DEVICE --set $L --out $RD/$name/ckpt_evals.jsonl --record-dir $RD/$name/record_final
  if [ $? -eq 0 ]; then touch $RD/$name/EVALS_DONE; log "$name evals DONE ($(wc -l < $RD/$name/ckpt_evals.jsonl) of $(echo $cks | wc -w) checkpoints)"
  else log "$name evals FAILED"; fi
}

log "chain start ($MACHINE), commit $(git rev-parse --short HEAD) in $WT; dexsuite from $($PY -c 'import dexsuite; print(dexsuite.__file__)' 2>/dev/null); settings: $N envs / $B, minibatch $MB, seed $SEED, $L; budgets play $H_PLAY h, fine-tunes $H_FT h, scratch $H_SCRATCH h"

# ---- start gate: the pilot's TD3 checkpoint evals done (or the pilot gone), then stop the pilot chain (only its session)
n=0
while [ -n "$PILOT_LOG" ]; do
  stop_requested
  pp=$(pgrep -f "^bash $PILOT_PAT" | head -1)
  if grep -qE "td3_play evals (DONE|FAILED)" $PILOT_LOG 2>/dev/null; then log "START GATE: the pilot logged $(grep -E 'td3_play evals (DONE|FAILED)' $PILOT_LOG | tail -1 | cut -c1-120)"; break; fi
  if [ -z "$pp" ]; then log "START GATE: the pilot chain is not running (its last line: $(tail -1 $PILOT_LOG 2>/dev/null | cut -c1-120))"; break; fi
  [ $((n % 60)) -eq 0 ] && log "waits for the pilot's TD3 evals (pilot chain pid $pp; its last line: $(tail -1 $PILOT_LOG | cut -c1-120))"
  n=$((n + 1)); sleep $GATE_SLEEP
done
pp=""; [ -n "$PILOT_LOG" ] && pp=$(pgrep -f "^bash $PILOT_PAT" | head -1)
if [ -n "$pp" ]; then
  sid=$(ps -o sid= -p $pp | tr -d ' ')
  if [ -n "$sid" ] && [ "$sid" != "$(ps -o sid= -p $$ | tr -d ' ')" ]; then
    log "stopping the pilot chain (pid $pp, session $sid): $(ps -s $sid -o pid=,args= | cut -c1-100 | tr '\n' ';')"
    pkill -TERM -s $sid; sleep 20; pkill -KILL -s $sid 2>/dev/null
    sleep 10
    log "PILOT_STOPPED (session $sid: $(ps -s $sid -o pid= | wc -l) processes left); its last line: $(tail -1 $PILOT_LOG | cut -c1-120)"
  fi
fi

[ "$ONLY_STOP_PILOT" = 1 ] && { log "PILOT_STOP_ONLY_DONE (decision 19: the long run is math-desktop's)"; exit 0; }

# ---- decision 19: another lane's run first (md: lane G's G5, its result sets SUBSTEPS)
n=0
while [ -n "$WAIT_LOG" ]; do
  stop_requested
  if grep -q "$WAIT_MARK" "$WAIT_LOG" 2>/dev/null; then log "WAIT GATE: $WAIT_LOG shows $WAIT_MARK"; break; fi
  if [ -n "$WAIT_PROC" ] && ! pgrep -f "^bash $WAIT_PROC" >/dev/null; then log "WAIT GATE: no $WAIT_MARK, but its chain is not running (last line: $(tail -1 $WAIT_LOG 2>/dev/null | cut -c1-120))"; break; fi
  [ $((n % 60)) -eq 0 ] && log "waits for $WAIT_MARK in $WAIT_LOG (its last line: $(tail -1 $WAIT_LOG 2>/dev/null | cut -c1-120))"
  n=$((n + 1)); sleep $GATE_SLEEP
done

# ---- decision 18: the overview's settings file (the test round's pick); nothing of ours on the GPU until it is complete
isnum() { [[ "$1" =~ ^[0-9]+([.][0-9]+)?$ ]]; }
n=0
while true; do
  stop_requested
  if [ -s $GO ]; then
    unset HAND_CAP FALL_PENALTY SUBSTEPS ARM_NOISE_SCALES HAND_COLLISION HAND_DRIVE
    . $GO
    if isnum "${HAND_CAP:-}" && isnum "${FALL_PENALTY:-}" && isnum "${SUBSTEPS:-}" && [[ "${ARM_NOISE_SCALES:-}" =~ ^[0-9.]+(,[0-9.]+){6}$ ]] \
      && [[ "${HAND_COLLISION:-boxes}" =~ ^(boxes|hulls)$ ]] && [[ "${HAND_DRIVE:-implicit}" =~ ^(implicit|explicit)$ ]]; then
      HAND_COLLISION=${HAND_COLLISION:-boxes}; HAND_DRIVE=${HAND_DRIVE:-implicit}; break; fi
    [ $((n % 60)) -eq 0 ] && log "$GO found but not complete (needs numbers HAND_CAP, FALL_PENALTY, SUBSTEPS and ARM_NOISE_SCALES as 7 comma-separated numbers): $(tr '
' ' ' < $GO | cut -c1-200)"
  else
    [ $((n % 60)) -eq 0 ] && log "waits for the overview's $GO (decision 18: HAND_CAP, FALL_PENALTY, SUBSTEPS, ARM_NOISE_SCALES)"
  fi
  n=$((n + 1)); sleep $GATE_SLEEP
done
L="robot.base=table robot.hand_ranges=B sim.substeps=$SUBSTEPS reward.fingertip_distance_from_pad=true robot.hand_effort_limit=$HAND_CAP reward.fall_penalty=$FALL_PENALTY reset.reset_dof_pos_arm_scales=$ARM_NOISE_SCALES robot.hand_collision=$HAND_COLLISION robot.hand_drive=$HAND_DRIVE sim.collision_broad_phase_multiplier=16 sim.gpu_split_narrowphase=false"
cp $GO $RD/GO.env.used
log "GO.env read: HAND_CAP=$HAND_CAP FALL_PENALTY=$FALL_PENALTY SUBSTEPS=$SUBSTEPS ARM_NOISE_SCALES=$ARM_NOISE_SCALES HAND_COLLISION=$HAND_COLLISION HAND_DRIVE=$HAND_DRIVE; settings: $L"

# ---- probes: 20 epochs each at these settings, for the card and RAM the gates use
for t in play pa; do
  task=p2p_play; extra=""; [ $t = pa ] && { task=p2p_precise_assembly; extra="precise_assembly.problem=bigpeg.tol10mm"; }
  if [ "$(jget $RD/probe_$t.json status)" != ok ]; then
    gate PROBE_$t $PROBE_NEED_MIB 8
    guarded PROBE_$t $PY -m scripts.p2p.train_sapg --task $task --num-envs $N --max-epochs $PROBE_EPOCHS --run-dir $RD/probe_$t \
      --name 0_td --play2perfect $P2P/play2perfect --minibatch-size $MB --seed $SEED --rl-device $RL_DEVICE \
      --agent-set params.config.expl_coef_block_size=$B --set $L $extra --out $RD/probe_$t.json
    log "PROBE_$t: status $(jget $RD/probe_$t.json status), process card peak $(jget $RD/probe_$t.json proc_gpu_peak_mib) MiB, env-steps/s $(jget $RD/probe_$t.json env_steps_per_s_wall), build $(jget $RD/probe_$t.json build_s) s"
  fi
done
num_or() {  # a measured card peak in MiB, or the estimate when it is missing or implausibly small (a CPU run reads 0)
  python3 -c "import sys
try: x = float(sys.argv[1])
except ValueError: x = 0.0
print(int(x) + 1 if x >= 1000 else int(sys.argv[2]))" "$1" "$2"; }
PLAY_GPU=$(num_or "$(jget $RD/probe_play.json proc_gpu_peak_mib)" $PROBE_NEED_MIB)
PA_GPU=$(num_or "$(jget $RD/probe_pa.json proc_gpu_peak_mib)" $PROBE_NEED_MIB)
PLAY_RSS=$(awk '{print int($3/1024)+1}' $RD/PROBE_play.peak 2>/dev/null); PLAY_RSS=${PLAY_RSS:-8}
PA_RSS=$(awk '{print int($3/1024)+1}' $RD/PROBE_pa.peak 2>/dev/null); PA_RSS=${PA_RSS:-7}
[ -n "$GPU_NEED_OVERRIDE" ] && { PLAY_GPU=$GPU_NEED_OVERRIDE; PA_GPU=$GPU_NEED_OVERRIDE; }
log "PROBES (measured): Play needs $PLAY_GPU MiB, $PLAY_RSS GB; PreciseAssembly $PA_GPU MiB, $PA_RSS GB"

# ---- play: 120 h, then its checkpoints >= 4 h apart plus the last (seed 42)
GPU_NEED=$PLAY_GPU; RAM_NEED=$PLAY_RSS
gate PLAY $GPU_NEED $RAM_NEED
train play p2p_play $H_PLAY - $PLAY_SAVE_EVERY_H
evals play p2p_play blocks 42 play
PLAY_CK=$(newest_ckpt $RD/play)
log "PLAY final checkpoint: ${PLAY_CK:-none}"

# ---- fine-tunes from play (6 h each): 10 -> 4 -> 2 mm chained; flip from play; then task 1 from scratch at 10 mm
GPU_NEED=$PA_GPU; RAM_NEED=$PA_RSS
pa_stage() {  # <name> <problem> <hours> <from|->
  local name=$1 prob=$2 h=$3 from=$4
  if [ "$from" != "-" ] && [ ! -s "$from" ]; then log "$name FAILED: no start checkpoint ('$from')"; return 1; fi
  gate $name $GPU_NEED $RAM_NEED
  train $name p2p_precise_assembly $h $from $SAVE_EVERY_H precise_assembly.problem=$prob
  evals $name p2p_precise_assembly $prob 0 all
}
pa_stage ft10 bigpeg.tol10mm $H_FT ${PLAY_CK:--x}
pa_stage ft4 bigpeg.tol4mm $H_FT "$(newest_ckpt $RD/ft10)"
pa_stage ft2 bigpeg.tol2mm $H_FT "$(newest_ckpt $RD/ft4)"
pa_stage flip flipblock.tol4mm $H_FT ${PLAY_CK:--x}
pa_stage scratch10 bigpeg.tol10mm $H_SCRATCH -
log "CHAIN_TD_L_DONE"
