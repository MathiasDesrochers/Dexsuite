#!/bin/bash
# Lane TD's chain on hormoz (P2P TD - DexSuite trainings, steps 1 and 3-6), one detached session:
#   setsid nohup bash $WT/scripts/p2p/td/chain_td.sh > $P2P/logs/chain_td.log 2>&1 < /dev/null &
# Order (the sheet's "hormoz: the order"): every GPU job starts only after lane R's chain_h5.log shows SCRATCH_LAUNCH or
# CHAIN_H5_DONE, and with decision 7's room at that job's peak (card free >= peak + 8 GiB, MemAvailable >= its RAM +
# 12 GB, R's and anas' use counted). A job that doesn't fit beside R's from-scratch training waits for CHAIN_H5_DONE, so
# it never takes the card in the gap before R's checkpoint evals. Each job runs under a guard that kills only our job
# if MemAvailable < 6 GB (decision 7) or the card has < 2 GiB free.
# Stages: TD1 (20 iterations each: PreciseAssembly 6,144/1,024 and Play 6,144/1,024, decision 3 amended 12-06; before: Play 12,288 if it
# doesn't leave 8 GiB with hormoz to ourselves), TD2 task 1 from scratch at 10 mm (4 h), TD3 Play (24 h), TD4 fine-tunes
# 10 -> 4 -> 2 mm (3 h each), TD5 task 2 from Play (3 h); after each training its checkpoint evals, the last one recorded.
# A training that dies before its budget resumes from its newest checkpoint for the time left (3 tries); a job whose
# log stays unchanged for 60 min is killed (hang watchdog).
set -u
. /usr/local/data/mdesro4/p2p-leap/env.sh >/dev/null 2>&1
WT=$P2P/wt/p2p/train-dexsuite
RD=$P2P/runs/lane-td
RLOG=$P2P/logs/chain_h5.log
mkdir -p $RD
cd $WT || exit 1
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 $P2P_DEXSUITE/bin/python"
TOTAL_MIB=49140
log() { echo "[td] $(date '+%m-%d %T') $*"; }
card_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
ram_avail_gb() { awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo; }
r_done() { grep -q CHAIN_H5_DONE $RLOG 2>/dev/null || ! pgrep -f "logs/chain_h5.sh" >/dev/null; }  # done, or its chain is gone
r_started() { grep -q "SCRATCH_LAUNCH\|CHAIN_H5_DONE" $RLOG 2>/dev/null; }
r_training() { pgrep -f "scratch_n12288_b2048/run" >/dev/null; }
room() {  # room <gpu_peak_MiB> <ram_peak_GB>
  local free=$(( TOTAL_MIB - $(card_used) )); local ram=$(ram_avail_gb)
  [ "$free" -ge $(( $1 + 8192 )) ] && awk -v a=$ram -v b=$2 'BEGIN{exit !(a >= b + 12)}'; }
gate() {  # gate <name> <gpu_peak_MiB> <ram_peak_GB>: the sheet's order + decision 7
  local n=0
  while true; do
    if r_done && room $2 $3; then break; fi
    if ! r_done && r_started && r_training && room $2 $3; then break; fi
    [ $((n % 30)) -eq 0 ] && log "$1 waits: R done=$(r_done && echo y || echo n) R training=$(r_training && echo y || echo n), card used $(card_used) MiB, RAM avail $(ram_avail_gb) GB, needs ${2} MiB + 8 GiB and ${3} + 12 GB"
    n=$((n + 1)); sleep 60
  done
  log "$1 GO: card used $(card_used) MiB, RAM avail $(ram_avail_gb) GB; who: $(who | awk '{print $1}' | sort -u | tr '\n' ' ')"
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
      log "$name KILLED by the guard: card $m MiB, RAM avail $ram GB"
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
newest_ckpt() { find "$1" -name 'last_*_ep_*.pth' 2>/dev/null | awk -F'_ep_' '{split($2,a,"_"); print a[1], $0}' | sort -n | tail -1 | cut -d' ' -f2; }
# train <name> <task> <envs> <block> <hours> <from-ckpt|-> [env overrides...]
train() {
  local name=$1 task=$2 n=$3 b=$4 h=$5 from=$6; shift 6
  local dir=$RD/$name t0=$(date +%s) try=1 ck=$from
  mkdir -p $dir
  echo "commit $(git rev-parse --short HEAD) host $(hostname) task $task envs $n block $b hours $h from $from set [$*] start $t0 $(date -Is)" > $dir/meta.txt
  while [ $try -le 3 ]; do
    local left=$(python3 -c "print(max(0.0, $h - ($(date +%s) - $t0)/3600))")
    local ckarg=""; [ "$ck" != "-" ] && ckarg="--checkpoint $ck"
    guarded ${name}_try$try $PY -m scripts.p2p.train_sapg --task $task --num-envs $n --run-dir $dir --name 0_td \
      --play2perfect $P2P/play2perfect --max-epochs 1000000 --max-hours $h --started-at $t0 --save-frequency 5 \
      --agent-set params.config.expl_coef_block_size=$b $ckarg --set "$@" --out $dir/train_try$try.json
    if [ "$(jget $dir/train_try$try.json budget_hit_epoch)" != "None" ] && [ -n "$(jget $dir/train_try$try.json budget_hit_epoch)" ]; then
      echo "end $(date +%s) $(date -Is) tries $try" >> $dir/meta.txt; log "$name DONE (budget, try $try)"; return 0; fi
    ck=$(newest_ckpt $dir); [ -z "$ck" ] && ck=$from
    log "$name try $try ended before its budget ($(python3 -c "print(round(($(date +%s) - $t0)/3600, 2))") h of $h); resuming from ${ck}"
    try=$((try + 1))
    gate ${name}_retry $GPU_NEED $RAM_NEED
  done
  echo "end $(date +%s) $(date -Is) FAILED" >> $dir/meta.txt; log "$name FAILED"; return 1
}
# evals <name> <task> <problem> <seed>: every saved checkpoint in epoch order (one build), the last one recorded
evals() {
  local name=$1 task=$2 prob=$3 seed=$4
  local cks=$(find $RD/$name -name 'last_*_ep_*.pth' | awk -F'_ep_' '{split($2,a,"_"); print a[1], $0}' | sort -n | cut -d' ' -f2 | tr '\n' ' ')
  [ -z "$cks" ] && { log "$name evals FAILED: no checkpoint"; return 1; }
  gate ${name}_evals 6144 6
  guarded ${name}_evals $PY -m scripts.p2p.eval_policy --task $task --problem $prob --checkpoint $cks --num-envs 640 \
    --seed $seed --out $RD/$name/ckpt_evals.jsonl --record-dir $RD/$name/record_final
  [ $? -eq 0 ] && log "$name evals DONE ($(wc -l < $RD/$name/ckpt_evals.jsonl) checkpoints)" || log "$name evals FAILED"
}
final_ckpt() { find $RD/$1 -name 'last_*_ep_*.pth' | awk -F'_ep_' '{split($2,a,"_"); print a[1], $0}' | sort -n | tail -1 | cut -d' ' -f2; }

log "chain start, commit $(git rev-parse --short HEAD); R: SCRATCH_LAUNCH $(r_started && echo y || echo n), done $(r_done && echo y || echo n), training $(r_training && echo y || echo n); dexsuite from $($PY -c 'import dexsuite; print(dexsuite.__file__)' 2>/dev/null)"
# Relaunched 12-06 for decision 13 (the hand's training ranges, variant A, robot.hand_ranges=A, the port's default
# since 8189d20). Order now: TD3 Play, its fine-tunes (TD4 10 -> 4 -> 2 mm, TD5), then TD2 (task 1 from scratch) last;
# then the stopped maker-range Play's checkpoints scored for its curve. Lane TI's variant-B Isaac chain may share the
# card (decision 7): the gates count its use; nothing here ever touches it.
PA="sim.collision_broad_phase_multiplier=16 sim.gpu_split_narrowphase=false robot.hand_ranges=A"
PLAY_N=6144; PLAY_B=1024
# ---- TD1: measured 12-06 (ranges don't change memory); rerun only if its numbers are missing
for t in pa6144 play6144; do
  if [ "$(jget $RD/td1_$t.json status)" != ok ]; then
    task=p2p_precise_assembly; extra="precise_assembly.problem=bigpeg.tol10mm"; [ $t = play6144 ] && { task=p2p_play; extra=""; }
    gate TD1_$t 21000 12
    guarded TD1_$t $PY -m scripts.p2p.train_sapg --task $task --num-envs 6144 --max-epochs 20 --run-dir $RD/td1_$t \
      --name 0_td --play2perfect $P2P/play2perfect --agent-set params.config.expl_coef_block_size=1024 --set $extra $PA --out $RD/td1_$t.json
  fi
done
PA_GPU=$(jget $RD/td1_pa6144.json proc_gpu_peak_mib); [ -z "$PA_GPU" ] || [ "$PA_GPU" = None ] && PA_GPU=20000
PA_RSS=$(awk '{print int($3/1024)+1}' $RD/TD1_pa6144.peak 2>/dev/null); PA_RSS=${PA_RSS:-10}
PLAY_GPU=$(jget $RD/td1_play6144.json proc_gpu_peak_mib); [ -z "$PLAY_GPU" ] || [ "$PLAY_GPU" = None ] && PLAY_GPU=21000
PLAY_RSS=$(awk '{print int($3/1024)+1}' $RD/TD1_play6144.peak 2>/dev/null); PLAY_RSS=${PLAY_RSS:-12}
log "TD1 (measured): PreciseAssembly 6,144 needs ${PA_GPU} MiB, ${PA_RSS} GB; Play ${PLAY_N} / ${PLAY_B} needs ${PLAY_GPU} MiB, ${PLAY_RSS} GB"

# ---- TD3: Play on the block set, 24 h
GPU_NEED=$PLAY_GPU; RAM_NEED=$PLAY_RSS
gate TD3 $GPU_NEED $RAM_NEED
train td3_play p2p_play $PLAY_N $PLAY_B 24 - $PA
evals td3_play p2p_play blocks 42
PLAY_CK=$(final_ckpt td3_play)
log "TD3 final checkpoint: $PLAY_CK"

# ---- TD4: fine-tunes from Play, 6,144 / 1,024, 3 h each: 10 -> 4 -> 2 mm; TD5: task 2 from Play
GPU_NEED=$PA_GPU; RAM_NEED=$PA_RSS
if [ -n "$PLAY_CK" ]; then
  gate TD4_10 $GPU_NEED $RAM_NEED; train td4_ft10 p2p_precise_assembly 6144 1024 3 $PLAY_CK precise_assembly.problem=bigpeg.tol10mm $PA
  evals td4_ft10 p2p_precise_assembly bigpeg.tol10mm 0
  CK10=$(final_ckpt td4_ft10)
  if [ -n "$CK10" ]; then
    gate TD4_4 $GPU_NEED $RAM_NEED; train td4_ft4 p2p_precise_assembly 6144 1024 3 $CK10 precise_assembly.problem=bigpeg.tol4mm $PA
    evals td4_ft4 p2p_precise_assembly bigpeg.tol4mm 0
    CK4=$(final_ckpt td4_ft4)
    if [ -n "$CK4" ]; then
      gate TD4_2 $GPU_NEED $RAM_NEED; train td4_ft2 p2p_precise_assembly 6144 1024 3 $CK4 precise_assembly.problem=bigpeg.tol2mm $PA
      evals td4_ft2 p2p_precise_assembly bigpeg.tol2mm 0
    else log "TD4_2 FAILED: no 4 mm checkpoint"; fi
  else log "TD4_4 FAILED: no 10 mm checkpoint"; fi
  gate TD5 $GPU_NEED $RAM_NEED; train td5_flip p2p_precise_assembly 6144 1024 3 $PLAY_CK precise_assembly.problem=flipblock.tol4mm $PA
  evals td5_flip p2p_precise_assembly flipblock.tol4mm 0
else log "TD4 and TD5 FAILED: no Play checkpoint"; fi

# ---- TD2: task 1 from scratch at 10 mm, 6,144 / 1,024, 4 h, with variant A's hand (the maker-range run is kept as
# td2_scratch10_makerranges)
GPU_NEED=$PA_GPU; RAM_NEED=$PA_RSS
gate TD2 $GPU_NEED $RAM_NEED
train td2_scratch10 p2p_precise_assembly 6144 1024 4 - precise_assembly.problem=bigpeg.tol10mm $PA
evals td2_scratch10 p2p_precise_assembly bigpeg.tol10mm 0

# ---- the stopped maker-range Play (td3_play_STOPPED_dec13): its checkpoints scored with the maker's ranges, for its curve
S=td3_play_STOPPED_dec13
cks=$(find $RD/$S -name 'last_*_ep_*.pth' | awk -F'_ep_' '{split($2,a,"_"); print a[1], $0}' | sort -n | cut -d' ' -f2 | tr '\n' ' ')
if [ -n "$cks" ] && [ ! -s $RD/$S/ckpt_evals.jsonl ]; then
  gate ${S}_evals 6144 6
  guarded ${S}_evals $PY -m scripts.p2p.eval_policy --task p2p_play --checkpoint $cks --num-envs 640 --seed 42 \
    --set robot.hand_ranges=maker --out $RD/$S/ckpt_evals.jsonl
  log "$S evals $([ -s $RD/$S/ckpt_evals.jsonl ] && echo "DONE ($(wc -l < $RD/$S/ckpt_evals.jsonl) checkpoints)" || echo FAILED)"
fi
log "CHAIN_TD_DONE"
