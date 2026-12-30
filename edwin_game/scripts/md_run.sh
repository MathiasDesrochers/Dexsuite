#!/bin/bash
# Edwin-Multiagent on math-desktop and abu: the one launcher. Every Python run of ours goes through it:
#   ~/edwin-coord/run.sh ~/edwin-coord/py_agents.sh -m pytest edwin_game/tests -q
# ~/edwin-coord/run.sh is a copy of this file (edwin_game/scripts/md_run.sh): change it here, then copy it beside the
# old one and mv it in place (a running bash reads its script as it goes: never edit that copy).
#
# Why: math-desktop has 30 GB of RAM and no swap. On 21 Dec our own replays filled it and it froze for hours. And
# PTL-BlindGrasp's jobs always go first there. Modelled on BlindGrasp's ~/blindgrasp/isaac.sh. It:
#   - refuses while a BlindGrasp job runs (what counts: see SCAN below) or someone holds ~/blindgrasp/gpu.lock (it only
#     reads /proc/locks, it never takes that lock), under 8 GB of disk free, or while every slot is taken: this machine
#     runs as many of ours side by side as ~/edwin-coord/slots says (one number, 1 without the file, never over 5);
#   - refuses under 12 GB of memory available, plus 6 GB for each run of ours already on (each may still grow to its cap);
#   - runs the command at the lowest priority in its own systemd scope, capped at 6 GB of memory and no swap: over the
#     cap the kernel kills our job alone, never the machine;
#   - gives each slot its own compile cache (~/edwin-coord/cache/slot<k>, through XDG_CACHE_HOME): Genesis' cache takes
#     one user at a time, and a run killed at the wrong moment leaves it locked for good;
#   - looks again every 30 s and stops our job if a BlindGrasp job has appeared;
#   - stops our job after 30 minutes; prints the peak memory at the end; writes a memory curve to logs/mem/<unit>.tsv
#     and a line to logs/runs.tsv.
#
# Exit codes: the command's own, or
#   70 refused: BlindGrasp   71 refused: memory   72 refused: disk   73 refused: no slot free   2 usage
#   75 stopped: a BlindGrasp job appeared   124 stopped: time limit   137 killed by the memory cap
#   beside a training (below): 74 refused: the graphics card is too full   76 stopped: too little room left for it
#
# Beside a BlindGrasp training:  EDWIN_BESIDE=1 ~/edwin-coord/run.sh <command>
# Only on a machine with the file ~/edwin-coord/beside: abu (62 GB), never math-desktop (30 GB, no swap). Mathias, 28 Dec:
# both projects at once there, "but whats out for RAM". A BlindGrasp job then neither refuses nor stops ours, but ours
# stays small: one of ours at a time, 4 GB of memory, 20 minutes, two of the processor's cores. It starts only with 24 GB
# of memory available and 4 GB of the graphics card free, and it's stopped as soon as under 16 GB or 2 GB are left.
# The same without the graphics card:  EDWIN_BESIDE=cpu ~/edwin-coord/run.sh <command>
# For planning and physics while a training fills the card (Mathias, 30 Dec: "share the compute with blptl agent", which "have
# compute priority"). The job can't see the card: CUDA is hidden, drawing goes through Mesa on the processor (tried: 4 arm pictures in 21 s). Two of
# ours at a time, 4 GB and two cores each, 20 minutes. All the memory caps given on the machine, this one included, must fit
# in EDWIN_CAPS_GB (59, abu's rule). Stopped as soon as under 16 GB of memory are left.
# To stop ours and keep it off:  rm ~/edwin-coord/beside
# Settings, which can only make it stricter: EDWIN_MAX_MIN (30), EDWIN_MEM_CAP_MB (6144), EDWIN_MIN_MEM_GB (12),
# EDWIN_MIN_DISK_GB (8), EDWIN_POLL_S (30), EDWIN_SLOTS (the machine's), EDWIN_ALSO_YIELD_TO (one more folder treated like ~/blindgrasp, for tests);
# beside a training: EDWIN_MIN_CARD_MB (4000), EDWIN_KEEP_CARD_MB (2000), EDWIN_KEEP_MEM_GB (16).
set -u
E=$HOME/edwin-coord
[ $# -ge 1 ] || { echo "usage: $0 <command> [args]" >&2; exit 2; }
for v in EDWIN_MAX_MIN EDWIN_MEM_CAP_MB EDWIN_MIN_MEM_GB EDWIN_MIN_DISK_GB EDWIN_POLL_S EDWIN_SLOTS EDWIN_MIN_CARD_MB EDWIN_KEEP_CARD_MB EDWIN_KEEP_MEM_GB EDWIN_CAPS_GB; do
  case "${!v:-1}" in *[!0-9]*|0) echo "run.sh: $v must be a whole number above 0" >&2; exit 2 ;; esac
done
atmost()  { [ "$1" -le "$2" ] && echo "$1" || echo "$2"; }
atleast() { [ "$1" -ge "$2" ] && echo "$1" || echo "$2"; }
MAXMIN=$(atmost "${EDWIN_MAX_MIN:-30}" 30)
CAP=$(atmost "${EDWIN_MEM_CAP_MB:-6144}" 6144)
MINMEM=$(atleast "${EDWIN_MIN_MEM_GB:-12}" 12)
MINDISK=$(atleast "${EDWIN_MIN_DISK_GB:-8}" 8)
POLL=$(atmost "${EDWIN_POLL_S:-30}" 30)
SLOTS=$(tr -dc 0-9 < "$E/slots" 2>/dev/null); SLOTS=$(atmost "$(atleast "${SLOTS:-1}" 1)" 5)
SLOTS=$(atmost "${EDWIN_SLOTS:-$SLOTS}" "$SLOTS")
BESIDE=0; CARD=1; pin=()
if [ "${EDWIN_BESIDE:-0}" = 1 ] || [ "${EDWIN_BESIDE:-0}" = cpu ]; then
  [ -e "$E/beside" ] || { echo "run.sh: not beside a training on this machine (no $E/beside): not started" >&2; exit 70; }
  BESIDE=1; SLOTS=1
  [ "$EDWIN_BESIDE" != cpu ] || { CARD=0; SLOTS=2; }
  CAP=$(atmost "$CAP" 4096); MAXMIN=$(atmost "$MAXMIN" 20); MINMEM=$(atleast "$MINMEM" 24); POLL=$(atmost "$POLL" 5)
  MINCARD=$(atleast "${EDWIN_MIN_CARD_MB:-4000}" 4000)
  KEEPCARD=$(atleast "${EDWIN_KEEP_CARD_MB:-2000}" 2000); KEEPMEM=$(atleast "${EDWIN_KEEP_MEM_GB:-16}" 16)
  CAPSGB=$(atmost "${EDWIN_CAPS_GB:-59}" 59)
fi
# Two cores of the machine, both threads of each, from its last ones: slot 1 the last two, slot 2 the two before.
two_cores() { lscpu -p=CPU,CORE | awk -F, -v s="$1" '!/^#/{a[$2]=a[$2] "," $1; if($2>m) m=$2} END{k=m-2*(s-1); print substr(a[k] a[k-1], 2)}'; }
caps_given() {   # MB, all the memory caps of the running jobs of this user, ours included
  cat "/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/app.slice/"*/memory.max 2>/dev/null | grep -v max | awk '{s+=$1} END{printf "%d", s/1048576}'; }
mem_left()  { awk '/^MemAvailable:/{printf "%d", $2/1048576}' /proc/meminfo; }                                       # GB
card_left() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -n | head -1 | tr -dc 0-9; }  # MB
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}

# Prints one line per BlindGrasp job found, nothing when there is none; exit 0 only if the look itself worked.
# A job: a process whose command, program or working folder is under ~/blindgrasp, or in one of its launcher's scopes
# (blptl-*). Not a job: its always-on demo page (blindgrasp-page.service, a small web server), sleep/tail/pgrep,
# and an idle shell (one with nothing but those, or other shells, under it). Ourselves and our parents are skipped.
SCAN='
import os, re, sys
home, me = os.path.expanduser("~"), os.getpid()
roots = [home + "/blindgrasp"] + ([os.path.realpath(sys.argv[1])] if len(sys.argv) > 1 and sys.argv[1] else [])
pats = [re.compile(r"(?:%s)(?:/|\s|$)" % "|".join([re.escape(r)] + (["~/blindgrasp", r"\$HOME/blindgrasp"] if i == 0 else [])))
        for i, r in enumerate(roots)]
SHELLS, SMALL = {"bash", "sh", "dash", "zsh", "fish", "tmux: server", "tmux: client", "sshd"}, {"sleep", "tail", "pgrep"}
def rd(p):
    with open(p, "rb") as f: return f.read().decode("utf-8", "replace")
def ln(p):
    try: return os.readlink(p)
    except OSError: return ""
P = {}
for d in os.listdir("/proc"):
    if not d.isdigit(): continue
    try:
        st = rd(f"/proc/{d}/stat"); comm = st[st.index("(") + 1:st.rindex(")")]; f = st[st.rindex(")") + 2:].split()
        if f[0] == "Z": continue
        P[int(d)] = dict(comm=comm, ppid=int(f[1]), cmd=rd(f"/proc/{d}/cmdline").replace("\0", " ").strip(),
                         cwd=ln(f"/proc/{d}/cwd"), exe=ln(f"/proc/{d}/exe"), cg=rd(f"/proc/{d}/cgroup"))
    except (OSError, ValueError): continue
skip, p = set(), me
while p in P: skip.add(p); p = P[p]["ppid"]
kids = {}
for q, v in P.items(): kids.setdefault(v["ppid"], []).append(q)
def busy(q):
    return any((P[k]["comm"] not in SHELLS | SMALL and k not in skip) or busy(k) for k in kids.get(q, []) if k != me)
for q, v in sorted(P.items()):
    if q in skip or v["comm"] in SMALL or "/blindgrasp-page.service" in v["cg"]: continue
    under = any(v["cwd"] == r or v["cwd"].startswith(r + "/") or v["exe"].startswith(r + "/") for r in roots)
    if not (under or any(x.search(v["cmd"]) for x in pats) or "/blptl-" in v["cg"]): continue
    if v["comm"] in SHELLS and not busy(q): continue
    comm, cwd, cmd = v["comm"], v["cwd"], v["cmd"][:110]
    print(f"pid {q} ({comm}) in {cwd}: {cmd}")
for r in roots:
    try: s = os.stat(r + "/gpu.lock")
    except OSError: continue
    key = "%02x:%02x:%d" % (os.major(s.st_dev), os.minor(s.st_dev), s.st_ino)
    for l in rd("/proc/locks").splitlines():
        w = l.split()
        if key in w and "->" not in w: print(f"{r}/gpu.lock is held (pid {w[4]})")
'
look() { /usr/bin/python3 -I -c "$SCAN" "${EDWIN_ALSO_YIELD_TO:-}"; }

say() { echo "run.sh $(date '+%F %T'): $*" >&2; }
found=$(look) || { say "couldn't look for BlindGrasp jobs: not started"; exit 70; }
[ -z "$found" ] || [ "$BESIDE" = 1 ] || { say "a BlindGrasp job is on, it goes first: not started"; echo "$found" | head -5 >&2; exit 70; }
disk=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
[ "$disk" -ge "$MINDISK" ] || { say "$disk GB of disk free (wants $MINDISK): not started"; exit 72; }
# The slots: one lock file each, run.lock (the first, as when there was only one), run.2.lock, run.3.lock... The job
# inherits its slot's lock (fd 9): if this launcher dies first, the slot stays taken until the job is gone too.
# Starts go one at a time (fd 8, start.lock), so two of them never count the same free slot or the same memory.
exec 8>>"$E/start.lock"
flock -w 60 8 || { say "another start is stuck ($E/start.lock): not started"; exit 73; }
slot=0; taken=0
for k in 1 2 3 4 5; do
  f=$E/run.lock; [ "$k" = 1 ] || f=$E/run.$k.lock
  [ "$k" -le "$SLOTS" ] || [ -e "$f" ] || continue
  if [ "$slot" = 0 ] && [ "$k" -le "$SLOTS" ]; then
    exec 9>>"$f"
    if flock -n 9; then slot=$k; else taken=$((taken + 1)); exec 9>&-; fi
  else
    flock -n "$f" true || taken=$((taken + 1))
  fi
done
[ "$slot" != 0 ] && [ "$taken" -lt "$SLOTS" ] || { say "$taken of our runs are on, all $SLOTS slot(s) taken: not started"; exit 73; }
mem=$(mem_left)
want=$(( MINMEM + 6 * taken ))
[ "$mem" -ge "$want" ] || { say "$mem GB of memory available (wants $want with $taken other run(s) of ours on): not started"; exit 71; }
if [ "$BESIDE" = 1 ]; then
  pin=(taskset -c "$(two_cores "$slot")")
  caps=$(caps_given)
  [ $(( ${caps:-0} + CAP )) -le $(( CAPSGB * 1024 )) ] || { say "$(( ${caps:-0} / 1024 )) GB of memory caps are given already (at most $CAPSGB with ours): not started"; exit 71; }
fi
if [ "$BESIDE" = 1 ] && [ "$CARD" = 0 ]; then
  export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=none LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
  # Mesa lists the card's own slot first (it can't draw there: the job crashes), its software one second
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json EGL_DEVICE_ID=1 EDWIN_NO_CARD=1
elif [ "$BESIDE" = 1 ]; then
  card=$(card_left)
  [ "${card:-0}" -ge "$MINCARD" ] || { say "${card:-no} MB of the graphics card free (wants $MINCARD): not started"; exit 74; }
fi

export XDG_CACHE_HOME=$E/cache/slot$slot
mkdir -p "$XDG_CACHE_HOME"
rm -f "$XDG_CACHE_HOME"/quadrants/qdcache/*/ticache.lock     # left by a killed run: the slot is ours alone

U=edwin-run-$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$E/logs/mem"
CURVE=$E/logs/mem/$U.tsv
END=$(mktemp "$E/logs/mem/.end_XXXXXX")
printf 's\tjob_mb\twith_file_cache_mb\n' > "$CURVE"
say "start $U | slot $slot of $SLOTS | $mem GB available, $disk GB of disk free | cap $CAP MB, $MAXMIN min$([ "$BESIDE" = 0 ] || echo " | beside a training: $([ "$CARD" = 1 ] && echo "$card MB of the card free" || echo "no card"), cores ${pin[2]}") | $*"
t0=$(date +%s)
# In the scope: the command, then the scope's own peak and cap-kill count. RuntimeMaxSec is only the backstop for a
# launcher that died. From systemd 253 on (abu), a scope is stopped whole when the kernel kills one of its processes,
# before the peak is written: OOMPolicy=continue leaves that to us, as on math-desktop's older one.
oomp=(); [ "$(systemctl --version | awk 'NR==1{print int($2)}')" -lt 253 ] || oomp=(-p OOMPolicy=continue)
systemd-run --user --scope --quiet --collect --unit="$U" "${oomp[@]}" -p MemoryMax="${CAP}M" -p MemorySwapMax=0 \
  -p RuntimeMaxSec=$(( MAXMIN * 60 + 120 )) nice -n 19 ionice -c 3 "${pin[@]}" \
  bash -c 'F=$1; shift; "$@"; r=$?; d=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
    { cat "$d/memory.peak"; awk "/^oom_kill /{print \$2}" "$d/memory.events"; } > "$F" 2>/dev/null; exit $r' \
  _ "$END" "$@" 8>&- &
job=$!
exec 8>&-                              # the next start may go
CG=""; last_peak=0; why=""
stop_job() {   # ask, wait 10 s, then kill: only our own scope
  systemctl --user kill --signal=TERM "$U.scope" 2>/dev/null
  for _ in $(seq 20); do systemctl --user is-active --quiet "$U.scope" || return 0; sleep 0.5; done
  systemctl --user kill --signal=KILL "$U.scope" 2>/dev/null
}
trap 'say "interrupted: stopping our job"; stop_job; rm -f "$END"; exit 130' INT TERM HUP
next_look=$(( t0 + POLL ))
while kill -0 "$job" 2>/dev/null; do
  sleep 1
  now=$(date +%s)
  [ -n "$CG" ] || CG=$(systemctl --user show -p ControlGroup --value "$U.scope" 2>/dev/null)
  if [ -n "$CG" ] && [ $(( (now - t0) % 5 )) -eq 0 ] && [ -r "/sys/fs/cgroup$CG/memory.stat" ]; then
    a=$(awk '/^(anon|shmem) /{s+=$2} END{printf "%d", s/1048576}' "/sys/fs/cgroup$CG/memory.stat" 2>/dev/null)
    c=$(cat "/sys/fs/cgroup$CG/memory.current" 2>/dev/null); last_peak=$(cat "/sys/fs/cgroup$CG/memory.peak" 2>/dev/null || echo "$last_peak")
    printf '%s\t%s\t%s\n' "$(( now - t0 ))" "${a:-}" "$(( ${c:-0} / 1048576 ))" >> "$CURVE"
  fi
  if [ "$now" -ge "$next_look" ]; then
    next_look=$(( now + POLL ))
    if [ "$BESIDE" = 1 ]; then
      found=""; m=$(mem_left); c=$KEEPCARD; [ "$CARD" = 0 ] || c=$(card_left)
      [ -e "$E/beside" ] || { why=room; say "$E/beside is gone: stopping ours"; stop_job; break; }
      if [ "${m:-0}" -lt "$KEEPMEM" ] || [ "${c:-0}" -lt "$KEEPCARD" ]; then
        why=room; say "${m:-?} GB of memory and ${c:-?} MB of the card left (keeps $KEEPMEM and $KEEPCARD): stopping ours"; stop_job; break; fi
    else
      found=$(look) || found="(the look itself failed)"
    fi
    if [ -n "$found" ]; then
      why=blindgrasp; say "a BlindGrasp job appeared, it goes first: stopping ours"; echo "$found" | head -5 >&2; stop_job; break; fi
  fi
  if [ $(( now - t0 )) -ge $(( MAXMIN * 60 )) ]; then
    why=time; say "over $MAXMIN min: stopping our job"; stop_job; break; fi
done
wait "$job"; rc=$?
peak=$(sed -n 1p "$END"); oom=$(sed -n 2p "$END"); rm -f "$END"
systemctl --user stop "$U.scope" 2>/dev/null       # whatever it left behind in its scope
peak=$(( ${peak:-${last_peak:-0}} / 1048576 ))
[ "$why" != blindgrasp ] || rc=75
[ "$why" != time ] || rc=124
[ "$why" != room ] || rc=76
if [ "${oom:-0}" != 0 ]; then say "killed by its memory cap ($CAP MB)"; rc=137; fi
say "end $U | peak memory $peak MB (cap $CAP) | cap kills ${oom:-0} | exit $rc | $(( $(date +%s) - t0 )) s | $CURVE"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$U" "$peak" "${oom:-0}" "$rc" "$(( $(date +%s) - t0 ))" "$*" >> "$E/logs/runs.tsv"
exit "$rc"
