"""Lane TD: the long Genesis chain's guard on math-desktop (decision 22): checkpoint pruner, disk guard, and Play's two stops.

Runs beside chain_td_long.sh, never touching it; stops it only through its STOP file and, where needed, a SIGTERM to its
own training process.

- Pruner (prune_ckpts.py's rule, P2P TD sheet 12-09): only last_0_td_ep_*.pth in <rd>/<stage>/0_td/nn/ are deleted.
  play: the greedy picks >= 4 h apart (play_pick's list) + the 3 newest. PA stages: every *_rew_wall.pth + the 3 newest,
  the others once older than 1 h; after the stage's EVALS_DONE, picks >= 2 h apart + the 3 newest. A pass every 30 min.
- Disk guard (every watch): under 3 GB free on ~, a chain-log line and STOP; under 1.5 GB, also SIGTERM to our own
  training/eval (python scripts.p2p.train_sapg / eval_policy with <rd>/ in its arguments).
- Play's stops (decision 22), read from Play's tensorboard as it grows, 50-epoch means (the last 50 logged values):
  * entropy: the SAPG leader's (the last block, intr_rewards/entropy_block_<N-1>: no exploration bonus, and the block the
    off-policy data are relabelled to in augment_batch_for_mixed_expl) more than --entropy-rise above its start (the mean
    of its first 50 values) at any watch;
  * lift: no 50-epoch mean of episode_cumulative/lift_bonus_rew >= --lift-bonus by --lift-by billion env-steps.
  Either one: a chain-log line "WATCH STOP: ...", STOP, SIGTERM to the Play training; the chain then ends at its retry gate
  (CHAIN_TD_L_STOPPED). The lift stop's pass is logged once ("WATCH PASS: ..."). The watch ends with Play (its DONE).
- --replay <events file>: the stop rules run over a finished run, watched every --replay-every epochs, nothing acted on.

Usage: env -u PYTHONPATH python3 -I run_guard.py --rd <run dir> --chain-log <log> --wt <worktree> [--loop]
       <env python> run_guard.py --replay <events file> [--frames-per-epoch 24576]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import shutil
import signal
import subprocess
import time

STAGES_PA = ("ft10", "ft4", "ft2", "flip", "scratch10")
PLAY_GAP_H, PA_DONE_GAP_H, PA_AGE_H, KEEP_NEWEST = 4.0, 2.0, 1.0, 3
GUARD_GB, KILL_GB = 3.0, 1.5
NAME = re.compile(r"^last_0_td_ep_(\d+)_.*\.pth$")
LIFT_TAG = "episode_cumulative/lift_bonus_rew"
LOSS_TAGS = {"losses/a_loss", "losses/c_loss", "losses/entropy", "losses/bounds_loss", "info/kl"}
DISK = os.path.expanduser("~")  # the disk the guard watches (--disk; on hormoz the data disk)
ENT_RE = re.compile(r"^intr_rewards/entropy_block_(\d+)$")


def stamp() -> str:
    return time.strftime("%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[guard] {stamp()} {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------- pruner
def ckpts(rd: str, stage: str):
    nn = os.path.join(rd, stage, "0_td", "nn")
    out = []
    if os.path.isdir(nn):
        for f in os.listdir(nn):
            m = NAME.match(f)
            p = os.path.join(nn, f)
            if m and os.path.isfile(p):
                out.append((int(m.group(1)), os.path.getmtime(p), p))
    return sorted(out)


def greedy(cks, gap_h: float) -> set:
    pick, last_t = set(), None
    for _, t, p in cks:
        if last_t is None or t - last_t >= gap_h * 3600:
            pick.add(p)
            last_t = t
    return pick


def plan(rd: str, stage: str, now: float):
    cks = ckpts(rd, stage)
    newest = {p for _, _, p in sorted(cks, key=lambda c: c[1])[-KEEP_NEWEST:]}
    if stage == "play":
        keep = greedy(cks, PLAY_GAP_H) | newest
    elif os.path.exists(os.path.join(rd, stage, "EVALS_DONE")):
        keep = greedy(cks, PA_DONE_GAP_H) | newest
    else:
        keep = {p for _, t, p in cks if p.endswith("_rew_wall.pth") or now - t < PA_AGE_H * 3600} | newest
    return [p for _, _, p in cks if p not in keep], len(cks)


def prune(rd: str, dry: bool) -> None:
    now, before, total, freed = time.time(), free_gb(), 0, 0
    for stage in ("play",) + STAGES_PA:
        drop, n = plan(rd, stage, now)
        if not n:
            continue
        size = sum(os.path.getsize(p) for p in drop)
        if drop:
            log(f"prune {stage}: keep {n - len(drop)}, {'would delete' if dry else 'delete'} {len(drop)} ({size / 1e9:.2f} GB)")
        for p in drop:
            if not dry:
                assert p.startswith(rd + "/") and NAME.match(os.path.basename(p)), p
                os.remove(p)
        total += len(drop)
        freed += size
    if total:
        log(f"prune pass {'(dry) ' if dry else ''}done: {total} files, {freed / 1e9:.2f} GB; free {before:.2f} -> {free_gb():.2f} GB")


def free_gb() -> float:
    return shutil.disk_usage(DISK).free / 1e9


# ---------------------------------------------------------------------------------------------------- stops
class PlayWatch:
    """The two stops, fed with (tag, step, value) as Play's tensorboard grows."""

    def __init__(self, entropy_rise: float, lift_bonus: float, lift_by_b: float, frames_per_epoch: int,
                 lift_floor: float = 0.0, nan_after: float = -1.0):
        self.rise, self.lift_bonus, self.lift_by = entropy_rise, lift_bonus, lift_by_b * 1e9
        self.lift_floor, self.nan_after = lift_floor, nan_after  # 0: no floor; < 0: no NaN stop
        self.lift_armed = False  # the 50-epoch mean has reached the floor once
        self.nan_losses, self.nan_first_frame = 0, None
        self.fpe = frames_per_epoch
        self.ent = collections.defaultdict(lambda: collections.deque(maxlen=50))
        self.ent_first = collections.defaultdict(list)
        self.lift = collections.deque(maxlen=50)
        self.lift_pass_frame = None
        self.lift_best = -math.inf
        self.frame = 0
        self.nonfinite = 0

    def feed(self, tag: str, step: int, x: float) -> None:
        if tag in LOSS_TAGS:  # only the NaN stop reads the losses
            if not math.isfinite(x) and self.nan_after >= 0 and step > self.nan_after:
                self.nan_losses += 1
                if self.nan_first_frame is None:
                    self.nan_first_frame = step
            return
        if not math.isfinite(x):
            self.nonfinite += 1
            return
        frame = step  # every tag their rl_games fork writes is indexed by frame (env-steps), checked on both runs' event files
        self.frame = max(self.frame, frame)
        m = ENT_RE.match(tag)
        if m:
            b = int(m.group(1))
            self.ent[b].append(x)
            if len(self.ent_first[b]) < 50:
                self.ent_first[b].append(x)
        elif tag == LIFT_TAG:
            self.lift.append(x)
            if len(self.lift) == 50:
                mean = sum(self.lift) / 50
                self.lift_best = max(self.lift_best, mean)
                if self.lift_floor > 0 and mean >= self.lift_floor:
                    self.lift_armed = True
                if self.lift_pass_frame is None and mean >= self.lift_bonus:
                    self.lift_pass_frame = frame

    def save(self, path: str) -> None:
        b = self.leader()
        state = {"leader_block": b, "leader_first": self.ent_first.get(b, []) if b is not None else [],
                 "lift_pass_frame": self.lift_pass_frame, "lift_best": None if self.lift_best == -math.inf else self.lift_best,
                 "lift_armed": self.lift_armed}
        with open(path, "w") as fh:
            json.dump(state, fh)

    def load(self, path: str) -> None:
        if not os.path.exists(path):
            return
        st = json.load(open(path))
        if st.get("leader_block") is not None and len(st.get("leader_first", [])) == 50:
            self.ent_first[st["leader_block"]] = list(st["leader_first"])
        self.lift_pass_frame = st.get("lift_pass_frame")
        if st.get("lift_best") is not None:
            self.lift_best = st["lift_best"]
        self.lift_armed = bool(st.get("lift_armed", False))

    def leader(self):
        return max(self.ent) if self.ent else None

    def status(self) -> dict:
        b = self.leader()
        st = {"frame_b": round(self.frame / 1e9, 4), "leader_block": b, "nonfinite": self.nonfinite,
              "lift_mean50": round(sum(self.lift) / len(self.lift), 2) if self.lift else None,
              "lift_best": None if self.lift_best == -math.inf else round(self.lift_best, 2),
              "lift_pass_b": None if self.lift_pass_frame is None else round(self.lift_pass_frame / 1e9, 4),
              "lift_armed": self.lift_armed, "nan_losses": self.nan_losses}
        if b is not None and len(self.ent_first[b]) == 50 and self.ent[b]:
            st["leader_start"] = round(sum(self.ent_first[b]) / 50, 3)
            st["leader_now"] = round(sum(self.ent[b]) / len(self.ent[b]), 3)
            st["all_blocks_now"] = {k: round(sum(v) / len(v), 2) for k, v in sorted(self.ent.items())}
        return st

    def verdict(self):
        """None, or the reason to stop (evaluated at a watch)."""
        st = self.status()
        if "leader_start" in st and st["leader_now"] > st["leader_start"] + self.rise:
            return f"entropy: the leader's (block {st['leader_block']}) 50-epoch mean {st['leader_now']} > start {st['leader_start']} + {self.rise} at {st['frame_b']} B env-steps"
        if self.nan_losses:
            return f"NaN losses: {self.nan_losses} non-finite loss values after {self.nan_after / 1e9:.4f} B env-steps, the first at {self.nan_first_frame / 1e9:.4f} B"
        if self.lift_armed and st["lift_mean50"] is not None and st["lift_mean50"] < self.lift_floor:
            return f"lift collapse: the 50-epoch mean lift bonus {st['lift_mean50']} < {self.lift_floor} after reaching it, at {st['frame_b']} B env-steps"
        if self.lift_pass_frame is None and self.frame >= self.lift_by:
            return f"lift: no 50-epoch mean lift bonus >= {self.lift_bonus} by {self.lift_by / 1e9} B env-steps (best {st['lift_best']}, now at {st['frame_b']} B)"
        return None


def _loader(path):
    try:
        from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader as Loader
    except ImportError:
        from tensorboard.backend.event_processing.event_file_loader import EventFileLoader as Loader
    return Loader(path)


def _values(events):
    from tensorboard.util import tensor_util

    for ev in events:
        if not ev.HasField("summary"):
            continue
        for v in ev.summary.value:
            if v.tag != LIFT_TAG and v.tag not in LOSS_TAGS and not ENT_RE.match(v.tag):
                continue
            if v.HasField("simple_value"):
                yield v.tag, int(ev.step), float(v.simple_value)
            elif v.HasField("tensor"):
                yield v.tag, int(ev.step), float(tensor_util.make_ndarray(v.tensor))


def replay(path: str, fpe: int, every: int, args) -> None:
    w = PlayWatch(args.entropy_rise, args.lift_bonus, args.lift_by, fpe, args.lift_floor, args.nan_after)
    next_watch, first = every * fpe, None
    for tag, step, x in _values(_loader(path).Load()):
        w.feed(tag, step, x)
        if w.frame >= next_watch:
            next_watch += every * fpe
            r = w.verdict()
            if r and first is None:
                first = r
                print("REPLAY STOP", r, w.status(), flush=True)
    print("REPLAY END", w.status(), "first stop:", first, flush=True)


# ---------------------------------------------------------------------------------------------------- loop
def chain_log(path: str, msg: str) -> None:
    with open(path, "a") as fh:
        fh.write(f"[tdL] {time.strftime('%m-%d %T')} {msg}\n")


def stop_chain(args, why: str, kill: bool) -> None:
    stop = os.path.join(args.rd, "STOP")
    if not os.path.exists(stop):
        open(stop, "w").close()
    chain_log(args.chain_log, why)
    log(why)
    if kill:
        out = subprocess.run(["pgrep", "-f", r"scripts\.p2p\.(train_sapg|eval_policy).*" + re.escape(args.rd.rstrip("/") + "/")],
                             capture_output=True, text=True).stdout.split()
        for pid in out:
            os.kill(int(pid), signal.SIGTERM)
        chain_log(args.chain_log, f"run_guard: SIGTERM to our training/eval {out}; the chain stops on STOP at its retry gate; relaunch to resume")


def loop(args) -> None:
    w = PlayWatch(args.entropy_rise, args.lift_bonus, args.lift_by, args.frames_per_epoch, args.lift_floor, args.nan_after)
    state = os.path.join(args.rd, "watch_state.json")
    w.load(state)  # a relaunched guard keeps the first start and the pass
    loader, current, watching, last_prune, gone = None, None, True, 0.0, 0
    passed_logged = w.lift_pass_frame is not None
    chain_pat = "^bash " + re.escape(os.path.join(args.wt, "scripts/p2p/td/chain_td_long.sh"))
    log(f"start: rd {args.rd}, disk {DISK}; stops: lift floor {args.lift_floor} once reached, NaN losses after {args.nan_after}; entropy rise {args.entropy_rise}, lift bonus {args.lift_bonus} by {args.lift_by} B; watch every {args.watch_min} min, prune every {args.prune_min} min")
    while True:
        # disk guard
        f = free_gb()
        if f < GUARD_GB:
            prune(args.rd, dry=False)
            f = free_gb()
            if not os.path.exists(os.path.join(args.rd, "STOP")):
                stop_chain(args, f"DISK GUARD: {f:.2f} GB free on ~ (< {GUARD_GB} GB): STOP written by run_guard.py", kill=False)
            if f < KILL_GB:
                stop_chain(args, f"DISK GUARD: {f:.2f} GB free on ~ (< {KILL_GB} GB)", kill=True)
        # pruner
        if time.time() - last_prune >= args.prune_min * 60:
            prune(args.rd, dry=False)
            last_prune = time.time()
        # Play's stops
        if watching:
            if os.path.exists(os.path.join(args.rd, "play", "DONE")):
                watching = False
                log(f"Play DONE: the watch ends; last status {w.status()}")
            else:
                ev = sorted(f for f in os.listdir(os.path.join(args.rd, "play", "0_td", "summaries"))
                            if f.startswith("events.out")) if os.path.isdir(os.path.join(args.rd, "play", "0_td", "summaries")) else []
                if ev and ev[-1] != current:  # a resumed Play writes a new event file: follow the newest
                    if loader is not None:
                        for tag, step, x in _values(loader.Load()):
                            w.feed(tag, step, x)
                    current, loader = ev[-1], _loader(os.path.join(args.rd, "play", "0_td", "summaries", ev[-1]))
                    log(f"watching {current}")
                if loader is not None:
                    for tag, step, x in _values(loader.Load()):
                        w.feed(tag, step, x)
                    st = w.status()
                    w.save(state)
                    log(f"watch {st}")
                    if st["lift_pass_b"] is not None and not passed_logged:
                        chain_log(args.chain_log, f"WATCH PASS: the lift stop passed, a 50-epoch mean lift bonus >= {args.lift_bonus} at {st['lift_pass_b']} B env-steps")
                        passed_logged = True
                    why = w.verdict()
                    if why and not os.path.exists(os.path.join(args.rd, "STOP")):
                        stop_chain(args, f"WATCH STOP: {why}", kill=True)
                        watching = False
        # end with the chain
        alive = subprocess.run(["pgrep", "-f", chain_pat], capture_output=True).returncode == 0
        gone = 0 if alive else gone + 1
        if gone >= 2:
            prune(args.rd, dry=False)
            log("the chain is gone: last pass made, the guard ends")
            return
        time.sleep(args.watch_min * 60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rd", default=os.path.expanduser("~/p2p-leap/runs/lane-td-L2"))
    ap.add_argument("--chain-log", default=os.path.expanduser("~/p2p-leap/logs/td/chain_td_long2.log"))
    ap.add_argument("--wt", default=os.path.expanduser("~/p2p-leap/wt/lane-td-L2"))
    ap.add_argument("--frames-per-epoch", type=int, default=24576)
    ap.add_argument("--entropy-rise", type=float, default=3.0)
    ap.add_argument("--lift-bonus", type=float, default=50.0)
    ap.add_argument("--lift-by", type=float, default=1.0, help="billion env-steps")
    ap.add_argument("--watch-min", type=float, default=10.0)
    ap.add_argument("--prune-min", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--dry-prune", action="store_true")
    ap.add_argument("--replay", default="")
    ap.add_argument("--replay-every", type=int, default=500, help="epochs between simulated watches")
    ap.add_argument("--lift-floor", type=float, default=0.0, help="stop if the lift's 50-epoch mean falls under this after reaching it (0: off)")
    ap.add_argument("--nan-after", type=float, default=-1.0, help="stop on a NaN loss logged after this frame (< 0: off)")
    ap.add_argument("--disk", default="~", help="the disk the guard watches")
    args = ap.parse_args()
    args.rd = args.rd.rstrip("/")
    global DISK
    DISK = os.path.expanduser(args.disk)
    if args.replay:
        replay(args.replay, args.frames_per_epoch, args.replay_every, args)
    elif args.loop:
        loop(args)
    else:
        prune(args.rd, dry=args.dry_prune)


if __name__ == "__main__":
    main()
