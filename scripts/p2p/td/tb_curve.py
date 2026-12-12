"""Lane TD: a run's tensorboard scalars as means per env-step bin, streamed (a long run's event file is too big to load).

Usage: python -m scripts.p2p.td.tb_curve <events file or summaries dir> --frames-per-epoch 24576 --out <json> [--bin 0.05]

Every scalar tag is read in one pass. rl_games and their observers log some tags against the frame (env-steps) and some
against the epoch: a tag whose largest step is below 10 x the run's epoch count is taken as epoch-indexed and converted
with --frames-per-epoch (num_envs x horizon). Each tag gets, per bin of --bin billion env-steps: the mean and the count.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict


def _events(path):
    try:
        from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader as Loader
    except ImportError:  # older tensorboard: EventFileLoader doesn't migrate
        from tensorboard.backend.event_processing.event_file_loader import EventFileLoader as Loader
    from tensorboard.util import tensor_util

    for ev in Loader(path).Load():
        if not ev.HasField("summary"):
            continue
        for v in ev.summary.value:
            if v.HasField("simple_value"):
                x = float(v.simple_value)
            elif v.HasField("tensor"):
                try:
                    x = float(tensor_util.make_ndarray(v.tensor))
                except (TypeError, ValueError):
                    continue
            else:
                continue
            yield v.tag, int(ev.step), x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--frames-per-epoch", type=int, required=True)
    ap.add_argument("--bin", type=float, default=0.05, help="bin width, billion env-steps")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.path, "events.out.tfevents.*"))) if os.path.isdir(args.path) else [args.path]
    sums = defaultdict(lambda: defaultdict(lambda: [0.0, 0, 0]))  # tag -> step-bin key -> [sum, n, nonfinite]
    maxstep = defaultdict(int)
    n_ev = 0
    # binned on the fly (a cell per tag and per key): steps above 1e7 can only be frames, binned per million; smaller
    # steps (every epoch-indexed tag, and a frame-indexed tag's first 1e7 frames) per 100 steps; re-binned at the end.
    for f in files:
        for tag, step, x in _events(f):
            n_ev += 1
            maxstep[tag] = max(maxstep[tag], step)
            key = step // 1_000_000 if step > 10_000_000 else step // 100
            cell = sums[tag][(step > 10_000_000, key)]
            if math.isfinite(x):
                cell[0] += x
                cell[1] += 1
            else:
                cell[2] += 1
    run_epochs = max((s for t, s in maxstep.items() if s <= 10_000_000), default=0)
    width = args.bin * 1e9
    out = {"files": files, "events": n_ev, "frames_per_epoch": args.frames_per_epoch, "bin_billion": args.bin, "tags": {}}
    for tag, cells in sums.items():
        bins = defaultdict(lambda: [0.0, 0, 0])
        epoch_axis = maxstep[tag] <= 10_000_000
        for (big, key), (s, n, bad) in cells.items():
            if big:
                frames = key * 1_000_000 + 500_000
            else:
                frames = (key * 100 + 50) * (args.frames_per_epoch if epoch_axis else 1)
            b = int(frames // width)
            bins[b][0] += s
            bins[b][1] += n
            bins[b][2] += bad
        axis = "frames" if maxstep[tag] > 10_000_000 else "epochs"
        out["tags"][tag] = {"axis": axis, "max_step": maxstep[tag],
                            "bins": [[round((b + 0.5) * args.bin, 4), (s / n) if n else None, n, bad]
                                     for b, (s, n, bad) in sorted(bins.items())]}
    out["run_epochs_seen"] = run_epochs
    with open(args.out, "w") as fh:
        json.dump(out, fh)
    print(f"TB_CURVE {n_ev} events, {len(out['tags'])} tags -> {args.out}", flush=True)
    for tag in sorted(out["tags"]):
        print("TAG", tag, out["tags"][tag]["axis"], out["tags"][tag]["max_step"], flush=True)


if __name__ == "__main__":
    main()
