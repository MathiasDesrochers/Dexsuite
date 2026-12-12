"""Print a compact table from tb_curve.py's JSON: chosen tags at the bins nearest chosen env-steps (billions)."""
import json
import sys

TAGS = [
    ("lift bonus /ep", "episode_cumulative/lift_bonus_rew"),
    ("lifting /ep", "episode_cumulative/lifting_rew"),
    ("approach /ep", "episode_cumulative/fingertip_delta_rew"),
    ("keypoint /ep", "episode_cumulative/keypoint_rew"),
    ("goal bonus /ep", "episode_cumulative/bonus_rew"),
    ("fall pen /ep", "episode_cumulative/fall_penalty"),
    ("total /ep", "episode_cumulative/total_reward"),
    ("off table %", "episode_final/done_fall"),
    ("timeout %", "episode_final/done_timeout"),
    ("hand far %", "episode_final/done_hand_far"),
    ("goals /ep", "episode_final/successes"),
    ("entropy", "losses/entropy"),
    ("entropy leader blk0", "intr_rewards/entropy_block_0"),
    ("kl", "info/kl"),
    ("lr", "info/last_lr"),
    ("bounds loss", "losses/bounds_loss"),
    ("tolerance m", "current_success_tolerance"),
]
PCT = {"episode_final/done_fall", "episode_final/done_timeout", "episode_final/done_hand_far"}


def main(path, targets):
    d = json.load(open(path))
    tags = d["tags"]
    first = next(iter(tags.values()))["bins"]
    centers = [b[0] for b in first]
    cols = []
    for t in targets:
        c = min(centers, key=lambda x: abs(x - t)) if t >= 0 else centers[-1]
        cols.append(c)
    print(f"{path}: {d['events']} events, bins of {d['bin_billion']} B env-steps; columns = bin centres (B)")
    print(f"{'':22s}" + "".join(f"{c:>9.3f}" for c in cols))
    for label, tag in TAGS:
        if tag not in tags:
            continue
        m = {b[0]: b for b in tags[tag]["bins"]}
        cells = []
        for c in cols:
            b = m.get(c)
            if not b or b[1] is None:
                cells.append(f"{'-':>9s}")
                continue
            v = b[1] * (100 if tag in PCT else 1)
            cells.append(f"{v:>9.4g}")
        bad = sum(b[3] for b in tags[tag]["bins"])
        print(f"{label:22s}" + "".join(cells) + (f"   ({bad} non-finite)" if bad else ""))


if __name__ == "__main__":
    main(sys.argv[1], [float(x) for x in sys.argv[2].split(",")])
