"""Does the Gen3 lite's planner see every touch? Random poses near random pieces and the scene's fixed parts, its answer
beside MuJoCo's exact distance for every pair of shapes.

    python -m edwin_sim.gen3_truth [--poses 1500] [--seed 0]

Written after the planner was found blind to the piece in its hand (28 Dec 2026: a body built with its contacts off never
gets any, and pieces were resized after MuJoCo had fixed the boxes its first filter compares).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from edwin_sim import gen3lite as G
from edwin_sim.gen3lite_plan import MARGIN, Solid
from edwin_sim.plancheck_gen3 import PaperTable

BLUR = 5e-4         # m: closer to the limit than this, the two ways of measuring may disagree


def check(scene="connect4", poses=1500, seed=0) -> dict:
    import mujoco

    t = PaperTable(scene)
    pl = t.planner(1)
    rng = np.random.default_rng(seed)
    kinds = [f"{a}-{b}" for a in ("arm", "held") for b in ("piece", "fixed", "table", "other arm")] + ["held-own arm"]
    real, missed, wrong, n, worst = dict.fromkeys(kinds, 0), dict.fromkeys(kinds, 0), 0, 0, []
    ft = np.zeros(6)
    while n < poses:
        # half the poses about the middle (the rack, pieces), half low and wide (the table, the other arms)
        p = (np.r_[rng.uniform(-.2, .2), rng.uniform(-.15, .15), rng.uniform(.16, .42)] if n % 2 else
             np.r_[rng.uniform(-.34, .34), rng.uniform(-.25, .05), rng.uniform(.13, .30)])
        sols = pl.solutions(p, G.hand_down(rng.uniform(-3, 3)))
        if not sols:
            continue
        q = np.clip(sols[0] + rng.uniform(-.2, .2, 6), pl.lo, pl.hi)
        n += 1
        hp, hR = pl.fk(q)
        held = (Solid("cylinder", (.036, .018), np.array([0, 0, .148]), np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]]))
                if rng.random() < .4 else Solid("box", (.04, .04, .04), np.array([0, 0, .148])))
        pcs = {}
        for k in range(8):
            c = hp + hR[:, 2] * .15 + rng.uniform(-.09, .09, 3)
            size = (.075, .025, .015) if rng.random() < .3 else (.04, .04, .04)
            s = ("cylinder", (.036, .018)) if rng.random() < .3 else ("box", size)
            pcs[f"p{k}"] = Solid(*s, c, G.rotz(rng.uniform(0, 6)))
        pl.set_pieces(pcs)
        pl.hold(held)
        said = set(pl.hits(q, .2))
        m, d = pl.m, pl.d
        near = {}
        A = [g for g, w in pl.what.items() if w in ("me", "held") and m.geom_contype[g] and pl.link[g] != "base_link"]
        B = [g for g, w in pl.what.items() if w not in ("held",) and m.geom_contype[g] and d.geom_xpos[g][2] > -1]
        for g1 in A:
            for g2 in B:
                w1, w2 = pl.what[g1], pl.what[g2]
                if w2 == "me" and (w1 == "me" or pl.link[g2] in G.HAND_BODIES + ("the camera",)):
                    continue            # the arm against itself: gen3_check; the hand that holds the piece
                if m.geom_type[g2] != 0 and np.linalg.norm(d.geom_xpos[g1] - d.geom_xpos[g2]) > .5 and w2 != "table":
                    continue
                dist = mujoco.mj_geomDistance(m, d, g1, g2, .05, ft)
                need = (MARGIN["self"] if w2 == "me" else MARGIN[w2] if w1 == "me" else MARGIN["held-table"] if w2 == "table"
                        else MARGIN["arm"] if w2 == "arm" else MARGIN["held"])
                kind = f"{'arm' if w1 == 'me' else 'held'}-{ {'arm': 'other arm', 'me': 'own arm'}.get(w2, w2)}"
                s = f"{pl.link[g1]} - {pl.link[g2]}"
                if s not in near or dist - need < near[s][0]:
                    near[s] = (dist - need, kind)
        for s, (room, kind) in near.items():
            if room < -BLUR:
                real[kind] += 1
                if s not in said:
                    missed[kind] += 1
                    worst.append([s, round(1000 * room, 2)])
            elif room > BLUR and s in said:
                wrong += 1
    return {"scene": scene, "poses": n, "real_touches": real, "missed": missed, "said_but_not_real": wrong,
            "missed_ones": sorted(worst, key=lambda x: x[1])[:20]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="connect4")
    ap.add_argument("--poses", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(check(a.scene, a.poses, a.seed), indent=1))


if __name__ == "__main__":
    main()
