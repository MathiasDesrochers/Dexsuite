"""The first real cube: from one pocket of the small test piece to the other, let go 5 mm over the table, touched with closed fingers, and back, as
many times as asked. After each drop the arm's own camera takes a picture from close by, so that the pictures say whether the cube sits flat.

    ./edwin --seat 4 --camera --go cube --times 1 --empty        # all of it without a cube, and without pictures of one
    ./edwin --seat 4 --camera --go cube --times 5                # five times there and back

The test piece lies where the sheet has its outline: its pockets are then B3 and C3. Nothing else is on the table.
"""

from __future__ import annotations

import numpy as np

from edwin_real import model, move, way
from edwin_real.guards import Refused
from edwin_real.look import stands_still
from edwin_real.paths import Path
from edwin_real.sheet import TEST
from fourarms import plan

POCKETS = TEST["cells"]
NAME = {2: "orange1", 3: "orange6", 4: "blue1"}


def close_look(arm: int) -> np.ndarray:
    """Where this arm looks at the test piece from: its camera 25 cm over it, straight down, its fingers open."""
    if str(arm) not in plan.POSES["close"]:
        raise Refused(f"arm {arm} doesn't move cubes")
    return plan.pose("close", arm)


def trips(link, place, times: int = 1, cube: bool = True, at: str = POCKETS[0], speed: float = 1.0, shoot=None, say=print) -> dict:
    """``times`` there and back. ``shoot``: f(what it shows) -> where the picture is kept. Gives back {"ok", "drops", "pictures", "at", "said"}."""
    if not place.measured:
        raise Refused("nobody has measured where this arm stands: touch its marks first (touch)")
    if at not in POCKETS:
        raise Refused(f"the test piece's pockets are {' and '.join(POCKETS)}, not {at}")
    who, other = NAME.get(place.arm, "the cube"), {POCKETS[0]: POCKETS[1], POCKETS[1]: POCKETS[0]}
    look = close_look(place.arm)
    way.go(link, move.table_home(place.arm), speed, "to where it waits")
    if not link.go:                                                  # from where it waits: that's where it would be
        pl = move.planner(link, place)
        for a, b in ((at, other[at]), (other[at], at)):
            w = pl.way(who, b, {who: a})
            with move.near_the_table(link, place, 0.0):
                legs, low = move.prepare(link, w, speed, pl.wait)
            say(f"{a} to {b}: it can be done, {sum(f.seconds for _, f, _ in legs):.0f} s of motion, never lower than {1000 * low:.0f} mm. NOT sent (no --go)")
        return {"ok": True, "drops": 0, "pictures": [], "at": at, "said": "checked, NOT sent (no --go)"}
    pl = move.planner(link, place, wait=look)
    out = {"ok": True, "drops": 0, "pictures": [], "at": at, "said": "done"}

    def go_to(q, what):
        pl.hold(None)
        pl.look_at({who: out["at"]} if cube else {})
        w, why = pl.connect(link.read().q, q, plan.A.GRIP_CLOSED)
        if w is None:
            raise Refused(f"{what}: {why}")
        with move.near_the_table(link, place, float(link.guards.lowest(np.array(w))[0].min()) + place.pos[2]):
            link.follow(Path(np.arange(len(w)) * 1e-3, np.array(w), what, {"no_times": True}), speed)

    def picture(what):
        if shoot is None:
            return
        link.gripper(0.0)                                            # the fingers hide the pockets when they're closed
        stands_still(link)
        out["pictures"].append(shoot(what))
        link.gripper(1.0)

    go_to(look, "to where it sees the test piece from")
    picture("before")
    try:
        for k in range(2 * times):
            to, tries = other[out["at"]], 0
            while True:
                w = pl.way(who, to, {who: out["at"]}, link.read().q)
                r = move.play(link, w, place, speed, cube, pl, {}, say)
                if r["ok"] or r["at"] is None or tries:
                    break
                tries = 1
                say(f"{r['reason']}. Once more")
            if not r["ok"]:
                out.update(ok=False, said=r["reason"], at=r["at"])
                if r.get("holding"):
                    return out
                break
            out.update(at=to, drops=out["drops"] + 1)
            picture(f"{k + 1:02d}_{to}")
            say(f"{out['drops']} of {2 * times}: in {to}")
    finally:
        if not link.read().faults and not out.get("holding"):
            pl.hold(None)
    if out["at"] is None:                                            # it lies somewhere: the planner takes it where it was last
        out["at"] = r["near"]
    go_to(move.table_home(place.arm), "back to where it waits")
    return out
