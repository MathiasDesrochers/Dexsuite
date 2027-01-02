"""The first real cube: from one pocket of the small test piece to the other, let go 5 mm over the table, and back, as many times as asked. After each
drop the arm's own camera takes a picture from close by, so that the pictures say whether the pocket alone makes the cube sit flat.

    ./edwin --seat 4 --camera --go cube --times 1 --empty        # all of it without a cube, and without pictures of one
    ./edwin --seat 4 --camera --go cube --times 5                # five times there and back

The test piece lies where the sheet has its outline: its pockets are then B3 and C3. Nothing else is on the table. The same picture says if the cube came
along, by its colour: the real fingers can't feel it (``move.play``, ``feel``). Without pictures, they're asked.
"""

from __future__ import annotations

import numpy as np

from edwin_real import boardfind, model, move
from edwin_real.guards import Refused
from edwin_real.look import FOV_V, camera_on_table, stands_still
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


def coloured(rgb, q, place) -> list:
    """The pockets with something coloured where a cube's top would be, in the picture of the arm's own camera at ``q``."""
    C, f, (high, wide), out = camera_on_table(q, place), boardfind.focal(FOV_V, len(rgb)), rgb.shape[:2], []
    is_ = np.isin(boardfind.colours(rgb), (1, 2))
    for p in POCKETS:
        x, y, z = C[:3, :3].T @ (plan.at(p, plan.SIDE) - C[:3, 3])                                # it looks along -z, y is up
        u, v, h = wide / 2 - f * x / z, high / 2 + f * y / z, abs(0.008 * f / z)
        if is_[max(0, int(v - h)):int(v + h) + 1, max(0, int(u - h)):int(u + h) + 1].mean() > 0.5:
            out.append(p)
    return out


def trips(link, place, times: int = 1, cube: bool = True, at: str = POCKETS[0], speed: float = 1.0, shoot=None, say=print) -> dict:
    """``times`` there and back. ``shoot``: f(what it shows) -> (where the picture is kept, the picture), None for what there isn't. Gives back {"ok",
    "drops", "pictures", "at": the pocket the cube is in (None: nobody knows), "said"}."""
    if not place.measured:
        raise Refused("nobody has measured where this arm stands: touch its marks first (touch)")
    if at not in POCKETS:
        raise Refused(f"the test piece's pockets are {' and '.join(POCKETS)}, not {at}")
    who, other = NAME.get(place.arm, "the cube"), {POCKETS[0]: POCKETS[1], POCKETS[1]: POCKETS[0]}
    look = close_look(place.arm)
    move.go_home(link, place.arm, speed)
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
        link.gripper(1.0)
        pl.hold(None)
        pl.look_at(dict(zip(NAME.values(), [out["at"]] if out["at"] else POCKETS)) if cube else {})         # nobody knows where: in both
        w, why = pl.connect(link.read().q, q, plan.A.GRIP_CLOSED)
        if w is None:
            raise Refused(f"{what}: {why}")
        with move.near_the_table(link, place, float(link.guards.lowest(np.array(w))[0].min()) + place.pos[2]):
            link.follow(Path(np.arange(len(w)) * 1e-3, np.array(w), what, {"no_times": True}), speed)
        link.gripper(0.0)                                            # closed fingers hide the pockets

    def picture(what) -> list | None:
        """The pockets with something coloured in them. None: no picture."""
        if shoot is None:
            return None
        stands_still(link)
        path, rgb = shoot(what)
        out["pictures"].append(path)
        return None if rgb is None else coloured(rgb, link.read().q, place)

    def came_along(k, to) -> dict:
        seen, start = picture(f"{k + 1:02d}_{to}"), out["at"]
        if seen == [to]:
            return {}
        if seen == [start]:
            return {"ok": False, "reason": f"the picture shows the cube still in {start}", "at": start}
        why = "there's no picture" if seen is None else f"the picture shows {'something coloured in both pockets' if seen else 'no coloured cube in either pocket'}"
        return {"ok": False, "reason": f"{why}: look at it, it may be in {start}, in {to} or between them", "at": None, "near": to}

    go_to(look, "to where it sees the test piece from")
    seen = picture("before")
    if cube and seen is not None and seen != [at]:
        out.update(ok=False, at=None, said=f"the picture doesn't show one orange or blue cube in {at} and nothing in {other[at]}. Nothing was taken")
    for k in range(2 * times if out["ok"] else 0):
        to, tries = other[out["at"]], 0
        while True:
            w = pl.way(who, to, {who: out["at"]}, link.read().q)
            r = move.play(link, w, place, speed, cube, pl, {}, say, feel=shoot is None)
            if r["ok"] and cube and shoot is not None:
                r |= came_along(k, to)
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
        say(f"{out['drops']} of {2 * times}: in {to}")
    go_to(move.table_home(place.arm), "back to where it waits")
    return out
