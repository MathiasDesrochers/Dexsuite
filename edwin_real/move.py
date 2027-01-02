"""A cube goes from one pocket to another, for real.

    pl = planner(link, place)                               # fourarms/plan.py's, with this arm and the others where they really stand
    way = pl.way("blue1", "B3", {"blue1": "4-1", ...})      # the whole move, worked out before anything moves
    play(link, way, place, speed=3)                         # {"ok", "reason", "cube", ...}

``plan.py`` finds the way in its own model; every leg of it is then checked by ``guards.py``, which shares no code with it, before the first one
moves. Played leg by leg: to the cube, close, carry, let go, back to where the arm waits, open. That's where its camera sees the board from, so a
picture needs no move.

The fingers say whether the cube is there. They stop on it when they close; if they close further on the way, it has slipped: the arm stops and says
over which pocket that was. Where it lets go they must really open. A real gripper can't always tell: then nobody asks it (``feel``), and a photo says.
"""

from __future__ import annotations

import contextlib
import math
import time

import numpy as np

from edwin_real import model
from edwin_real.driver import Slipped
from edwin_real.guards import Refused
from edwin_real.paths import Path
from edwin_real.place import Place
from fourarms import plan
from fourarms.board import POCKETS

DEG = model.DEG
NEAR = 0.005               # m: the table's margin during a measured move
SQUEEZE = 0.010            # m: the fingers are asked to close this much past the cube's width, no more
WIDTH_OFF = 0.006          # m: what the fingers stop on may be this much wider or narrower than a cube
SHUT = 0.005               # m: closed fingers that stop wider than this hold something
OVER = 0.012               # m: a cube that slips this near the middle of its pocket, the hand still going up, has fallen back in


def table_home(arm: int) -> np.ndarray:
    """Where this arm waits (rad): over the board, where its camera sees all of it."""
    return plan.pose("look", arm)


def go_home(link, arm: int, speed: float = 1.0):
    """To where it waits, then its fingers open. From up there nothing may fall: if they hold something, they don't."""
    from edwin_real import way

    o = link.guards.others
    if o is not None and (no := o.gripper(table_home(arm), 1.0, 0.0)):
        raise Refused(f"it can't wait over the board now: {'; '.join(no)}")
    way.go(link, table_home(arm), speed, "to where it waits")
    if link.go and OPEN < link.read().grip < CLOSED:
        empty(link)
    link.gripper(0.0)


def fold(arm, speed: float = 1.0, kinova: bool = False) -> list:
    """Folded, the pose to switch it off from. With its camera on, the base and the hand stay turned as they are where it waits, so its
    cable doesn't go round. ``kinova``, or no camera: Kinova's own Retract."""
    from edwin_real import way

    if kinova or not arm.guards.camera:
        return way.go(arm, arm.named_pose("Retract"), speed, "to Retract")
    if (past := np.abs(arm.read().q) > model.LIMIT).any():
        arm.say(f"it lies folded already, joint {int(np.argmax(past)) + 1} past its limit: nothing to do")
        return []
    try:
        return way.go(arm, np.r_[arm.read().q[0], model.FOLD[1:]], speed, "folded, the camera's cable as it is")
    except Refused as e:
        raise Refused(f"{e}. From where it waits it folds without turning its camera: home first. Or retract --kinova: the camera and its cable go round") from e


def go_aside(link, arm: int, speed: float = 1.0):
    """Behind its base, its fingers closed: room over the table for somebody's hands."""
    from edwin_real import way

    shut(link)
    way.go(link, plan.pose("aside", arm), speed, "out of the way, behind its base")


def to_wait_shut(link, arm: int, speed: float = 1.0):
    """To where it waits, its fingers closed: from there it touches its marks, while the others wait too."""
    from edwin_real import way

    shut(link)
    way.go(link, table_home(arm), speed, "to where it waits")


def shut(link):
    """Its fingers closed, if they aren't."""
    if link.read().grip < CLOSED:
        empty(link)


def empty(link):
    """Closes the fingers, if there's nothing between them."""
    if link.gripper(1.0).get("holds"):
        raise Refused("there's something between its fingers, it stays where it is. Take it in your hand, then: grip open")


def planner(link, place: Place, grid: bool = True, wait=None) -> plan.Planner:
    """``plan.Planner`` for this connected arm where it stands, around the others where they are now, as far from each as the guards want.
    ``wait``: where its moves end, if not where it waits."""
    o = link.guards.others
    arms = o.arms if o else {}
    bases = {place.arm: (place.pos, place.yaw), **{k: (s.where[1], s.where[2]) for k, s in arms.items()}}
    standing = {k: plan.Standing(s.q, o.keep(k), plan.A.GRIP_OPEN + s.grip * (plan.A.GRIP_CLOSED - plan.A.GRIP_OPEN), s.tilt) for k, s in arms.items()}
    own = plan.Planner(place.arm, bases, standing, wait, grid)
    floor = place.floor()

    def low(q):
        """The guards take the fingers as wide as they go: in a leaning hand they come lower than the ones that hold a cube."""
        g, was = link.guards, link.guards.floor
        g.floor = floor
        try:
            return "the hand - the table" if g.lowest(q)[0][0] < NEAR + 0.001 else ""
        finally:
            g.floor = was

    own.more_no = low
    return own


@contextlib.contextmanager
def near_the_table(link, place: Place, needed: float):
    """The guards with this arm's own table, and its margin brought down for one move, if the table was measured."""
    g = link.guards
    old = (g.floor, g.margin)
    g.floor = place.floor()
    if needed < g.margin:
        if not place.measured:
            g.floor = old[0]
            raise Refused("this goes near the table, and nobody has measured where the table is: touch the marks first")
        g.margin = NEAR
    try:
        yield
    finally:
        g.floor, g.margin = old


def prepare(link, way: plan.Way, speed: float = 1.0, now=None) -> tuple:
    """Every leg, checked before the first one moves: ([(Path, its real times, the fingers after it or None)], lowest point (m)). Raises
    ``Refused``. Call inside ``near_the_table``."""
    out, low, at, grip = [], np.inf, now, plan.ratio(way.fingers)
    for leg in way.legs:
        p = Path(leg.t, leg.q, leg.name)
        fine, _ = link.prepare(p, speed, at, grip)
        low = min(low, float(link.guards.lowest(fine.q)[0].min()))
        at, then = fine.q[-1], None if leg.then is None else plan.ratio(leg.then)
        if then is not None and link.guards.others is not None and (no := link.guards.others.gripper(at, grip, then)):
            raise Refused(f"{leg.name}, then its fingers: {'; '.join(no)}")
        out.append((p, fine, then))
        grip = grip if then is None else then
    return out, low


def hand_at(place: Place, q) -> np.ndarray:
    """Where the gripper's middle is over the board (mm)."""
    return 1000 * place.to_table(model.hand_point(np.asarray(q, float)))


def nearest(xy) -> tuple:
    """(the pocket nearest to that point of the board, how far (mm))."""
    k = min(POCKETS, key=lambda p: math.dist(POCKETS[p], xy[:2]))
    return k, math.dist(POCKETS[k], xy[:2])


def play(link, way: plan.Way, place: Place, speed: float = 1.0, cube: bool = True, pl: plan.Planner | None = None, others: dict | None = None,
         say=print, feel: bool = True) -> dict:
    """Plays a move. Refused (nothing sent) if it doesn't start where the arm is or a guard says no to any part of it. ``cube`` False: all of it
    with nothing in the fingers. Gives back {"ok", "reason", "moved", "at": the pocket the cube is in now (None: not in one for sure), ...}.

    The fingers close on nothing: they open and the arm goes back. The cube slips out on the way: the arm stops, goes up and back (``pl``: the
    planner, ``others``: {cube: pocket} of the rest), and ``at`` is its pocket again if it fell right over it, else None and ``near`` says where.

    ``feel`` False: a cube is carried, and nobody asks the fingers if it's there. A way without the tap (``touch`` False) ends with the fingers opening where
    the arm waits."""
    side, t0, g = plan.SIDE, time.time(), plan.ratio(way.fingers)
    held = cube and feel
    now = link.read()
    with near_the_table(link, place, 0.0):
        todo, low = prepare(link, way, speed, now.q)
        seconds = sum(f.seconds for _, f, _ in todo)
        out = {"ok": True, "reason": "done", "moved": False, "cube": way.cube, "at": way.start, "planned_s": round(seconds, 1), "lowest_mm": round(1000 * low, 1)}
        say(f"arm {way.arm}: {way.cube if cube else 'no cube,'} from {way.start} to {way.end}: checked whole, {len(todo)} parts, {seconds:.0f} s of motion, never lower than {1000 * low:.0f} mm")
        if not link.go:
            return dict(out, reason="checked, NOT sent (no --go)")

        def done(**kw):
            return dict(out, moved=True, s=round(time.time() - t0, 1), **kw)

        def leg(k, **kw):
            p = todo[k][0]
            link.follow(Path(p.t, p.q, p.name), speed, p.name, **kw)

        link.gripper(g)
        leg(0)
        got = link.gripper(model.grip_for(side - SQUEEZE))
        if held:
            wrong = "" if got["holds"] else "the fingers closed on nothing"
            if not wrong and abs(got["mm"] / 1000 - side) > WIDTH_OFF:
                wrong = f"the fingers stopped at {got['mm']:.0f} mm, and a cube is {1000 * side:.0f}"
            if wrong:
                link.gripper(g)
                p = todo[0][0]
                link.follow(Path(p.t[-1] - p.t[::-1], p.q[::-1], "back the way it came"), speed)
                link.gripper(0.0)
                return done(ok=False, reason=f"{wrong} at {way.start}; they opened and the arm went back")
        try:
            leg(1, holds=side - WIDTH_OFF if held else None)
            if held and model.width_for(link.read().grip) < side - WIDTH_OFF:
                raise Slipped(link.read().q)
        except Slipped as e:
            xy = hand_at(place, e.q)
            k, off = nearest(xy)
            back = k == way.start and off < 1000 * OVER
            why = f"{way.cube} slipped out of arm {way.arm}'s fingers over {k}" + (": it fell back into its pocket" if back else f", {off:.0f} mm from its middle")
            say(why)
            home(link, pl, place, {way.cube: k, **(others or {})}, speed)
            return done(ok=False, reason=why, at=way.start if back else None, near=k)
        got = link.gripper(todo[1][2])
        if got["at"] > todo[1][2] + 0.03:
            return done(ok=False, reason=f"arm {way.arm}'s fingers didn't open over {way.end}: they stopped at {got['mm']:.0f} mm", at=None, near=way.end, holding=True)
        leg(2)
        if len(todo) == 3:                                       # no tap on the cube: it's back where it waits
            link.gripper(todo[2][2])
            return done(ok=True, at=way.end, end_q=np.round(link.read().q, 4).tolist())
        got = link.gripper(1.0)
        if held and got["mm"] > 1000 * SHUT:
            return done(ok=False, reason=f"{way.cube} came up again between arm {way.arm}'s fingers over {way.end}", at=None, near=way.end, holding=True)
        for k in range(3, len(todo)):
            leg(k)
        link.gripper(todo[-1][2])
        return done(ok=True, at=way.end, end_q=np.round(link.read().q, 4).tolist())


def home(link, pl: plan.Planner | None, place: Place, cubes: dict, speed: float):
    """From anywhere over the board: straight up, then back to where its moves end, the fingers closed until it's there. ``cubes``: what stands there,
    one that fell counted where it may be."""
    if pl is None:
        raise Refused("the arm stays where it is: no planner to bring it back")
    pl.hold(None)
    pl.look_at(cubes)
    q = link.read().q
    p, R = pl.fk(q)
    way, up = [q], q
    pl.look_at({})                                                    # the fallen cube may touch the fingers: up is away from all of them
    for high in (0.14, 0.10, 0.06, 0.03):
        w, _ = pl.line(q, p + [0, 0, high], R, plan.A.GRIP_CLOSED)
        if w is not None:
            way, up = w, w[-1]
            break
    with near_the_table(link, place, 0.0):
        if len(way) > 1:
            link.follow(Path(np.arange(len(way)) * 1e-3, np.array(way), "straight up", {"no_times": True}), speed)
        link.gripper(1.0)
        pl.look_at(cubes)
        w, why = pl.connect(link.read().q, pl.wait, plan.A.GRIP_CLOSED)
        if w is None:
            raise Refused(f"no way back found: {why}")
        link.follow(Path(np.arange(len(w)) * 1e-3, np.array(w), "back to where it waits", {"no_times": True}), speed)
    link.gripper(0.0)


AT_HOME = 1.0 * DEG
OPEN, CLOSED = 0.05, 0.95  # Kinova's ratio: fingers that are as good as open, or closed


def away(arm: int, link) -> str:
    """Why this arm isn't waiting as it should, or ''."""
    s = link.read()
    off = float(np.abs((s.q - table_home(arm) + np.pi) % (2 * np.pi) - np.pi).max())
    if s.faults:
        return f"arm {arm} is in fault ({', '.join(s.faults)})"
    if not s.still:
        return f"arm {arm} is moving"
    if off > AT_HOME:
        return f"arm {arm} isn't where it waits ({off / DEG:.0f} deg off)"
    if s.grip > OPEN:
        return f"arm {arm} waits with its fingers closed"
    return ""
