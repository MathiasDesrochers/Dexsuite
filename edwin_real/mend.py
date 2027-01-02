"""After a move that broke off (Ctrl+C, this program killed, a cable out): the next ``turn`` or ``reset`` finds out by itself how things are.

**A note** lies in the home folder while an arm moves a cube (``under_way``), and for that long where the arm was last seen doesn't count: if this
program dies and the arm falls silent, every command knows that nobody knows where it stands, and moves nothing near it.

**An arm that answers** but doesn't wait (``stopped``): folded or behind its base it's out of the way and stays there. Else it was stopped in the middle
of something: ``bring_back`` looks at its fault and at how far its fingers are closed, lets a cube they may hold go, in its pocket if it's down in
one, and brings the arm straight up and back to where it waits, every pocket counted as full. Each step is said first and waits for somebody's Enter.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time

import numpy as np

from edwin_real import home_folder, model, move, others
from edwin_real.driver import ArmError
from edwin_real.guards import Refused
from fourarms import plan
from fourarms.board import POCKETS

DEG = model.DEG
FOLDED = 15.0 * DEG        # no joint farther than that from Kinova's Retract, or from behind its base: it's there
SUNK = np.array([0.0, 20.5, 160.5, 81.0, 35.0, 65.5]) * DEG        # two real arms that lost their power where they wait (2 Jan 2027): the elbow past its limit
BY_EYE = 24.0 * DEG        # an arm turned on its base by hand: that far from where it stops, for a person's eye
IN_ITS_POCKET = 0.006      # m: a cube held no higher than that over the table is still between its pocket's walls: let go, it stays there
NEAR_ITS_MIDDLE = 4.0      # mm: and this near the pocket's middle
LEFT_BY_CTRL_C = "emergency stop"
TELL = False               # do the real fingers feel a cube? On 1 Jan 2027, closed on one, they got to the 25 mm they were asked for, as around nothing


# ---- the note ----------------------------------------------------------------------------------------------------------
def _file() -> str:
    return os.path.join(home_folder(), "moving.json")


def noted() -> dict | None:
    """{"arm", "cube", "from", "to", "when"} of a move that never came to its end, or None."""
    try:
        with open(_file(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def in_words(n: dict, who: str = "") -> str:
    return f"{who or 'arm ' + str(n['arm'])} was bringing {n['cube']} from {n['from']} to {n['to']} ({n['when']})"


def _forget(serial: str):
    """Where this arm was last seen doesn't count any more: it's moving."""
    with others._LOCK:
        d = others.last_seen()
        if d.pop(serial, None) is not None:
            with open(others._file() + ".new", "w") as f:
                json.dump(d, f, indent=1)
            os.replace(others._file() + ".new", others._file())


def _done():
    with contextlib.suppress(OSError):
        os.remove(_file())


@contextlib.contextmanager
def under_way(link, arm: int, cube: str, start: str, end: str):
    """Around a move of a real arm. The note goes once the arm waits again; where it is is known again as soon as it answers."""
    os.makedirs(home_folder(), exist_ok=True)
    with open(_file() + ".new", "w", encoding="utf-8") as f:
        json.dump({"arm": arm, "cube": cube, "from": start, "to": end, "when": time.strftime("%Y-%m-%d %H:%M")}, f)
    os.replace(_file() + ".new", _file())
    _forget(link.serial)
    try:
        yield
    finally:
        with contextlib.suppress(ArmError):
            others.saw(link.serial, link.read())
            if not move.away(arm, link):
                _done()


def still_lost(serial: dict, plug: dict):
    """``serial``: {arm: its number}, ``plug``: those that answer. Raises ``Refused`` if an arm was on its way when it was last heard, and is silent."""
    n = noted()
    if n and serial.get(n["arm"]) not in plug:
        raise Refused(f"arm {n['arm']} doesn't answer, and when it was last heard {in_words(n, 'it')}: nobody knows where it stands, so no arm moves. Is its cable in, "
                      f"its light green? ./edwin doctor says what's there. Then the same line again. If it has to stay off: fold it by hand, then ./edwin reset "
                      f"--folded {n['arm']}")


def sunk(q) -> np.ndarray:
    """How an arm lies once its power is gone: folded onto itself, its base and its hand turned as they were in the pose ``q``. Kinova's own fold has the hand on the
    other side."""
    q = np.asarray(q, float)
    how = SUNK if abs(q[3] - SUNK[3]) < abs(q[3] - model.RETRACT[3]) else model.RETRACT
    return np.r_[q[0], how[1:]]


def folded_by_hand(arm: int, away: bool = False):
    """This arm has no power and lies folded, or somebody folded it by hand: that's where it is from now on. ``away``: and turned on its base by hand until its hand
    points away from the grid. Folded as it comes, its hand is beside a corner mark of the next arm. By eye is enough: the others keep 100 mm from an arm
    that doesn't answer. Short of where its base stops: sunk, its elbow lies past its limit, and with a second joint past its own it can't come out by itself."""
    from types import SimpleNamespace

    from edwin_real import place, seats

    serial = seats.serial_at("gen3_lite", arm)
    if serial is None:
        raise Refused(f"no arm has seat {arm}")
    was = others.last_seen().get(serial, {})
    q = sunk(np.radians(was["q_deg"])) if was else np.array(model.RETRACT)
    if away:
        (x, y, _), yaw = place.told(arm)
        hand = model.hand_point(q)
        q[0] += math.atan2(y, x) - yaw - math.atan2(hand[1], hand[0])
        far = model.LIMIT[0] - BY_EYE
        q[0] = np.clip((q[0] + np.pi) % (2 * np.pi) - np.pi, -far, far)
    others.saw(serial, SimpleNamespace(q=q, grip=was.get("grip", 1.0)), time.strftime("%Y-%m-%d %H:%M, folded by hand") + (", its hand away from the grid" if away else ""))
    n = noted()
    if n and n["arm"] == arm:
        _done()


# ---- an arm that isn't where it waits --------------------------------------------------------------------------------------
def _near(q, pose) -> bool:
    return float(np.abs((np.asarray(q) - pose + np.pi) % (2 * np.pi) - np.pi).max()) < FOLDED


def _folded(q) -> bool:
    """Kinova's Retract, or our own fold with joint 1 anywhere: as it was brought there, or sunk as far as it goes without power."""
    q = np.asarray(q)
    return _near(q, model.RETRACT) or bool((np.abs(q - model.FOLD - np.array([0, 0, 8.0, -10.0, 0, 0]) * DEG)[1:] < FOLDED).all())


def out_of_the_way(arm: int, q) -> str:
    """'folded', 'behind its base', or ''."""
    return "folded" if _folded(q) else "behind its base" if _near(q, plan.pose("aside", arm)) else ""


def stopped(table) -> list:
    """The arms of this table that answer and stand neither where they wait nor out of the way: they were stopped in the middle of something."""
    return [a for a, x in table.links.items() if move.away(a, x) and not out_of_the_way(a, x.read().q)]


def holds(link) -> bool:
    """Is a cube between its fingers? They're asked to close a little further than a cube is wide, and stop on it. If they can't feel it (``TELL``):
    may one be there? They're neither closed nor as wide open as around a cube they haven't taken."""
    g = link.read().grip
    if g <= move.OPEN or g >= move.CLOSED:
        return False
    if not TELL:
        return model.width_for(g) < plan.SIDE + plan.SIDE_GAP
    return bool(link.gripper(model.grip_for(plan.SIDE - move.SQUEEZE)).get("holds"))


def where(place, q, grip: float) -> tuple:
    """(the pocket the hand is over, how far from its middle (mm), how high a cube it holds would be over the table (m), how far it leans (rad))."""
    R, p = model.frames(np.asarray(q, float))
    down = (place.R @ R[5])[:, 2]
    tip = place.to_table(p[5] + R[5] @ np.array([0.0, 0.0, model.tip_z(grip)]))
    middle = place.to_table(model.hand_point(np.asarray(q, float)))
    at = middle + down * (middle[2] - plan.SIDE / 2) / max(-down[2], 0.2) if middle[2] < 0.10 else middle
    k, off = move.nearest(1000 * at)
    return k, off, float(tip[2]) - plan.TIP_GAP, math.acos(float(np.clip(-down[2], -1, 1)))


def bring_back(table, arm: int, ask, yes: bool = False):
    """``ask``: f(what comes next) -> what somebody at the arms typed; '' (Enter) is a yes. ``yes``: nobody is asked where nothing can fall. Raises
    ``Refused`` when it's left as it is."""
    link, place, n = table.links[arm], table.places.get(arm), noted()
    if place is None or not place.measured:
        raise Refused(f"arm {arm} stands over the board and hasn't touched its marks: bring it back by hand, with the pad, or ./edwin --seat {arm} --camera --go aside")

    def must(what: str, person: bool = False):
        if yes and not person:
            return table.say(what)
        if ask is None:
            raise Refused(f"somebody has to be at the arms: {what}")
        if ask(what).strip():
            raise Refused(f"arm {arm} is left as it is")

    if n and n["arm"] == arm:
        table.say(f"Last time {in_words(n)}, and it never got to the end.")
    s = link.read()
    if not s.still:
        raise Refused(f"arm {arm} is moving: is somebody driving it?")
    if s.faults:
        if any(LEFT_BY_CTRL_C not in f.lower() for f in s.faults):
            raise Refused(f"arm {arm} is in fault ({', '.join(s.faults)}): look at why, then ./edwin --seat {arm} --go clear, and the same line again")
        must(f"Arm {arm} holds where it was stopped: that's what Ctrl+C and ./edwin stop leave, Kinova's emergency stop. Enter: the stop is lifted. It doesn't move yet.", True)
        link.clear_fault()
    held, has = holds(link), "holds" if TELL else "may hold"
    s = link.read()
    k, off, high, lean = where(place, s.q, s.grip)
    if held and high <= IN_ITS_POCKET and off <= NEAR_ITS_MIDDLE:
        must(f"Arm {arm} {has} a cube that's down in {k}. Enter: its fingers open and leave it there, then it goes straight up and back to where it waits.")
        link.gripper(plan.ratio(plan.grasp(min(lean, max(plan.LEANS))).open))
    elif held:
        must(f"Arm {arm} {has} a cube in the air, near {k}. HOLD YOUR HAND UNDER ITS FINGERS. Enter: they open. The arm doesn't move.", True)
        link.gripper(plan.ratio(plan.grasp(0.0).open))
        must(f"Take the cube away{'' if TELL else ', if there was one'}, and your hand. Enter: arm {arm} goes straight up and back to where it waits.", True)
    else:
        must(f"Arm {arm} stands near {k}, nothing in its fingers. Enter: it goes straight up and back to where it waits.")
    move.home(link, table._planner(arm), place, {f"what's in {p}": p for p in POCKETS}, table.s.speed)
    others.saw(link.serial, link.read())
    if n and n["arm"] == arm:
        _done()
    table.say(f"Arm {arm} waits again.")
