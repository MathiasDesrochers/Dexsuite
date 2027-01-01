"""An arm looks: its own camera takes one picture from where the arm waits, and nothing moves. That pose is ``fourarms/poses.json``'s: one for each
arm, from which it sees the whole board and its own row, between its open fingers.

The camera is held in a collar beside the gripper; in some poses it hangs upside down, and the picture is then turned. Nobody has seen what its cable
does in that pose. So each arm goes there once by itself, slowly, with somebody watching the cable (``./edwin --seat 4 --camera --go pose``), before
a game may use it: ``cable.json`` in the home folder keeps who has.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from edwin_real import home_folder, model
from edwin_real.guards import Refused
from fourarms import arm as A

FOV_V = A.FOV_V                  # degrees, a D435i's colour camera
# To put the camera's collar on: the hand level, 34 cm in front of the base and 38 cm up, pointing away from it, the side the
# camera goes on facing up. Joint 1 then turns the whole arm to the side with the most room.
COLLAR = np.array([15.0, -5.0, 114.0, -61.0, 32.0, -115.0]) * model.DEG
TURNS = (90, -90, 110, -110, 70, -70, 130, -130, 50, -50, 0)          # deg, the first ones out of the table's middle
ROOM = 0.30                      # m to the nearest other arm: more than that is no better
SETTLE = 0.3                     # s the arm is given to stop shaking
STILL_WAIT = 4.0                 # s it may take to stand still
OPEN = 0.0                       # Kinova's gripper: how the fingers are while it looks


# ---- where the camera is ---------------------------------------------------------------------------------------------
def camera_in_base(q) -> np.ndarray:
    """(4, 4): the hand's camera in the arm's base frame (x right, y up, looking along -z), for joint angles ``q``."""
    R, p = model.frames(np.asarray(q, float))
    H = np.eye(4)
    H[:3, :3], H[:3, 3] = R[5], p[5]
    return H @ A.LENS


def camera_on_table(q, place) -> np.ndarray:
    B = np.eye(4)
    B[:3, :3], B[:3, 3] = place.R, place.pos
    return B @ camera_in_base(q)


def upside_down(q) -> bool:
    """Is the picture's top nearer the table than its bottom? (``armview._shoot``'s rule)"""
    return bool(camera_in_base(q)[2, 1] < 0)


# ---- the look --------------------------------------------------------------------------------------------------------
def look(link, place, shoot) -> tuple:
    """(what ``shoot()`` gave, what to log). The arm is where it waits, its fingers open, and stands still: then ``shoot`` is called."""
    from edwin_real.move import away

    t0, no = time.time(), away(place.arm, link)
    if no:
        raise Refused(f"{no}: it looks from where it waits (home)")
    out = stands_still(link)
    shot, now = shoot(), link.read()
    if now.faults:
        raise Refused(f"in fault where it looks from: {', '.join(now.faults)}")
    return shot, dict(out, camera_at=np.round(camera_on_table(now.q, place), 5).tolist(), turned=upside_down(now.q), look_s=round(time.time() - t0, 1))


def stands_still(link) -> dict:
    """Wait until the arm stands still: {"stopped": when (``time.time``)}."""
    end = time.monotonic() + STILL_WAIT
    time.sleep(SETTLE)
    while not link.read().still:
        if time.monotonic() > end:
            raise Refused("the arm doesn't stand still where it looks from")
        time.sleep(0.05)
    return {"stopped": int(1000 * time.time()) / 1000}      # to the ms, never later than it was: a picture that began right
                                                            # after the stop would else look older than it


def collar_way(now, guards, grip: float = 1.0, speed: float = 1.0) -> list:
    """The joint poses (rad) to go through (``way.find``), up to the one in which somebody puts the camera's collar on this hand
    or takes it off: ``COLLAR``, turned to the side where the other arms are farthest. ``guards`` must count the camera: it's
    there on the way back. Once it's on, its picture is upright in this pose; if it isn't, the camera is on the wrong side of
    the hand. Raises ``Refused`` if no side has a way there."""
    from edwin_real.way import find

    if not guards.camera:
        raise Refused("this pose is checked with the camera on the hand: add --camera")
    sides = []
    for turn in TURNS:
        q = COLLAR + np.array([turn, 0, 0, 0, 0, 0]) * model.DEG
        if abs(q[0]) <= model.LIMIT[0] - guards.joint_margin:
            near = list(guards.others.nearest(q, grip).values()) if guards.others is not None else []
            sides.append((-round(min([ROOM, *near]), 3), len(sides), q))
    why = ""
    for _, _, q in sorted(sides, key=lambda x: x[:2]):
        try:
            return find(now, q, guards, grip, speed, patience=20.0)
        except Refused as e:
            why = why or str(e)
    raise Refused(f"no way to a pose for the camera's collar: {why}")


def upright(rgb: np.ndarray, turned: bool) -> np.ndarray:
    return np.ascontiguousarray(rgb[::-1, ::-1]) if turned else rgb


# ---- who has done its look pose with somebody watching the cable ----------------------------------------------------------
NAME = "the printed grid"           # the table this look pose is for: another table's doesn't count


def _cables() -> str:
    return os.path.join(home_folder(), "cable.json")


def cable_seen(serial: str) -> str:
    """'tried': it has been there; 'free': and somebody saw that the cable was fine; '': neither."""
    if not os.path.exists(_cables()):
        return ""
    with open(_cables()) as f:
        return json.load(f).get(serial, {}).get(NAME, {}).get("state", "")


def note_cable(serial: str, state: str):
    d = {}
    if os.path.exists(_cables()):
        with open(_cables()) as f:
            d = json.load(f)
    d.setdefault(serial, {})[NAME] = {"state": state, "when": time.strftime("%Y-%m-%d %H:%M")}
    with open(_cables() + ".new", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(_cables() + ".new", _cables())
