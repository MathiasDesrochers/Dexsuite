"""An arm looks: it goes to its look pose, opens its fingers, stands still, its own camera takes one picture, and it goes
back. The poses are the sim's (``edwin_sim/look_poses.json``), the same for the four arms.

The camera is held in a collar beside the gripper; in some poses it hangs upside down, and the picture is then turned, as
in the sim. The collar bends joint 5 to 117-135 degrees on the four boards, and nobody has seen what its cable does there.
So each arm does each look pose once by itself, slowly, with somebody watching the cable (``python -m edwin_real pose``),
before a game may use it: ``cable.json`` in the home folder keeps who has.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from edwin_real import home_folder, model
from edwin_real.guards import Refused
from edwin_real.paths import Path

FOV_V = 42.0                     # degrees, a D435i's colour camera (the sim's number)
# To put the camera's collar on: the hand level, 34 cm in front of the base and 38 cm up, pointing away from it, the side the
# camera goes on facing up. Joint 1 then turns the whole arm to the side with the most room.
COLLAR = np.array([15.0, -5.0, 114.0, -61.0, 32.0, -115.0]) * model.DEG
TURNS = (90, -90, 110, -110, 70, -70, 130, -130, 50, -50, 0)          # deg, the first ones out of the table's middle
ROOM = 0.30                      # m to the nearest other arm: more than that is no better
SETTLE = 0.3                     # s the arm is given to stop shaking
STILL_WAIT = 4.0                 # s it may take to stand still
OPEN, CLOSED = 0.0, 1.0          # Kinova's gripper


def pose(scene: str, arm: int, side: str | None = None, table: str | None = None) -> np.ndarray:
    """The look pose's joint angles (rad). ``side``: "right" or "left", for the arm two players share (``edwin_sim/three_arms.json``).
    ``table``: "square", the table as it was built: every arm has its own there (``arm``: the table's)."""
    if side or table:
        from edwin_sim import three_arms

        try:
            return three_arms.look_q(scene, side or str(arm), table)
        except (KeyError, ValueError) as e:
            raise Refused(str(e.args[0])) from None
    from edwin_sim.armview import LOOK_FILE

    with open(LOOK_FILE) as f:
        p = json.load(f)["gen3_lite"]
    if scene not in p:
        raise Refused(f"no look pose for {scene}: there is {', '.join(sorted(p))}")
    q = p[scene]
    return np.asarray(q[str(arm)] if isinstance(q, dict) else q, float)


# ---- where the camera is ---------------------------------------------------------------------------------------------
def camera_in_base(q) -> np.ndarray:
    """(4, 4): the hand's camera in the arm's base frame (x right, y up, looking along -z), for joint angles ``q``."""
    from edwin_sim.gen3lite_camera import camera_on_gripper

    R, p = model.frames(np.asarray(q, float))
    H = np.eye(4)
    H[:3, :3], H[:3, 3] = R[5], p[5]
    return H @ camera_on_gripper()["T"]


def camera_on_table(q, place) -> np.ndarray:
    B = np.eye(4)
    B[:3, :3], B[:3, 3] = place.R, place.pos
    return B @ camera_in_base(q)


def upside_down(q) -> bool:
    """Is the picture's top nearer the table than its bottom? (``armview._shoot``'s rule)"""
    return bool(camera_in_base(q)[2, 1] < 0)


# ---- the look --------------------------------------------------------------------------------------------------------
def plan(planner, link, q, blocks: dict | None = None) -> tuple[Path, Path]:
    """(there, back), from where the arm is to the look pose ``q``. The fingers stay closed on the way and open there.
    ``blocks``: {piece: solid} on the table. Raises ``Refused``: then nothing has moved."""
    from edwin_real.move import _sim

    G = _sim()[0]
    planner.hold(None)
    planner.set_pieces(blocks or {})
    planner.air = min(planner.airs)
    for g in np.linspace(G.GRIP_CLOSED, G.GRIP_OPEN, 6):
        hit = planner.hits(q, g)
        if hit:
            raise Refused(f"the fingers can't open at the look pose: {'; '.join(hit)}")
    way, why = planner.way(link.read().q, q, G.GRIP_CLOSED)
    if way is None:
        raise Refused(f"no way to the look pose: {why}")
    way = np.asarray(way, float)
    t = np.arange(len(way)) * 1e-3
    return (Path(t, way, "to its look pose", {"no_times": True}), Path(t, way[::-1], "back from its look pose", {"no_times": True}))


def look(link, planner, place, q, shoot, blocks: dict | None = None, speed: float = 1.0) -> tuple:
    """(what ``shoot()`` gave, what to log). ``shoot`` is called with the arm still, at the look pose, fingers open.

    Both ways are checked before the first moves. If the picture can't be taken the arm still goes back, then the
    camera's error is raised."""
    from edwin_real.move import near_the_table

    t0 = time.time()
    there, back = plan(planner, link, q, blocks)
    low = float(link.guards.lowest(np.vstack([there.q, back.q]))[0].min()) + place.pos[2]
    with near_the_table(link, place, low):
        if link.guards.body is not None:
            for r in np.linspace(OPEN, CLOSED, 5):
                hit = link.guards.body.hits(q, r)
                if hit:
                    raise Refused(f"the arm would hit itself opening its fingers there: {', '.join(hit)}")
        s = link.read()
        if s.grip < 0.9:
            raise Refused("close the gripper first: the way there is checked with the fingers closed")
        fine, _ = link.prepare(there, speed, s.q, CLOSED)
        fine2, _ = link.prepare(back, speed, fine.q[-1], CLOSED)
        out = {"planned_s": round(fine.seconds + fine2.seconds, 1), "lowest_mm": round(float(1000 * low), 1)}
        if not link.go:
            return None, dict(out, reason="checked, NOT sent (no --go)")
        link.follow(there, speed)
        link.gripper(OPEN)
        shot = trouble = None
        try:
            out.update(stands_still(link))
            shot = shoot()
        except Exception as e:                                   # the way back is known and checked: go back first
            trouble = e
        now = link.read()
        if now.faults:
            raise trouble or Refused(f"in fault at its look pose: {', '.join(now.faults)}")
        out.update(camera_at=np.round(camera_on_table(now.q, place), 5).tolist(), turned=upside_down(now.q), off_pose_deg=round(float(np.abs(now.q - q).max()) / model.DEG, 2))
        link.gripper(CLOSED)
        link.follow(back, speed)
        if trouble:
            raise trouble
    return shot, dict(out, look_s=round(time.time() - t0, 1))


def stands_still(link) -> dict:
    """Wait until the arm stands still: {"stopped": when (``time.time``)}."""
    end = time.monotonic() + STILL_WAIT
    time.sleep(SETTLE)
    while not link.read().still:
        if time.monotonic() > end:
            raise Refused("the arm doesn't stand still at its look pose")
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
            near = [x for x, _ in guards.others.nearest(q, grip).values()] if guards.others is not None else []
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


# ---- who has done which look pose with somebody watching the cable -----------------------------------------------------
def board(scene: str, side: str | None = None, table: str | None = None) -> str:
    """What a look pose is called in ``cable.json``: the board, and the side for a shared arm's: its two looks are two poses. The square
    table's are other poses again, the same ones whether arm 1 looks there or not."""
    table = "square" if table == "square_eye" else table
    return " ".join(x for x in (scene, side, table) if x)


def _cables() -> str:
    return os.path.join(home_folder(), "cable.json")


def cable_seen(serial: str, scene: str) -> str:
    """'tried': it has been there; 'free': and somebody saw that the cable was fine; '': neither."""
    if not os.path.exists(_cables()):
        return ""
    with open(_cables()) as f:
        return json.load(f).get(serial, {}).get(scene, {}).get("state", "")


def note_cable(serial: str, scene: str, state: str):
    d = {}
    if os.path.exists(_cables()):
        with open(_cables()) as f:
            d = json.load(f)
    d.setdefault(serial, {})[scene] = {"state": state, "when": time.strftime("%Y-%m-%d %H:%M")}
    with open(_cables() + ".new", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(_cables() + ".new", _cables())
