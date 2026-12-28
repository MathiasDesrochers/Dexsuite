"""From the motors' numbers to the sim's angles, once per arm, and the check that it's right.

A motor counts 4096 steps per turn from a zero of its own. LeRobot's calibration puts the middle of each joint's travel at
2047 and writes it in the motors themselves, so an arm calibrated anywhere tells it to any PC. The sim's zero is the middle
of the travel too (in the drawings), so:

    angle = way x (steps - zero) x 360/4096          way: +1 or -1

The middle of a travel found by hand is good to a few degrees. The four marks (``place.py``) then make it better.

One file per arm, ``arm<N>.json``, in this PC's own folder, never in the repo. It remembers what the motors held when it was
made: somebody calibrates the arm again, and this file is refused instead of being wrong.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

from edwin_real.guards import Refused
from edwin_real.so101 import folder, model
from edwin_real.so101.bus import STEPS

DEG = model.DEG
TURN = 2 * np.pi / STEPS
NAMES = model.JOINTS
TRAVEL = (model.HI - model.LO) / DEG             # deg, from the drawings: 220, 200, 194, 190, 320, 110
LESS, MORE = 12.0, 25.0                          # deg a real arm's recorded travel may be under or over that
POSE_OFF = 15.0 * DEG                            # a pose held by hand, by eye


class BadAngles(Refused):
    """What this PC knows of the arm's angles can't be used."""


@dataclass
class Angles:
    arm: int
    way: np.ndarray                              # (6,) +1 or -1
    zero: np.ndarray                             # (6,) steps at the sim's zero
    motors: dict                                 # {name: {"offset", "min_limit", "max_limit"}} as the motors held them
    board: str = ""                              # the USB board's serial number
    poses: dict = field(default_factory=dict)    # {pose: when it was found right}
    marks: str = ""                              # when the marks made the zeros better
    when: str = ""

    @property
    def checked(self) -> bool:
        return all(str(k) in self.poses for k in POSES)

    def to_q(self, steps) -> np.ndarray:
        return self.way * (np.asarray(steps, float) - self.zero) * TURN

    def to_steps(self, q) -> np.ndarray:
        """Whole steps, not limited to what the motor can do: the guards look at that."""
        return np.rint(self.zero + self.way * np.asarray(q, float) / TURN).astype(int)

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        """The angles the motors themselves allow (rad): outside them a motor goes to its limit instead."""
        a = self.to_q([self.motors[n]["min_limit"] for n in NAMES])
        b = self.to_q([self.motors[n]["max_limit"] for n in NAMES])
        return np.minimum(a, b), np.maximum(a, b)

    # ---- the file ----------------------------------------------------------------------------------------------------
    @staticmethod
    def path(arm: int) -> str:
        return os.path.join(folder(), f"arm{arm}.json")

    def save(self, path: str | None = None) -> str:
        path = path or self.path(self.arm)
        d = {"arm": self.arm, "board": self.board, "when": self.when, "poses": self.poses, "marks": self.marks,
             "motors": {n: {"way": int(self.way[k]), "zero": round(float(self.zero[k]), 2), **self.motors[n]}
                        for k, n in enumerate(NAMES)}}
        with open(path + ".new", "w") as f:
            json.dump(d, f, indent=1)
        os.replace(path + ".new", path)
        return path

    @staticmethod
    def load(arm: int, path: str | None = None) -> "Angles | None":
        path = path or Angles.path(arm)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            d = json.load(f)
        m = d["motors"]
        return Angles(d["arm"], np.array([m[n]["way"] for n in NAMES], float), np.array([m[n]["zero"] for n in NAMES], float),
                      {n: {k: m[n][k] for k in ("offset", "min_limit", "max_limit")} for n in NAMES}, d["board"],
                      d["poses"], d["marks"], d["when"])

    def same_arm(self, motors: dict, board: str = "") -> list[str]:
        """Why this file isn't about the arm that's plugged in; empty if it is."""
        no = []
        if self.board and board and self.board != board:
            no.append(f"arm {self.arm} is on board {self.board}, and this is board {board}")
        for n in NAMES:
            if self.motors[n] != {k: motors[n][k] for k in self.motors[n]}:
                no.append(f"{n} was calibrated again since: it held {self.motors[n]}, now {motors[n]}")
        return no


# ---- what the motors hold ---------------------------------------------------------------------------------------------
def read_motors(bus) -> dict:
    return {n: {k: bus.get(i, k) for k in ("offset", "min_limit", "max_limit")} for i, n in zip(model.IDS, NAMES)}


def travel_problems(motors: dict) -> list[str]:
    """Do the motors hold a real calibration of an SO-101? What's wrong, in words; empty if nothing is."""
    if all(m["min_limit"] == 0 and m["max_limit"] >= STEPS - 1 for m in motors.values()):
        return ["this arm was never calibrated: its motors hold no travel at all"]
    no = []
    for k, n in enumerate(NAMES):
        got = (motors[n]["max_limit"] - motors[n]["min_limit"]) * 360 / STEPS
        if n == "wrist_roll" and got > 345:                  # LeRobot's newer way: this joint is taken as a full turn
            continue
        less = 25.0 if n == "gripper" else LESS
        if got < TRAVEL[k] - less:
            no.append(f"{n} was only moved over {got:.0f} deg when it was calibrated, and it can do {TRAVEL[k]:.0f}")
        elif got > TRAVEL[k] + (35.0 if n == "gripper" else MORE):
            no.append(f"{n} has {got:.0f} deg of travel, and an SO-101 has {TRAVEL[k]:.0f}")
    return no


def from_motors(arm: int, motors: dict, board: str = "") -> Angles:
    """The first guess: the middle of each travel is the middle in the drawings, every motor turns the official way."""
    no = travel_problems(motors)
    if no:
        raise BadAngles("; ".join(no) + ". Calibrate it: 'calibrate middle', then 'calibrate travel'")
    zero = np.zeros(6)
    for k, n in enumerate(NAMES):
        lo, hi = motors[n]["min_limit"], motors[n]["max_limit"]
        mid = 0.5 * (model.LO[k] + model.HI[k])
        if n == "gripper":                                   # closed is the end that counts
            zero[k] = lo - model.LO[k] / TURN
        elif n == "wrist_roll" and (hi - lo) * 360 / STEPS > 345:
            zero[k] = STEPS / 2 - 1                          # where somebody put it 'in the middle', by eye
        else:
            zero[k] = 0.5 * (lo + hi) - mid / TURN
    return Angles(arm, np.ones(6), zero, motors, board, when=time.strftime("%Y-%m-%d %H:%M"))


# ---- three poses, held by hand with the motors off ---------------------------------------------------------------------
# Every joint is far from zero in one of them (its way) and near a known angle in another (its zero). nan: any angle.
_N = float("nan")
POSES = {
    1: ("reaching ahead: forearm and fingers level and in one line, pointing straight away from the base; the moving finger on "
        "top, gripper closed", np.array([0.0, 0.0, 0.0, 0.0, 0.0, -10.0]) * DEG),
    2: ("the same, then the whole arm turned a quarter turn to ITS LEFT, the fingers bent straight down, the moving finger "
        "on the side of the base's back, gripper wide open",
        np.array([-90.0, 0.0, 0.0, 90.0, 90.0, 80.0]) * DEG),
    3: ("folded: upper arm laid back as far as it goes, forearm folded down on it as far as it goes. The wrist and the "
        "gripper don't matter", np.array([0.0, -100.0, 96.8, _N, _N, _N]) * DEG),
}


@dataclass
class PoseCheck:
    pose: int
    q: np.ndarray
    off: np.ndarray                              # rad, read less expected; nan: not looked at
    flipped: list                                # joints that turn the other way
    wrong: list                                  # joints that are off, not explained by a turned way

    @property
    def ok(self) -> bool:
        return not self.flipped and not self.wrong

    def __str__(self):
        want = POSES[self.pose][1]
        out = [f"pose {self.pose}: {POSES[self.pose][0]}", "joint            read   should be   (deg)"]
        for k, n in enumerate(NAMES):
            say = "" if np.isnan(want[k]) else "WRONG WAY" if n in self.flipped else "OFF" if n in self.wrong else "ok"
            w = "     any" if np.isnan(want[k]) else f"{want[k] / DEG:8.0f}"
            out.append(f"{n:14s}{self.q[k] / DEG:7.0f}{w}      {say}")
        out.append("the arm I think I see: " + model.words(self.q))
        return "\n".join(out)


def check_pose(pose: int, q) -> PoseCheck:
    q, want = np.asarray(q, float), POSES[pose][1]
    off = q - want
    flipped, wrong = [], []
    for k, n in enumerate(NAMES):
        if np.isnan(want[k]):
            continue
        tol = POSE_OFF * (1.6 if n == "gripper" and pose != 1 else 1.0)      # 'wide open' is any wide opening
        if abs(off[k]) <= tol:
            continue
        # the gripper turns the other way around its closed end, the others around zero
        c = 2 * model.CLOSED if n == "gripper" else 0.0
        (flipped if abs(want[k]) > 2 * tol and abs((c - q[k]) - want[k]) <= tol else wrong).append(n)
    return PoseCheck(pose, q, off, flipped, wrong)


def flip(a: Angles, name: str) -> Angles:
    """This joint's motor turns the other way. The poses must be done again."""
    k = NAMES.index(name)
    m = a.motors[name]
    a.way[k] = -a.way[k]
    if name == "gripper":
        a.zero[k] = m["max_limit"] + model.LO[k] / TURN if a.way[k] < 0 else m["min_limit"] - model.LO[k] / TURN
    else:                                        # the middle of the travel stays the middle
        mid = 0.5 * (model.LO[k] + model.HI[k]) if a.zero[k] != STEPS / 2 - 1 else 0.0
        a.zero[k] = 0.5 * (m["min_limit"] + m["max_limit"]) - a.way[k] * mid / TURN if mid or name != "wrist_roll" \
            else a.zero[k]
    a.poses.clear()
    return a


# ---- LeRobot's calibration: its way and its file ------------------------------------------------------------------------
def lerobot_file(motors: dict) -> dict:
    return {n: {"id": i, "drive_mode": 0, "homing_offset": motors[n]["offset"], "range_min": motors[n]["min_limit"],
                "range_max": motors[n]["max_limit"]} for i, n in zip(model.IDS, NAMES)}


def from_lerobot(d: dict) -> dict:
    """The motors' settings from one of LeRobot's calibration files. An old SO-100 file has other names: refused."""
    try:
        if any(d[n]["id"] != i or d[n].get("drive_mode", 0) for i, n in zip(model.IDS, NAMES)):
            raise BadAngles("the motors' numbers or drive modes in this file aren't an SO-101's")
        return {n: {"offset": d[n]["homing_offset"], "min_limit": d[n]["range_min"], "max_limit": d[n]["range_max"]}
                for n in NAMES}
    except (KeyError, TypeError) as e:
        raise BadAngles(f"this isn't LeRobot's calibration of an SO-101: {e} is missing") from e


def write_motors(bus, motors: dict):
    """Put these settings in the motors, to stay. The motors must be off: checked. LeRobot's own order."""
    for i in model.IDS:
        if bus.get(i, "torque_on"):
            raise Refused("the motors are on: their calibration is only written with the motors off")
    for i, n in zip(model.IDS, NAMES):
        bus.put(i, "lock", 0)
        try:
            for k in ("offset", "min_limit", "max_limit"):
                bus.put(i, k, motors[n][k])
        finally:
            bus.put(i, "lock", 1)


def keep_old(arm: int, motors: dict) -> str:
    """What the motors held before we first wrote in them: kept once, so it can always be put back."""
    path = os.path.join(folder(), f"arm{arm}_motors_before.json")
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(lerobot_file(motors), f, indent=1)
    return path


def set_middle(bus) -> dict:
    """The arm is held in the middle of every travel: that becomes 2047, as LeRobot does it. Returns the settings."""
    blank = {n: {"offset": 0, "min_limit": 0, "max_limit": STEPS - 1} for n in NAMES}
    write_motors(bus, blank)
    for i, n in zip(model.IDS, NAMES):
        p = np.median([bus.get(i, "position") for _ in range(5)])
        blank[n]["offset"] = int(p) - (STEPS // 2 - 1)
    write_motors(bus, blank)
    return blank
