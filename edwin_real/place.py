"""Where one arm stands on the table, from marks its closed fingertips touch.

Three marks of the printed sheet (``sheet.py``) give the base's place (x, y), its turn and its height; the fourth checks
them. Once it agrees, all four are used. The base is taken to stand upright: a lean is measured and refused, not
corrected (put something under the base).

    python -m edwin_real.place            # how good it is, on made-up marks read with 1 mm of noise
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from edwin_real import model, sheet
from edwin_real.guards import Floor

DEG = model.DEG
CHECK_OFF = 0.004          # m: the fourth mark may be this far off
LEAN = 1.5 * DEG           # the most the base may lean
APART = 0.005              # m: two marks may be this much nearer or farther by the arm's account than on the paper
MOVED, MOVED_TURN = 0.10, 15.0 * DEG       # farther than this from where somebody said it stands: it was moved after its marks


class BadMarks(RuntimeError):
    """The marks don't fit together. Nothing is kept."""


@dataclass
class Place:
    """One arm's base on the table: its axis at ``pos`` (m, the table's axes), facing ``yaw`` (rad)."""

    arm: int
    pos: np.ndarray
    yaw: float
    check: float = float("nan")              # m: how far off the fourth mark was, before it was used
    lean: float = float("nan")               # rad
    when: str = ""
    marks: dict = field(default_factory=dict)            # {mark: fingertip in the base's frame, m}

    @property
    def measured(self) -> bool:
        return bool(self.marks)

    @property
    def R(self):
        return model.rz(self.yaw)

    def to_table(self, p):
        return np.asarray(p, float) @ self.R.T + self.pos

    def to_base(self, p):
        return (np.asarray(p, float) - self.pos) @ self.R

    def floor(self) -> Floor:
        return Floor(point=np.array([0.0, 0.0, -self.pos[2]]), measured=self.measured)

    def save(self, path: str):
        d = {"arm": self.arm, "pos_mm": np.round(1000 * self.pos, 2).tolist(), "yaw_deg": round(self.yaw / DEG, 3),
             "check_mm": round(1000 * self.check, 2), "lean_deg": round(self.lean / DEG, 2), "when": self.when,
             "marks_mm": {str(k): np.round(1000 * np.asarray(v), 2).tolist() for k, v in self.marks.items()}}
        with open(path, "w") as f:
            json.dump(d, f, indent=1)

    @staticmethod
    def load(path: str) -> "Place":
        with open(path) as f:
            d = json.load(f)
        return Place(d["arm"], np.array(d["pos_mm"]) / 1000, d["yaw_deg"] * DEG, d["check_mm"] / 1000,
                     d["lean_deg"] * DEG, d["when"], {int(k): np.array(v) / 1000 for k, v in d["marks_mm"].items()})

    def __str__(self):
        return (f"arm {self.arm}: base at x {1000 * self.pos[0]:.1f}, y {1000 * self.pos[1]:.1f} mm, "
                f"{1000 * self.pos[2]:.1f} mm above the table, facing {self.yaw / DEG:.1f} deg")


def nominal(arm: int = 1, height: float | None = None) -> Place:
    """Where it stands before its marks are done: where somebody said (``told``), else where the sim puts it. Good enough to go
    high over the table, not to touch anything. ``height``: the base's underside over the table (m), by a ruler: on Kinova's
    quick-connect plate it stands a few cm up."""
    from edwin_sim import layout_gen3_lite as L

    pos, yaw = told(arm) or L.arm_base_pose(arm)
    pos = np.asarray(pos, float)
    return Place(arm, pos if height is None else np.r_[pos[:2], height], float(yaw))


def _table() -> dict:
    from edwin_real import home_folder

    try:
        with open(os.path.join(home_folder(), "table.json")) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _told() -> dict:
    try:
        return dict(_table()["arms"])
    except (ValueError, KeyError, TypeError):
        return {}


def square() -> bool:
    """``table.json`` says it's the table as it was built, whichever way arm 1 is used on it."""
    return _table().get("table") in ("square", "square_eye")


def square_arm(arm: int) -> int | None:
    """Which arm of the table as it was built (``three_arms``' "square") this real one is, by where ``table.json`` says it stands.
    None: ``table.json`` doesn't say ``"table": "square"``. There the hands lean, have other looks and other points to touch."""
    from edwin_sim import three_arms

    if not square():
        return None
    said = told(arm)
    for a in three_arms.ARMS if said else ():
        pos, yaw = three_arms.stands(a, "square")
        if np.hypot(*(said[0] - pos)[:2]) <= MOVED and abs(math.remainder(said[1] - yaw, 2 * math.pi)) <= MOVED_TURN:
            return a
    raise BadMarks(f"table.json says it's the square table, and arm {arm} " + ("stands at none of its three places: "
                   f"{', '.join(str([round(1000 * v) for v in three_arms.stands(a, 'square')[0][:2]]) for a in three_arms.ARMS)} mm" if said
                   else "isn't in it"))


def points(arm: int) -> tuple:
    """The four points of the sheet this arm touches, the check last."""
    return sheet.points(1000 * told(arm)[0] if square_arm(arm) else None)


def told(arm: int):
    """(position (m), yaw (rad)) of this arm if somebody said how the arms stand, to a few cm: ``table.json`` in the home
    folder, {"arms": {"4": [x mm, y mm, facing deg], ...}}, the table's middle at 0, 0. None: nobody did. At the table as it was built
    ("table": "square") they stand on Kinova's plates: about as high as ``three_arms_square.json`` says, until the marks tell."""
    try:
        x, y, yaw = _told()[str(arm)]
    except (ValueError, KeyError, TypeError):
        return None
    up = 0.0
    if square():
        from edwin_sim import three_arms

        up = three_arms.data("square")["base_up_mm"] / 1000.0
    return np.array([x / 1000.0, y / 1000.0, up]), yaw * DEG


def off_the_table(arm: int) -> bool:
    """Somebody said how the arms stand and left this one out: it was taken off the table."""
    d = _told()
    return bool(d) and str(arm) not in d


def kept(arm: int, path: str | None = None):
    """The place this arm's marks gave (``place_<arm>.json`` in the home folder), or None: not done, or it was moved since:
    ``told`` says it stands somewhere else."""
    from edwin_real import home_folder

    try:
        p = Place.load(path or os.path.join(home_folder(), f"place_{arm}.json"))
    except (OSError, ValueError, KeyError):
        return None
    said = told(arm)
    if said and (np.hypot(*(p.pos - said[0])[:2]) > MOVED or abs(math.remainder(p.yaw - said[1], 2 * math.pi)) > MOVED_TURN):
        return None
    return p if p.measured else None


def on_table(mark) -> np.ndarray:
    return np.array([*sheet.POINTS[mark], 0.0]) / 1000.0


def fit(base_pts, table_pts) -> tuple[np.ndarray, float]:
    """(pos, yaw) that put the points seen from the base on the table's points, least squares, base upright.
    Takes one set (n, 3) or many (..., n, 3)."""
    b, m = np.asarray(base_pts, float), np.asarray(table_pts, float)
    bc, mc = b.mean(axis=-2, keepdims=True), m.mean(axis=-2, keepdims=True)
    B, M = b - bc, m - mc
    yaw = np.arctan2((B[..., 0] * M[..., 1] - B[..., 1] * M[..., 0]).sum(-1), (B[..., :2] * M[..., :2]).sum((-1, -2)))
    c, s = np.cos(yaw), np.sin(yaw)
    bc, mc = bc[..., 0, :], mc[..., 0, :]
    pos = np.stack([mc[..., 0] - c * bc[..., 0] + s * bc[..., 1], mc[..., 1] - s * bc[..., 0] - c * bc[..., 1],
                    mc[..., 2] - bc[..., 2]], axis=-1)
    return pos, yaw


def lean(base_pts) -> float:
    """How far from flat the marks are, seen from the base (rad)."""
    b = np.asarray(base_pts, float)
    A = np.c_[b[:, :2] - b[:, :2].mean(axis=0), np.ones(len(b))]
    k = np.linalg.lstsq(A, b[:, 2], rcond=None)[0]
    return math.atan(float(np.hypot(k[0], k[1])))


def solve(arm: int, touched: dict, ks: tuple = tuple(sheet.MARKS)) -> Place:
    """The place from the four marks: {mark: the fingertips in the base's frame (m)}. ``ks``: which four, the check last (``points``).
    Raises ``BadMarks``, with the likely reason, if they don't fit."""
    if set(touched) != set(ks):
        raise BadMarks(f"needs the marks {sorted(ks)}, has {sorted(touched)}")
    three, last = list(ks[:-1]), ks[-1]
    b = {k: np.asarray(touched[k], float) for k in touched}
    for i, a in enumerate(three):
        for c in three[i + 1:]:
            seen, paper = np.linalg.norm(b[a][:2] - b[c][:2]), np.linalg.norm(on_table(a) - on_table(c))
            if abs(seen - paper) > APART:
                raise BadMarks(f"{'marks' if c in sheet.MARKS else 'points'} {a} and {c} are {1000 * seen:.0f} mm apart for the arm and {1000 * paper:.0f} on "
                               "the paper: was one touched off its middle, in another order, or did the sheet move? "
                               "Check the printed ruler too")
    pos, yaw = fit([b[k] for k in three], [on_table(k) for k in three])
    p = Place(arm, pos, float(yaw))
    off = p.to_table(b[last]) - on_table(last)
    flat = float(np.hypot(off[0], off[1]))
    if flat > CHECK_OFF:
        raise BadMarks(f"{sheet.called(last)} comes out {1000 * flat:.1f} mm from where the three others put it; the most "
                       f"allowed is {1000 * CHECK_OFF:.0f}. Touch the marks again")
    le = lean([b[k] for k in ks])
    if le > LEAN:
        raise BadMarks(f"the base leans {le / DEG:.1f} deg against the sheet: put something under it, or press the sheet "
                       "flat, then touch the marks again")
    pos, yaw = fit([b[k] for k in ks], [on_table(k) for k in ks])
    return Place(arm, pos, float(yaw), flat, le, time.strftime("%Y-%m-%d %H:%M"), b)


def touch(arm_link, reads: int = 15) -> np.ndarray:
    """Where the closed fingertips are now, in the base's frame (m): read ``reads`` times while the arm stands still."""
    qs = []
    for _ in range(reads):
        s = arm_link.read()
        if not s.still:
            raise BadMarks("the arm still moves: let go of the sticks and try again")
        if s.grip < 0.95:
            raise BadMarks(f"the gripper must be closed for this; it's {100 * s.grip:.0f}% closed")
        qs.append(s.q)
        time.sleep(0.02)
    qs = np.array(qs)
    if np.abs(qs - qs[0]).max() > 0.3 * DEG:
        raise BadMarks("the arm moved while it was read: try again")
    R, p = model.frames(qs.mean(axis=0))
    tilt = math.acos(float(np.clip(-R[5][2, 2], -1, 1)))
    if tilt > 4 * DEG:
        raise BadMarks(f"the hand leans {tilt / DEG:.0f} deg: it must point straight down. Use only the sticks that move "
                       "it, not those that turn it")
    return p[5] + R[5] @ np.array([0.0, 0.0, model.TIP_CLOSED])


# ---- how good it is, on paper ------------------------------------------------------------------------------------------
def noise_study(sigma: float = 0.001, n: int = 20000, seed: int = 0, true: Place | None = None) -> dict:
    """Marks read with ``sigma`` m of noise on each axis, ``n`` times: how far off the base comes out, and (what counts)
    how far off the block's two spots are."""
    rng = np.random.default_rng(seed)
    true = true or Place(1, np.array([0.012, -0.318, 0.004]), 93.0 * DEG)
    ks = list(sheet.MARKS)
    M = np.array([on_table(k) for k in ks])
    B = true.to_base(M) + rng.normal(0, sigma, (n, 4, 3))
    three = [i for i, k in enumerate(ks) if k != sheet.CHECK]
    spots = np.array([[*v, 0.0] for v in sheet.SPOTS.values()]) / 1000
    S = true.to_base(spots)
    out = {}
    for name, use in (("three marks", three), ("all four", [0, 1, 2, 3])):
        pos, yaw = fit(B[:, use], np.broadcast_to(M[use], (n, len(use), 3)))
        c, s = np.cos(yaw), np.sin(yaw)
        at = np.stack([c[:, None] * S[:, 0] - s[:, None] * S[:, 1] + pos[:, None, 0],
                       s[:, None] * S[:, 0] + c[:, None] * S[:, 1] + pos[:, None, 1],
                       S[:, 2] + pos[:, None, 2]], axis=-1)
        chk = np.stack([c * B[:, 3, 0] - s * B[:, 3, 1] + pos[:, 0], s * B[:, 3, 0] + c * B[:, 3, 1] + pos[:, 1]], -1)
        out[name] = {"base": np.linalg.norm(pos[:, :2] - true.pos[:2], axis=1), "turn": np.abs(yaw - true.yaw),
                     "height": np.abs(pos[:, 2] - true.pos[2]),
                     "spots": np.linalg.norm(at[..., :2] - spots[:, :2], axis=-1).max(axis=1),
                     "spots_z": np.abs(at[..., 2]).max(axis=1),
                     "check": np.linalg.norm(chk - M[3, :2], axis=1)}
    return out


def main():
    r = noise_study()
    print("marks read with 1 mm of noise on each axis, 20000 times (half the time under / 95% of the time under):")
    for name, v in r.items():
        a = {k: np.percentile(x, [50, 95]) for k, x in v.items()}
        print(f"  {name:12s} base {1000 * a['base'][0]:.1f} / {1000 * a['base'][1]:.1f} mm, turn "
              f"{a['turn'][0] / DEG:.2f} / {a['turn'][1] / DEG:.2f} deg, height {1000 * a['height'][0]:.1f} / "
              f"{1000 * a['height'][1]:.1f} mm; the block's spots {1000 * a['spots'][0]:.1f} / "
              f"{1000 * a['spots'][1]:.1f} mm, their height {1000 * a['spots_z'][0]:.1f} / {1000 * a['spots_z'][1]:.1f} mm")
    c = 1000 * r["three marks"]["check"]
    print(f"  the fourth mark's check: {np.percentile(c, 50):.1f} / {np.percentile(c, 95):.1f} mm; a good set refused at "
          f"{1000 * CHECK_OFF:.0f} mm: {100 * np.mean(c > 1000 * CHECK_OFF):.1f}% of the time")


def default_path() -> str:
    from edwin_real import home_folder

    return os.path.join(home_folder(), "place.json")


if __name__ == "__main__":
    main()
