"""Where one arm stands on the table, from marks its closed fingertips touch.

Each arm touches four points of the printed sheet (``sheet.points``): three give the base's place (x, y), its turn and its height; the
fourth checks them. Once it agrees, all four are used. The base is taken to stand upright: a lean is measured and refused, not
corrected (put something under the base).

The axes are the board's: its middle at 0, 0, x toward arm 1, y toward arm 3.

    python -m edwin_real.place            # how good it is, on made-up marks read with 1 mm of noise
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from edwin_real import model, sheet
from edwin_real.guards import Floor
from fourarms.board import BASE_UP, BASES, CELLS, POCKETS, WAITING

DEG = model.DEG
CHECK_OFF = 0.004          # m: the fourth mark may be this far off
LEAN = 1.5 * DEG           # the most the base may lean
SEEN_OFF = 12.0            # mm: a corner mark is seen no farther than that from where the sheet has it, if it lies under the grid
SHEET_SIZES = 0.90, 1.05    # a sheet that came out smaller or larger than that isn't worked with
APART = 0.005              # m: two marks may be this much nearer or farther by the arm's account than on the paper
TABLE = "grid"             # this table's name in the files: an older one's marks and places don't count
APART_TWO = 0.003          # m: the same, when two marks are all there is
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
        d = {"sheet": TABLE, "arm": self.arm, "pos_mm": np.round(1000 * self.pos, 2).tolist(), "yaw_deg": round(self.yaw / DEG, 3),
             "check_mm": round(1000 * self.check, 2), "lean_deg": round(self.lean / DEG, 2), "when": self.when,
             "marks_mm": {str(k): np.round(1000 * np.asarray(v), 2).tolist() for k, v in self.marks.items()}}
        with open(path, "w") as f:
            json.dump(d, f, indent=1)

    @staticmethod
    def load(path: str) -> "Place":
        with open(path) as f:
            d = json.load(f)
        if d.get("sheet") != TABLE:
            raise BadMarks(f"the marks of {d.get('when', 'another day')} were an older sheet's: touch the new one's")
        return Place(d["arm"], np.array(d["pos_mm"]) / 1000, d["yaw_deg"] * DEG, d["check_mm"] / 1000,
                     d["lean_deg"] * DEG, d["when"], {int(k): np.array(v) / 1000 for k, v in d["marks_mm"].items()})

    def __str__(self):
        return (f"arm {self.arm}: base at x {1000 * self.pos[0]:.1f}, y {1000 * self.pos[1]:.1f} mm, "
                f"{1000 * self.pos[2]:.1f} mm above the table, facing {self.yaw / DEG:.1f} deg")


def nominal(arm: int = 1, height: float | None = None) -> Place:
    """Where it stands before its marks are done (``told``). Good enough to go high over the table, not to touch anything. ``height``: the
    base's underside over the table (m), by a ruler."""
    pos, yaw = told(arm)
    return Place(arm, pos if height is None else np.r_[pos[:2], height], float(yaw))


def _said() -> dict | None:
    """What somebody wrote about this table: ``table.json`` in the home folder, {"table": "grid", "arms": {"4": [x mm, y mm, facing deg], ...}}.
    None: nobody did. A file without "table": "grid" is about an older table: it doesn't count."""
    from edwin_real import home_folder

    try:
        with open(os.path.join(home_folder(), "table.json")) as f:
            d = json.load(f)
        return dict(d["arms"]) if d.get("table") == TABLE else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def points(arm: int) -> tuple:
    """The four points of the sheet this arm touches, the check last."""
    return sheet.points(BASES[arm])


def told(arm: int) -> tuple:
    """(position (m), yaw (rad)) of this arm, to a few cm: as ``table.json`` says, else where the board has it. On Kinova's plates they stand
    about ``BASE_UP`` mm up, until the marks tell."""
    try:
        x, y, yaw = (float(v) for v in (_said() or {})[str(arm)])
    except (ValueError, KeyError, TypeError):
        x, y, yaw = BASES[arm]
    return np.array([x / 1000.0, y / 1000.0, BASE_UP / 1000.0]), yaw * DEG


def off_the_table(arm: int) -> bool:
    """Somebody said how the arms stand and left this one out: it was taken off the table."""
    d = _said()
    return bool(d) and str(arm) not in d


def kept(arm: int, path: str | None = None):
    """The place this arm's marks gave (``place_<arm>.json`` in the home folder), or None: not done, or it was moved since:
    ``told`` says it stands somewhere else."""
    from edwin_real import home_folder

    try:
        p = Place.load(path or os.path.join(home_folder(), f"place_{arm}.json"))
    except (OSError, ValueError, KeyError, BadMarks):
        return None
    pos, yaw = told(arm)
    if np.hypot(*(p.pos - pos)[:2]) > MOVED or abs(math.remainder(p.yaw - yaw, 2 * math.pi)) > MOVED_TURN:
        return None
    return p if p.measured else None


def _paper() -> str:
    from edwin_real import home_folder

    return os.path.join(home_folder(), "paper.json")


def printed() -> float:
    """How large the sheet came out of the printer, 1 = as drawn. "Fit to page" makes it smaller, and its marks with it (``./edwin paper``)."""
    try:
        with open(_paper()) as f:
            s = float(json.load(f)["size"])
    except (OSError, ValueError, KeyError, TypeError):
        return 1.0
    return s if SHEET_SIZES[0] <= s <= SHEET_SIZES[1] else 1.0


def paper(size: float) -> list:
    """Keeps how large the sheet is. What the arms touched on a sheet of another size doesn't count any more: gives back the arms that have to do it again."""
    from edwin_real import home_folder

    if not SHEET_SIZES[0] <= size <= SHEET_SIZES[1]:
        raise BadMarks(f"a sheet at {100 * size:.1f} % of its size isn't one to work with: print it again, at 100 %")
    again = []
    if abs(size - printed()) > 1e-4:
        for arm in BASES:
            p = os.path.join(home_folder(), f"place_{arm}.json")
            if os.path.exists(p):
                os.replace(p, p + ".other-paper")
                again.append(arm)
    os.makedirs(home_folder(), exist_ok=True)
    with open(_paper() + ".new", "w") as f:
        json.dump({"size": round(size, 5), "when": time.strftime("%Y-%m-%d %H:%M")}, f)
    os.replace(_paper() + ".new", _paper())
    return again


def marks_seen(marks: dict | None = None) -> dict:
    """{corner mark: [x, y] (mm) from the grid's middle}, as the arms' cameras saw them beside the grid that lies there. Given: kept, for this sheet and this
    grid as they lie now. Without: the sheet is taken to lie right under the grid."""
    from edwin_real import home_folder

    d = {"size": printed()}
    with contextlib.suppress(OSError, ValueError):
        with open(_paper()) as f:
            d = json.load(f)
    if marks is None:
        return {int(k): v for k, v in d.get("marks", {}).items()}
    for k, v in marks.items():
        if k not in sheet.MARKS or math.dist(v, [d["size"] * x for x in sheet.MARKS[k]]) > SEEN_OFF:
            raise BadMarks(f"mark {k} seen at {v}: that's not where this sheet can have it")
    os.makedirs(home_folder(), exist_ok=True)
    with open(_paper() + ".new", "w") as f:
        json.dump(d | {"marks": {str(k): [round(float(x), 2) for x in v] for k, v in marks.items()}, "when": time.strftime("%Y-%m-%d %H:%M")}, f)
    os.replace(_paper() + ".new", _paper())
    return marks


def on_table(mark) -> np.ndarray:
    if mark in (s := marks_seen()):
        return np.array([*s[mark], 0.0]) / 1000.0
    return np.array([*sheet.POINTS[mark], 0.0]) * printed() / 1000.0


def corners(arm: int) -> tuple:
    """The two marks beside the grid this arm reaches: the ones it can touch with the grid and the cubes in their place."""
    return tuple(k for k in points(arm) if k in sheet.MARKS)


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


def solve(arm: int, touched: dict) -> Place:
    """The place from this arm's four points (``points``): {point: the fingertips in the base's frame (m)}. Raises ``BadMarks``, with the
    likely reason, if they don't fit. From the two corners alone: only if the cameras have seen where those are (``marks_seen``), and how far apart they are is the check."""
    ks = points(arm)
    if set(touched) == set(two := corners(arm)) and set(two) <= set(marks_seen()):
        a, c = two
        b, m = [np.asarray(touched[k], float) for k in two], [on_table(k) for k in two]
        off = abs(np.linalg.norm(b[0][:2] - b[1][:2]) - np.linalg.norm(m[0] - m[1]))
        slope = math.atan(abs(b[0][2] - b[1][2]) / np.linalg.norm(m[0] - m[1]))
        if off > APART_TWO:
            raise BadMarks(f"marks {a} and {c} are {1000 * off:.1f} mm nearer or farther for the arm than in the photos; the most allowed is {1000 * APART_TWO:.0f}. Touch them again")
        if slope > LEAN:
            raise BadMarks(f"one mark is {1000 * abs(b[0][2] - b[1][2]):.0f} mm higher than the other: is the sheet flat, did the fingertips meet the paper on both?")
        pos, yaw = fit(b, m)
        return Place(arm, pos, float(yaw), float(off), slope, time.strftime("%Y-%m-%d %H:%M"), {k: v for k, v in zip(two, b)})
    if set(touched) != set(ks):
        raise BadMarks(f"arm {arm} needs the points {', '.join(map(str, ks))}, has {', '.join(map(str, sorted(touched))) or 'none'}")
    three, last = list(ks[:-1]), ks[-1]
    b = {k: np.asarray(touched[k], float) for k in touched}
    for i, a in enumerate(three):
        for c in three[i + 1:]:
            seen, paper = np.linalg.norm(b[a][:2] - b[c][:2]), np.linalg.norm(on_table(a) - on_table(c))
            if abs(seen - paper) > APART:
                raise BadMarks(f"points {a} and {c} are {1000 * seen:.0f} mm apart for the arm and {1000 * paper:.0f} on "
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
def noise_study(arm: int = 4, sigma: float = 0.001, n: int = 20000, seed: int = 0) -> dict:
    """An arm's four points read with ``sigma`` m of noise on each axis, ``n`` times: how far off the base comes out, and (what counts) how far
    off the worst of the 25 pockets is, and the worst of its own row."""
    rng, ks = np.random.default_rng(seed), points(arm)
    at = nominal(arm)
    true = Place(arm, at.pos + [0.012, -0.018, -0.006], at.yaw + 3.0 * DEG)
    M = np.array([on_table(k) for k in ks])
    B = true.to_base(M) + rng.normal(0, sigma, (n, 4, 3))
    spots = {"board": np.array([[*POCKETS[c], 0.0] for c in CELLS]) / 1000, "row": np.array([[*v, 0.0] for c, v in WAITING.items() if c.startswith(f"{arm}-")]) / 1000}
    pos, yaw = fit(B, np.broadcast_to(M, (n, 4, 3)))
    p3, y3 = fit(B[:, :3], np.broadcast_to(M[:3], (n, 3, 3)))

    def put(S, p, y):
        c, s = np.cos(y)[:, None], np.sin(y)[:, None]
        return np.stack([c * S[..., 0] - s * S[..., 1] + p[:, None, 0], s * S[..., 0] + c * S[..., 1] + p[:, None, 1], S[..., 2] + p[:, None, 2]], axis=-1)

    off = {k: put(true.to_base(v)[None], pos, yaw) - v for k, v in spots.items()}
    return {"base": np.linalg.norm(pos[:, :2] - true.pos[:2], axis=1), "turn": np.abs(yaw - true.yaw), "height": np.abs(pos[:, 2] - true.pos[2]),
            **{k: np.linalg.norm(v[..., :2], axis=-1).max(axis=1) for k, v in off.items()},
            "check": np.linalg.norm((put(B[:, 3:], p3, y3) - M[3])[:, 0, :2], axis=1)}


def main():
    print("points read with 1 mm of noise on each axis, 20000 times (half the time under / 95% of the time under):")
    for arm in (2, 3, 4):
        r = noise_study(arm)
        a = {k: np.percentile(x, [50, 95]) * (1 / DEG if k == "turn" else 1000) for k, x in r.items()}
        print(f"  arm {arm}: " + ", ".join(f"{what} {a[k][0]:.1f} / {a[k][1]:.1f} {'deg' if k == 'turn' else 'mm'}" for k, what in (
            ("base", "base"), ("turn", "turn"), ("height", "height"), ("board", "the worst pocket of the board"), ("row", "of its own row"), ("check", "the check")))
            + f"; a good set refused: {100 * np.mean(r['check'] > CHECK_OFF):.1f}% of the time")


def default_path() -> str:
    from edwin_real import home_folder

    return os.path.join(home_folder(), "place.json")


if __name__ == "__main__":
    main()
