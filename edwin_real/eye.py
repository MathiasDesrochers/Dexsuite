"""The camera that only looks: real arm 1's, whose wrist is broken, or the same camera on a stand.

Arm 1 is never powered, never updated, never moved by this code: somebody stands it up by hand with its power off, its joints hold by themselves,
and its camera takes its player's picture. Its joints can't be read, so what's known of it comes from its picture: the printed grid says where
the camera is (``boardfind.py``), and the camera is fixed to the hand.

    ./edwin arm1                       # its live picture, the outline the board must fill, and which way to turn what
    ./edwin arm1 place --stand         # the same camera on any stand, on arm 1's side: arm 1 itself stays where it was left
    ./edwin arm1 off                   # stop watching for now: the board is covered
    ./edwin arm1 left                  # somebody put arm 1 back as it was left on its cone

**Placing it** (``Placing``): from the grid, where the camera is; from that and where arm 1 is bolted, its six joints, the ones nearest the plan
(``still`` in ``fourarms/poses.json``); from those, words. Once the board and its player's own row are in the picture and the arm is near its
plan and still, it's kept: ``eye.json`` in the home folder, and in ``last_seen.json``, where the other arms look for one that doesn't answer.

**Watching it** (``Watch``): before every move of another arm, in a game or by a command, this camera takes a picture, and the board has to be
where it was when it was placed. If it has shifted, arm 1 has moved, or its camera, or the board, or the table: nobody moves.
"""

from __future__ import annotations

import io
import json
import math
import os
import threading
import time
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from edwin_real import boardfind, fingers, home_folder, model
from edwin_real.guards import Refused
from edwin_real.webcam import CameraError
from fourarms import arm as A
from fourarms import board as B
from fourarms import camera
from fourarms import plan as plan_

SEAT = 1                                       # the arm that looks: its seat, and its camera's
MODE = ((1920, 1080), 6, "YUYV")               # its camera's: the board is small in its picture, and nothing moves in front of it
PORT = 8792
DEG = model.DEG
CLOSED = 1.0                                   # its fingers, as they are with its power off
LENS = A.mount(A.STRAIGHT)["T"]                # its camera on its hand: its holder doesn't lean toward the fingers

NEAR_PLAN = 0.040      # m: no part of arm 1 is farther than this from where the plan has it: every move was checked around the plan
ROOM = 0.006           # of the picture's height: what must be seen stays that far from the picture's edges and from the fingers
STILL_PX, STILL_S = 1.5, 3.0                   # it stands still: the board hasn't gone farther than that for so long (px at 1080 rows)
SHIFT = 4.0            # px at 1080 rows, 2 or 3 mm on the board: more, and nobody moves. One degree at the elbow is about 20
BASE_OFF = 0.010, 0.010, 1.0 * DEG             # how well it's known where arm 1 is bolted: across, up, turned (one sigma): nobody measured it
HELD_OFF = 0.002, 1.0 * DEG                    # and how its camera sits in its holder
NAMES = ("the base", "the shoulder", "the elbow", "the forearm", "the wrist", "the hand")
KNOWN = 0.010, 1.2 * DEG, 8 * DEG              # the three together, for its camera against its plan: where it is (m), turned (rad), and a joint (one sigma)
WRONG = 0.050          # m: how arm 1 stands has to be known to that, 19 times of 20: the others keep 100 mm away from where it's believed to be
TOO_FAR = 15.0 * DEG   # a joint farther than that from the plan: another way of holding the hand there, not this one


# ====================================================================== where the camera is -> how the arm stands
def base():
    """(position (m), turn (rad)) of arm 1: where somebody said it's bolted (``table.json``), else where the board has it."""
    from edwin_real.place import told

    pos, yaw = told(SEAT)
    return np.asarray(pos, float), float(yaw)


def plan() -> np.ndarray:
    """The six joints (rad) it should stand with."""
    return plan_.pose("still", SEAT)


def left() -> np.ndarray:
    """The six joints (rad) it was left with."""
    return plan_.pose("left", SEAT)


def cameras_at(q, at=None, mount=None) -> np.ndarray:
    """(..., 4, 4): the camera on the table for joint angles ``q`` (..., 6)."""
    pos, yaw = at or base()
    R, p = model.frames(np.asarray(q, float))
    H = np.zeros((*R.shape[:-3], 4, 4))
    H[..., :3, :3], H[..., :3, 3], H[..., 3, 3] = R[..., 5, :, :], p[..., 5, :], 1.0
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = model.rz(yaw), pos
    return T @ H @ (LENS if mount is None else mount)


def _apart(T, want) -> np.ndarray:
    """(6,): how far ``want`` is from ``T``: metres, then radians, on the table's axes."""
    R = want[:3, :3] @ T[:3, :3].T
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    s, c = np.linalg.norm(v), (np.trace(R) - 1) / 2
    return np.r_[want[:3, 3] - T[:3, 3], v * (math.atan2(s, c) / s if s > 1e-9 else 1.0)]


def joints(T, near=None, at=None, mount=None, known: tuple = (1e-6, 1e-6, 8 * DEG)) -> np.ndarray | None:
    """The six joints (rad) that put the camera at ``T``: the solution nearest ``near`` (the plan). None: it has none near there.

    ``known``: how well the camera's place is known against the arm's (m, rad), and a joint against ``near`` (rad), one sigma each. With ``KNOWN``
    it's the likeliest way to stand, and there's always one if the camera is where the arm can hold it. To the micrometre, there isn't: stretched out
    as it stands, one millimetre of its reach is two degrees of its elbow, and a base that's a few millimetres off is out of reach."""
    near = plan() if near is None else np.asarray(near, float)
    sure, q, hold = np.r_[np.full(3, 1 / known[0]), np.full(3, 1 / known[1])], near.copy(), 1e-3

    def off(q):
        e = _apart(cameras_at(q, at, mount), T)
        r = np.r_[e * sure, (near - q) / known[2]]
        return e, r, float(r @ r)

    e, r, cost = off(q)
    for _ in range(80):
        J = np.stack([(e - _apart(t, T)) / 1e-6 for t in cameras_at(q + 1e-6 * np.eye(6), at, mount)], axis=1)
        J = np.vstack([J * sure[:, None], np.eye(6) / known[2]])
        JJ = J.T @ J
        d = np.linalg.solve(JJ + hold * np.diag(np.diag(JJ)), J.T @ r)
        d *= min(1.0, 0.3 / max(1e-9, np.abs(d).max()))
        e2, r2, c2 = off(q + d)
        if c2 <= cost:
            done = np.abs(d).max() < 1e-7
            q, e, r, cost, hold = q + d, e2, r2, c2, hold / 5
            if done:
                break
        else:
            hold *= 10
            if hold > 1e9:
                break
    if np.linalg.norm(e[:3]) > max(1e-4, 3 * known[0]) or np.linalg.norm(e[3:]) > max(1e-3, 3 * known[1]) or (np.abs(q) > model.LIMIT + 0.5 * DEG).any():
        return None
    return q


def parts(q, at=None) -> np.ndarray:
    """(..., 8, 3): points along the arm on the table: its six joints, the camera, the fingertips."""
    pos, yaw = at or base()
    q = np.asarray(q, float)
    R, p = model.frames(q)
    tip = p[..., 5, :] + R[..., 5, :, :] @ np.array([0, 0, model.TIP_CLOSED])
    return np.concatenate([np.concatenate([p, tip[..., None, :]], -2) @ model.rz(yaw).T + pos, cameras_at(q, (pos, yaw))[..., None, :3, 3]], -2)


def how_wrong(found: boardfind.Found, q, n: int = 60) -> float:
    """m: 19 times of 20 no part of the arm is farther than this from where ``q`` has it, given how well the camera's place, the base's place
    and the camera's seat in its holder are known: ``n`` arms that stand like that, each worked out again from what its camera would say."""
    rng, (pos, yaw), M, out = np.random.default_rng(0), base(), np.asarray(LENS, float), []
    for _ in range(n):
        d = np.r_[rng.normal(0, found.within[1] * DEG / 2 / math.sqrt(3), 3), rng.normal(0, found.within[0] / 2 / math.sqrt(3), 3)]
        m = np.r_[rng.normal(0, HELD_OFF[1] / math.sqrt(3), 3), rng.normal(0, HELD_OFF[0], 3)]
        at = pos + np.r_[rng.normal(0, BASE_OFF[0], 2), rng.normal(0, BASE_OFF[1])], yaw + rng.normal(0, BASE_OFF[2])
        x = joints(boardfind.turned(cameras_at(q, at, boardfind.turned(M, m)), d), known=KNOWN)
        out.append(math.inf if x is None else np.linalg.norm(parts(x) - parts(q, at), axis=1).max())
    return float(np.sort(out)[int(0.95 * n)])


# ====================================================================== what's kept of it
@dataclass
class Kept:
    """The camera as it was placed: what its picture said, how arm 1 stands (None: the camera is on a stand), when."""

    found: boardfind.Found
    q: np.ndarray | None
    wrong: float
    when: str

    def save(self, rgb=None):
        f = self.found
        d = {"what": "the camera that only looks, as it was placed, from its own picture of the printed grid (edwin_real/eye.py)", "table": "grid", "when": self.when,
             "q_deg": None if self.q is None else np.round(np.degrees(self.q), 2).tolist(), "wrong_mm": None if self.q is None else round(1000 * self.wrong, 1),
             "camera_at": np.round(f.T, 6).tolist(), "fov_deg": round(f.fov, 4), "lens_px": np.round(f.lens, 3).tolist(), "size": list(f.size),
             "camera_within": [round(1000 * f.within[0], 1), round(f.within[1], 2)], "met": round(f.met, 3), "off_px": round(f.off_px, 3)}
        os.makedirs(home_folder(), exist_ok=True)
        if rgb is not None:
            from PIL import Image

            Image.fromarray(rgb).save(_file("eye.jpg"), quality=92)
        with open(_file() + ".new", "w") as o:
            json.dump(d, o, indent=1)
        os.replace(_file() + ".new", _file())


def _file(name: str = "eye.json") -> str:
    return os.path.join(home_folder(), name)


def kept() -> Kept | None:
    """How it was placed last, or None: it wasn't, not over this grid, or somebody said it isn't there any more (``arm1 off``)."""
    try:
        with open(_file()) as f:
            d = json.load(f)
    except OSError:
        return None
    if d.get("table") != "grid":                                 # placed over an older board
        return None
    try:
        found = boardfind.Found(np.array(d["camera_at"]), d["fov_deg"], (d["camera_within"][0] / 1000, d["camera_within"][1]), d["met"], d["off_px"],
                                tuple(d["size"]), tuple(d["lens_px"]))
        return Kept(found, None if d["q_deg"] is None else np.radians(d["q_deg"]), (d["wrong_mm"] or 0) / 1000, d["when"])
    except (KeyError, TypeError, ValueError):
        raise Refused(f"{_file()} can't be read: place arm 1's camera again, ./edwin arm1") from None


def off() -> str:
    """Stop watching. Where arm 1 was stays known: the other arms still keep away from there."""
    was = kept()
    if was is None:
        return "arm 1's camera wasn't being watched"
    os.replace(_file(), _file() + ".off")
    return (f"arm 1's camera isn't watched any more. The other arms still keep away from where arm 1 stood ({was.when}): if somebody moved it, place it "
            "again before anything moves: ./edwin arm1")


def put_back() -> str:
    """Somebody put arm 1 back as it was left, on its cone. Its joints can't be read, so it's their word."""
    k = kept()
    if k is not None and k.q is not None:
        off()
    _tell_others(left(), 1.0, f"{time.strftime('%Y-%m-%d %H:%M')}, put back by hand, on somebody's word")
    return ("arm 1 is taken as it was left: joints " + ", ".join(f"{v:.0f}" for v in np.degrees(left())) + ". The other arms keep 10 cm away from there: if it "
            "stands another way, nothing may move")


def _tell_others(q, grip: float, when: str):
    from edwin_real import others, seats

    serial = seats.serial_at("gen3_lite", SEAT)
    if serial is None:
        raise Refused("arm 1 has no seat (seats.json), so the other arms couldn't be told where it stands. It keeps its seat with its power off: give it back")
    others.saw(serial, SimpleNamespace(q=q, grip=grip), when)


def modes(seats) -> dict:
    """What ``cameras.Cameras`` is told: arm 1's camera gives bigger pictures."""
    return {SEAT: MODE} if SEAT in seats else {}


def glass() -> tuple:
    """(``boardfind.Glass``, where it's from) of arm 1's camera."""
    from edwin_real import camfind, seats

    serial = seats.serial_at("camera", SEAT)
    return camfind.glass(serial, MODE[0]) if serial else (boardfind.BOOK, "the book's")


# ====================================================================== what it must see
def must_see() -> np.ndarray:
    """(n, 3): the corners (m) of a cube in every cell of the board, and in every pocket of its player's own row."""
    h = B.CUBE / 2 + 1
    at = [*B.CELLS.values(), *(B.WAITING[f"{SEAT}-{k}"] for k in range(1, B.N + 1))]
    return np.array([[x + i * h, y + j * h, z] for x, y in at for i in (-1, 1) for j in (-1, 1) for z in (0, B.CUBE)]) / 1000


# ====================================================================== placing it
@dataclass
class Says:
    """What one picture says of how it stands."""

    fits: bool
    words: list
    found: boardfind.Found | None = None
    q: np.ndarray | None = None


def turns(q, q_plan=None, least: float = 1.0) -> list[str]:
    """Which joints to turn, the worst first, and which way, in words of somebody who stands behind arm 1 and looks at the board."""
    q, want = np.asarray(q, float), plan() if q_plan is None else np.asarray(q_plan, float)
    pos, _ = base()
    ahead = -pos / np.linalg.norm(pos[:2]) * [1, 1, 0]
    left_ = np.array([-ahead[1], ahead[0], 0.0])
    side = {int(np.sign(np.array([*B.BASES[a][:2], 0.0]) @ left_)): a for a in (2, 3)}               # the arm on each hand of somebody who stands there
    names = {1: f"toward arm {side[1]}", -1: f"toward arm {side[-1]}"}
    out = []
    for i in np.argsort(-np.abs(want - q)):
        d = float(want[i] - q[i])
        if abs(d) < least * DEG:
            break
        if i == 5:
            way = "clockwise" if d > 0 else "counterclockwise"
            out.append(f"joint 6, the hand: {_deg(d)} {way}, looking from the wrist to the fingertips")
            continue
        q2 = q.copy()
        q2[i] = want[i]
        v = parts(q2)[6] - parts(q)[6]                          # the fingertips
        ways = [(abs(v[2]), "up" if v[2] > 0 else "down"), (abs(v @ ahead), "toward the board" if v @ ahead > 0 else "away from the board"),
                (abs(v @ left_), names[1 if v @ left_ > 0 else -1])]
        ways.sort(reverse=True)
        said = " and ".join(w for x, w in ways[:2] if x > 0.45 * ways[0][0])
        out.append(f"joint {i + 1}, {NAMES[i]}: {_deg(d)}, so that the fingertips go {said}")
    return out


def _deg(a: float) -> str:
    n = round(abs(a) / DEG)
    return f"{n} degree{'s' * (n != 1)}"


class Placing:
    """Picture after picture, how it stands and what to turn. ``see`` a picture; once ``Says.fits`` held for a while, ``keep``. ``stand``: the
    camera is on a stand, not on arm 1's hand: it only has to see the board and stay still."""

    def __init__(self, stand: bool = False, glass_: boardfind.Glass = boardfind.BOOK):
        self.grids = boardfind.Grid(), boardfind.Grid("meeting")              # without lids, and with them: whichever is on the table
        self.stand, self.glass, self.grid, self.must = stand, glass_, self.grids[0], must_see()
        self.q_plan, self.last = plan(), None
        self.T_plan = cameras_at(self.q_plan)
        self.hidden = None if stand else fingers.hidden(CLOSED, tilt=A.STRAIGHT)
        self.k, self.first = 0, None
        self.most = boardfind.LOOSE if stand else boardfind.BEST             # on a stand nothing is worked out from where it is but the picture itself

    def find(self, rgb) -> boardfind.Found:
        """Where the camera is: near where it just was, else anywhere around the plan. Raises ``NotFound``."""
        if self.last is not None:
            try:
                return boardfind.follow(rgb, self.grid, self.last, 60, self.hidden, self.glass, self.most)
            except boardfind.NotFound:
                self.last = None
        self.k += 1
        rng, self.grid = np.random.default_rng(self.k), self.grids[(self.k - 1) % 2]
        if self.stand:
            Ts = around(rng, 14000)
        else:
            wide = (6.0, 12.0)[(self.k - 1) // 2 % 2]           # the joints this far off the plan, a try each for both grids
            Ts = cameras_at(np.vstack([self.q_plan, self.q_plan + rng.uniform(-wide, wide, (5000 if wide < 10 else 12000, 6)) * DEG]))
        f = boardfind.find(rgb, self.grid, self.T_plan, places=Ts, hidden=self.hidden, seed=self.k, glass=self.glass, most=self.most)
        return self._its_side(rgb, f) if self.stand else f

    def _its_side(self, rgb, f) -> boardfind.Found:
        """An empty grid looks the same from its four sides, so a picture fits four places. The waiting cubes' colours leave two of them, blue in front of arms 1
        and 4, orange in front of 2 and 3; of those, or without cubes, the one on arm 1's side."""
        x, y, _ = B.BASES[SEAT]
        away = (math.atan2(f.T[1, 3], f.T[0, 3]) - math.atan2(y, x)) / (math.pi / 2)                          # in quarter turns
        should, seen = {p: B.colour(c) for c, p in B.HOME.items()}, boardfind.inside(rgb, self.grid, f, self.hidden)
        right = sum(1 if seen[p] == c else -1 for p, c in should.items() if seen.get(p))
        k = min((k for k in range(4) if not right or k % 2 == (right < 0)), key=lambda k: abs((away - k + 2) % 4 - 2))
        if not k:
            return f
        turn = np.eye(4)
        turn[:2, :2] = np.round([[math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)], [-math.sin(k * math.pi / 2), math.cos(k * math.pi / 2)]])
        return boardfind.follow(rgb, self.grid, replace(f, T=turn @ f.T), 40, self.hidden, self.glass, self.most)

    def see(self, rgb) -> Says:
        try:
            f = self.find(rgb)
        except boardfind.NotFound as e:
            self.last = self.first = None
            return Says(False, [f"{e}. The printed grid on its sheet, no hand in front of it",
                                "aim the camera at the board, from arm 1's side" if self.stand else "turn the arm until the board fills the green outline"])
        self.last, q, no = f, None, self.misses(f)
        if not self.stand:
            q = joints(f.T, self.q_plan, known=KNOWN)
            if q is None or np.abs(q - self.q_plan).max() > TOO_FAR:
                self.first = None
                return Says(False, ["the board is there, but arm 1 can't stand like that from where it's bolted, or it holds its hand there another way: start "
                                    "from the plan's pose, joint by joint"], f, q)
            far = float(np.linalg.norm(parts(q) - parts(self.q_plan), axis=1).max())
            if far > NEAR_PLAN:
                no.append(f"it stands {1000 * far:.0f} mm off its plan somewhere ({1000 * NEAR_PLAN:.0f} at most: the other arms' moves were checked around the plan)")
        if no:
            self.first = None
            return Says(False, [*no, *(["aim it again, or move the stand"] if self.stand else turns(q, self.q_plan))], f, q)
        now = time.monotonic()
        if self.first is None or boardfind.moved(self.first[0], f, self.grid.corners) > STILL_PX:
            self.first = f, now
        rest, far = [] if self.stand else turns(q, self.q_plan), camera.off(1000 * f.T[:3, 3], SEAT)
        more = f" (it could still be nearer the plan: {rest[0]})" if rest else ""
        if self.stand and far > camera.NEAR:
            more = (f". Its lens is {far / 10:.0f} cm from where the other three have theirs: its player's picture gets the same size and the same light, but shows "
                    "another side of each cube")
        return Says(True, ["it fits: let go of it, slowly" + more], f, q)

    def still(self) -> bool:
        return self.first is not None and time.monotonic() - self.first[1] >= STILL_S

    def misses(self, f: boardfind.Found) -> list[str]:
        """What it must see and doesn't, in words: the board, and its player's own row."""
        uv, m = f.pixels(self.must), ROOM * f.size[1]
        gone = (uv < m).any(1) | (uv > np.array(f.size) - m).any(1)
        if gone.any():
            return [f"part of the board or of arm {SEAT}'s own row is out of its picture"]
        if self.hidden is not None and fingers.covered(uv, f.size, CLOSED, ROOM, A.STRAIGHT).any():
            return [f"its fingers hide part of the board or of arm {SEAT}'s own row"]
        return []

    def keep(self, says: Says, rgb=None, write: bool = True) -> Kept | None:
        """It stays like that: written down, and told to the other arms. None: how arm 1 stands isn't known well enough from this picture."""
        k = Kept(says.found, None if self.stand else says.q, 0.0 if self.stand else how_wrong(says.found, says.q), time.strftime("%Y-%m-%d %H:%M"))
        if k.wrong > WRONG:
            self.first = None
            return None
        if write:
            if k.q is not None:
                _tell_others(k.q, CLOSED, f"{k.when}, by its own camera")
            k.save(rgb)
        return k

    # ---- for people ----------------------------------------------------------------------------------------------------
    def drawn(self, rgb, says: Says | None = None, wide: int = 1280) -> np.ndarray:
        """Its picture the right way up, the outline the grid must fill in green, the grid as it was found in yellow."""
        from PIL import Image, ImageDraw

        h0, w0 = rgb.shape[:2]
        w, h = wide, wide * h0 // w0
        im = Image.fromarray(rgb).resize((w, h))
        d, T = ImageDraw.Draw(im), self.T_plan
        loop = lambda p: [tuple(x) for x in np.vstack([p, p[:1]])]                                           # noqa: E731
        if not self.stand:
            d.line(loop(boardfind.Found(self.T_plan, self.glass.fov, (0, 0), 0, 0, (w, h)).pixels(self.grid.corners)), fill=(40, 220, 80), width=5)
        if says is not None and says.found is not None:
            T = says.found.T
            d.line(loop(says.found.pixels(self.grid.corners) * w / w0), fill=(255, 220, 40), width=3)
        a = np.asarray(im)
        return a[::-1, ::-1] if upside_down(T) else a


def upside_down(T) -> bool:
    """Is what's near arm 1 at the top of this camera's picture?"""
    x, y, _ = B.BASES[SEAT]
    return bool(np.asarray(T)[:3, 1] @ np.array([-x, -y, 0.0]) < 0)


def around(rng, n: int) -> np.ndarray:
    """(n, 4, 4): cameras on arm 1's side that look at the board, from 60 cm to 1.2 m, either way up. From another side the grid looks the same."""
    D, el, az = rng.uniform(0.60, 1.20, n), rng.uniform(38, 88, n) * DEG, rng.uniform(-38, 38, n) * DEG
    at = np.c_[rng.uniform(-.06, .12, n), rng.uniform(-.06, .06, n), np.zeros(n)]
    z = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]                       # back, from the board to the lens
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    roll = rng.uniform(-12, 12, n) * DEG + np.where(rng.random(n) < 0.3, math.pi, 0)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    T = np.zeros((n, 4, 4))
    T[:, :3, 0], T[:, :3, 1], T[:, :3, 2], T[:, :3, 3], T[:, 3, 3] = c * x + s * y, c * y - s * x, z, at + D[:, None] * z, 1
    return T


# ====================================================================== watching it
class Watch:
    """This camera while others move. ``take``: f() -> ``cameras.Shot`` of it. ``grid``: with the lids of the game that's played."""

    def __init__(self, kept: Kept, take, grid: boardfind.Grid | None = None):
        self.kept, self.take, self.last, self.grid = kept, take, None, grid or boardfind.Grid()
        self.hidden = None if kept.q is None else fingers.hidden(CLOSED, tilt=A.STRAIGHT)

    def look(self):
        """Its picture, now, if the board is still where it was when it was placed. Raises ``Refused``: nobody moves."""
        try:
            shot = self.take()
        except CameraError as e:
            raise Refused(f"arm 1's camera gives no picture ({e}): whether arm 1 still stands there isn't known, so nobody moves") from None
        self.check(shot.rgb)
        return shot

    def check(self, rgb) -> float:
        who = "arm 1" if self.kept.q is not None else "arm 1's camera"
        again = f"Look at {who}, then place it again: ./edwin arm1" + (" place --stand" if self.kept.q is None else "")
        try:
            self.last = boardfind.shifted(rgb, self.grid, self.kept.found, self.hidden)
        except boardfind.NotFound:
            raise Refused(f"arm 1's camera doesn't see the board where it was: {who} has moved, or something stands in front of it. Nobody moves. {again}") from None
        if self.last > SHIFT:
            f = self.kept.found
            mm = 1000 * self.last * float(np.linalg.norm(f.T[:3, 3])) / boardfind.focal(f.fov, 1080)
            raise Refused(f"the board has shifted in arm 1's picture, by about {mm:.0f} mm on the table: {who} has sunk or was pushed, or the board was. Nobody "
                          f"moves. {again}")
        return self.last

    def now(self, rgb) -> boardfind.Found:
        """Where the camera is in this picture: where it was placed, or a hair lower. ``check`` lets 2 or 3 mm on the table pass, and its player's picture
        has to match the other three's."""
        f, one = self.kept.found, 1080 / self.kept.found.size[1]
        try:
            return boardfind.follow(rgb, self.grid, f, 14, self.hidden, boardfind.Glass(f.fov, (one * f.lens[0], one * f.lens[1]), 0.0005, 0.5), boardfind.LOOSE)
        except boardfind.NotFound:
            return f

    def inside(self, rgb) -> dict:
        """{pocket: "orange", "blue", "" or None}: what its picture shows."""
        return boardfind.inside(rgb, self.grid, self.kept.found, self.hidden)


def before_moving(say=print):
    """For one command that moves an arm: if arm 1's camera was placed, it has to be there still. Raises ``Refused``."""
    k = kept()
    if k is None:
        return
    from edwin_real import camlook

    say("(arm 1's camera: is it still where it was placed?)")
    shot = lambda: camlook.one(SEAT, keep_it=False)[0]                                                     # noqa: E731
    try:
        try:
            Watch(k, shot).look()
        except Refused:                                          # with the lids in, there are fewer empty pockets
            Watch(k, shot, boardfind.Grid("meeting")).look()
    except Refused as e:
        raise Refused(f"{e}. If something has to lie on the board: ./edwin arm1 off, and place it again after") from None


# ====================================================================== the command
PAGE = """<!doctype html><meta charset="utf-8"><title>arm 1</title>
<style>body{margin:0;background:#111;color:#eee;font:22px/1.4 sans-serif}img{width:100%;max-width:1280px;display:block;margin:auto}
#w,#w2{max-width:1240px;margin:12px auto;padding:0 20px}#w p{margin:4px 0}.ok{color:#5e5;font-weight:700}small{color:#999}</style>
<img id="i"><div id="w"></div><div id="w2"><small>Arm 1 only looks: its camera takes blue 6 to 10's player's picture, arms 2 and 3 move its cubes.</small></div>
<script>
const i=document.getElementById('i'),w=document.getElementById('w');
async function go(){try{const r=await fetch('/says');const s=await r.json();w.replaceChildren();
for(const x of s.words){const p=document.createElement('p');p.textContent=x;if(s.fits)p.className='ok';w.append(p)}
const m=document.createElement('small');m.textContent='green: where the grid must be. yellow: where it is. '+s.more;w.append(m);
i.src='/picture.jpg?'+Date.now()}catch(e){w.textContent='the command has ended'}setTimeout(go,400)}go()
</script>"""


class Page:
    """The live page: this PC only, like the cameras' program."""

    def __init__(self, port: int):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        page = self
        self.jpg, self.says = b"", {"fits": False, "words": ["waiting for arm 1's camera"], "more": ""}

        class Answer(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                what = self.path.split("?")[0]
                body, kind = {"/": (PAGE.encode(), "text/html; charset=utf-8"), "/says": (json.dumps(page.says).encode(), "application/json"),
                              "/picture.jpg": (page.jpg, "image/jpeg")}.get(what, (b"", ""))
                self.send_response(200 if body else 404)
                self.send_header("Content-Type", kind or "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        class Server(ThreadingHTTPServer):
            daemon_threads = True

        self.server = Server(("127.0.0.1", port), Answer)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def show(self, rgb, says: Says, more: str = ""):
        from PIL import Image

        b = io.BytesIO()
        Image.fromarray(rgb).save(b, "JPEG", quality=80)
        self.jpg, self.says = b.getvalue(), {"fits": says.fits, "words": says.words, "more": more}

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def open_camera(pretend: bool = False):
    """Arm 1's camera: the cameras' own program if it's on, else opened here."""
    from edwin_real import cameras as C

    if not pretend and (there := C.Remote()).alive():
        return there.start()
    return C.Cameras([SEAT], pretend=pretend, modes={SEAT: MODE}).start()


def place(pretend: bool = False, port: int = PORT, once: bool = False, stand: bool = False, say=print, camera=None) -> int:
    """The command: shows and says until it stands where it must, keeps it, and goes on watching until Ctrl+C. ``once``: ends when it's kept."""
    own, whose = (boardfind.BOOK, "the book's") if pretend else glass()
    p = Placing(stand, own)
    cams = camera or open_camera(pretend)
    if pretend and camera is None:                               # a pretend arm 1, a little off its plan
        from edwin_real.pretendcam import Drawn, rough, standing

        q = p.q_plan + np.array([1.5, -1.0, 1.0, -2.0, 1.0, 2.0]) * DEG
        d = Drawn()
        cams.tell(SEAT, ("photo", rough(d.photo(SEAT, standing({SEAT: (q, CLOSED)}), {}, cams.size(SEAT)), np.random.default_rng(0))))
        d.close()
    page = Page(port)
    say(f"arm 1's picture: http://localhost:{page.port} (its camera's zoom: {whose}). " + ("The camera stands by itself: aim it at the board from arm 1's side. " if stand else
        "Its fingers are closed, its power stays off. Hold it, and turn it until the board fills the green outline. ") + "Ctrl+C ends.")
    done, told, more = None, None, ""
    try:
        while True:
            shot = cams.take(SEAT)
            says = p.see(shot.rgb)
            if done is not None and says.found is not None and boardfind.moved(done.found, says.found, p.grid.corners) > SHIFT:
                say("it has moved since it was kept: not counted any more")
                done, more = None, "It moved since it was kept."
            if done is None and says.fits and p.still():
                done = p.keep(says, shot.rgb, write=not pretend)
                if done is None:
                    says = Says(False, [f"it fits, but from this picture how arm 1 stands isn't known to {1000 * WRONG:.0f} mm: more light on the board, nothing in front "
                                        "of it"], says.found, says.q)
                else:
                    more = (f"Kept at {done.when}: the camera to within {1000 * done.found.within[0]:.0f} mm and {done.found.within[1]:.1f} degrees"
                            + ("" if stand else f", the arm to within {1000 * done.wrong:.0f} mm") + ".")
                    say(("(pretend: nothing is written) " if pretend else "") + more + " If it sinks or somebody pushes it, no arm moves until it's placed again.")
            page.show(p.drawn(shot.rgb, says), says if done is None else Says(True, [("the camera" if stand else "arm 1") + " is placed. " + more]), more)
            if done is None and says.words[:2] != told:
                told = says.words[:2]
                say("  " + "; ".join(says.words[:3]))
            if done is not None and once:
                return 0
    except KeyboardInterrupt:
        say("ended: " + ("the camera" if stand else "arm 1") + (" is placed" if done is not None else " is NOT placed"))
        return 0 if done is not None else 1
    finally:
        page.close()
        if camera is None:
            cams.close()
