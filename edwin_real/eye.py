"""The arm that only looks: real arm 1, whose wrist is broken, on the table of ``table: square_eye``.

It's never powered, never updated, never moved by this code: somebody stands it up by hand with its power off, its joints hold by themselves,
and its camera takes player 4's picture. Its joints can't be read, so what's known of it comes from its picture: the board printed on the
table (``mat.py``) says where the camera is, and the camera is fixed to the hand.

    python -m edwin_real arm1 tictactoe            # its live picture, the outline the board must fill, and which way to turn what
    python -m edwin_real arm1 tictactoe --fingers open
    python -m edwin_real arm1 off                  # stop watching for now: the board is covered
    python -m edwin_real arm1 folded               # somebody folded it back as it was

**Placing it** (``Placing``): from the board's lines, where the camera is; from that and where arm 1 is bolted, its six joints, the ones
nearest the plan (``three_arms_square.json``); from those, words. Once the boards and player 4's cubes are in the picture and the arm is near
its plan and still, it's kept: ``eye.json`` in the home folder, and in ``last_seen.json``, where the other arms look for one that doesn't answer.

**Watching it** (``Watch``): before every move of another arm, in a game or by a command, arm 1's camera takes a picture, and the board has to
be where it was when arm 1 was placed. If it has shifted, arm 1 has moved, or its camera, or the board, or the table: nobody moves.

Which arm looks, how it stands and what it must see come from the table's file and the scene: nothing here is typed in for one board.
"""

from __future__ import annotations

import io
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from edwin_real import boardfind, home_folder, model
from edwin_real.guards import Refused
from edwin_real.webcam import CameraError

SEAT = 1                                       # the real arm that looks: its seat, and its camera's
TABLE = "square_eye"
MODE = ((1920, 1080), 6, "YUYV")               # its camera's: the board is small in its picture, and nothing moves in front of it
PORT = 8792
DEG = model.DEG

NEAR_PLAN = 0.040      # m: no part of arm 1 is farther than this from where the plan has it: every move was checked around the plan
ROOM = 0.012           # of the picture's height: what must be seen stays that far from the picture's edges and from the fingers
STILL_PX, STILL_S = 1.5, 3.0                   # it stands still: the board hasn't gone farther than that for so long (px at 1080 rows)
SHIFT = 4.0            # px at 1080 rows, 2 or 3 mm on the board: more, and nobody moves. One degree at the elbow is about 20
BASE_OFF = 0.010, 0.010, 1.0 * DEG             # how well it's known where arm 1 is bolted: across, up, turned (one sigma): nobody measured it
HELD_OFF = 0.002, 1.0 * DEG                    # and how its camera sits in its holder
NAMES = ("the base", "the shoulder", "the elbow", "the forearm", "the wrist", "the hand")
TOO_FAR = 15.0 * DEG   # a joint farther than that from the plan: another way of holding the hand there, not this one


# ====================================================================== where the camera is -> how the arm stands
def base():
    """(position (m), turn (rad)) of the arm that looks: where somebody said it's bolted (``table.json``), else where the plan has it."""
    from edwin_real.place import told

    pos, yaw = told(SEAT) or _still()[:2]
    return np.asarray(pos, float), float(yaw)


def _name() -> str:
    from edwin_sim import three_arms

    return next(e["eye"] for e in three_arms.data(TABLE)["players"].values() if e.get("eye"))


def _still():
    from edwin_sim import three_arms

    return three_arms.still(TABLE)[_name()]


def plan() -> np.ndarray:
    """The six joints (rad) it should stand with."""
    return np.asarray(_still()[2], float)


def fingers_now() -> str:
    from edwin_sim import three_arms

    return "closed" if three_arms.fingers(_name(), TABLE) else "open"


def cameras_at(q, at=None, mount=None) -> np.ndarray:
    """(..., 4, 4): the camera on the table for joint angles ``q`` (..., 6)."""
    from edwin_sim.gen3lite_camera import camera_on_gripper

    pos, yaw = at or base()
    R, p = model.frames(np.asarray(q, float))
    H = np.zeros((*R.shape[:-3], 4, 4))
    H[..., :3, :3], H[..., :3, 3], H[..., 3, 3] = R[..., 5, :, :], p[..., 5, :], 1.0
    B = np.eye(4)
    B[:3, :3], B[:3, 3] = model.rz(yaw), pos
    return B @ H @ (camera_on_gripper()["T"] if mount is None else mount)


def _apart(T, want) -> np.ndarray:
    """(6,): how far ``want`` is from ``T``: metres, then radians, on the table's axes."""
    R = want[:3, :3] @ T[:3, :3].T
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    s, c = np.linalg.norm(v), (np.trace(R) - 1) / 2
    return np.r_[want[:3, 3] - T[:3, 3], v * (math.atan2(s, c) / s if s > 1e-9 else 1.0)]


def joints(T, near=None, at=None, mount=None) -> np.ndarray | None:
    """The six joints (rad) that put the camera at ``T``: the solution nearest ``near`` (the plan). None: it has none near there."""
    near = plan() if near is None else np.asarray(near, float)
    rng, best = np.random.default_rng(0), None
    for k in range(6):
        q = near + (rng.uniform(-8, 8, 6) * DEG if k else 0.0)
        for _ in range(60):
            q7 = np.vstack([q, q + 1e-6 * np.eye(6)])
            Ts = cameras_at(q7, at, mount)
            e = _apart(Ts[0], T)
            if np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-6:
                break
            J = np.stack([(e - _apart(t, T)) / 1e-6 for t in Ts[1:]], axis=1)
            d = J.T @ np.linalg.solve(J @ J.T + 1e-7 * np.eye(6), e)
            q = q + d * min(1.0, 0.2 / max(1e-9, np.abs(d).max()))
        else:
            if np.linalg.norm(e[:3]) > 1e-4 or np.linalg.norm(e[3:]) > 1e-3:
                continue
        q = near + (q - near + math.pi) % (2 * math.pi) - math.pi
        if (np.abs(q) > model.LIMIT + 0.5 * DEG).any():
            continue
        far = float(np.abs(q - near).max())
        if best is None or far < best[0] - 1e-6:
            best = far, q
    return None if best is None else best[1]


def parts(q, at=None) -> np.ndarray:
    """(..., 8, 3): points along the arm on the table: its six joints, the camera, the fingertips."""
    pos, yaw = at or base()
    q = np.asarray(q, float)
    R, p = model.frames(q)
    tip = p[..., 5, :] + R[..., 5, :, :] @ np.array([0, 0, model.TIP_CLOSED])
    return np.concatenate([np.concatenate([p, tip[..., None, :]], -2) @ model.rz(yaw).T + pos, cameras_at(q, (pos, yaw))[..., None, :3, 3]], -2)


def how_wrong(found: boardfind.Found, q, n: int = 60) -> float:
    """m: 19 times of 20 no part of the arm is farther than this from where ``q`` has it, given how well the camera's place, the base's place
    and the camera's seat in its holder are known."""
    from edwin_sim.gen3lite_camera import camera_on_gripper

    rng, (pos, yaw), M, out = np.random.default_rng(0), base(), camera_on_gripper()["T"], []
    here = parts(q)
    for _ in range(n):
        d = np.r_[rng.normal(0, found.within[1] * DEG / 2 / math.sqrt(3), 3), rng.normal(0, found.within[0] / 2 / math.sqrt(3), 3)]
        m = np.r_[rng.normal(0, HELD_OFF[1] / math.sqrt(3), 3), rng.normal(0, HELD_OFF[0], 3)]
        at = pos + np.r_[rng.normal(0, BASE_OFF[0], 2), rng.normal(0, BASE_OFF[1])], yaw + rng.normal(0, BASE_OFF[2])
        x = joints(boardfind.turned(found.T, d), q, at, boardfind.turned(M, m))
        if x is not None:
            out.append(np.linalg.norm(parts(x, at) - here, axis=1).max())
    return float(np.percentile(out, 95)) if len(out) > n / 2 else math.inf


# ====================================================================== what's kept of it
@dataclass
class Kept:
    """Arm 1 as it was placed: what its picture said, how it stands, when."""

    found: boardfind.Found
    q: np.ndarray
    wrong: float
    fingers: str
    scene: str
    when: str

    def save(self, rgb=None):
        f = self.found
        d = {"what": "arm 1 as it was placed, from its own camera's picture (edwin_real/eye.py)", "scene": self.scene, "fingers": self.fingers, "when": self.when,
             "q_deg": np.round(np.degrees(self.q), 2).tolist(), "wrong_mm": round(1000 * self.wrong, 1), "camera_at": np.round(f.T, 6).tolist(),
             "fov_deg": round(f.fov, 4), "lens_px": np.round(f.lens, 3).tolist(), "size": list(f.size),
             "camera_within": [round(1000 * f.within[0], 1), round(f.within[1], 2)], "lines_met": round(f.met, 3), "off_px": round(f.off_px, 3)}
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
    """How arm 1 was placed last, or None: it wasn't, or somebody said it isn't there any more (``arm1 off``)."""
    try:
        with open(_file()) as f:
            d = json.load(f)
    except OSError:
        return None
    try:
        found = boardfind.Found(np.array(d["camera_at"]), d["fov_deg"], (d["camera_within"][0] / 1000, d["camera_within"][1]), d["lines_met"], d["off_px"],
                                tuple(d["size"]), tuple(d["lens_px"]))
        return Kept(found, np.radians(d["q_deg"]), d["wrong_mm"] / 1000, d["fingers"], d["scene"], d["when"])
    except (KeyError, TypeError, ValueError):
        raise Refused(f"{_file()} can't be read: place arm 1 again, ./edwin arm1 tictactoe") from None


def off() -> str:
    """Stop watching. Where arm 1 was stays known: the other arms still keep away from there."""
    was = kept()
    if was is None:
        return "arm 1 wasn't being watched"
    os.replace(_file(), _file() + ".off")
    return (f"arm 1 isn't watched any more. The other arms still keep away from where it stood ({was.when}): if somebody moved it, place it again "
            f"before anything moves: ./edwin arm1 {was.scene}")


def folded() -> str:
    """Somebody folded arm 1 back as it was before it stood up: the way back to ``table: square``. Its joints can't be read, so it's their word."""
    from edwin_real import others, seats
    from edwin_sim import three_arms

    serial = seats.serial_at("gen3_lite", SEAT)
    if serial is None:
        raise Refused("arm 1 has no seat (seats.json), so the other arms couldn't be told where it is")
    q = next(iter(three_arms.still("square").values()))[2]
    if kept() is not None:
        off()
    others.saw(serial, SimpleNamespace(q=q, grip=1.0), f"{time.strftime('%Y-%m-%d %H:%M')}, folded by hand, on somebody's word")
    return ("arm 1 is taken as folded again, the way it was: joints " + ", ".join(f"{v:.0f}" for v in np.degrees(q)) + ". It isn't watched, and the other arms keep "
            "10 cm away from there: if it's folded another way, nothing may move")


def modes(seats) -> dict:
    """What ``cameras.Cameras`` is told: arm 1's camera gives bigger pictures, if arm 1 is the one that only looks here."""
    from edwin_real.place import _table

    return {SEAT: MODE} if SEAT in seats and str(_table().get("table") or "").startswith("square") else {}


# ====================================================================== what it must see
def scenes() -> tuple:
    from edwin_sim import three_arms

    return tuple(three_arms.data(TABLE)["eye"]["looks"])


def stand(scene: str):
    from edwin_game.board import stand_in

    return stand_in(scene, {"robot": "gen3_lite", "arms": 3, "table": TABLE})


def player() -> int:
    from edwin_sim import three_arms

    return next(int(p) for p, e in three_arms.data(TABLE)["players"].items() if e.get("eye"))


def hidden(fingers: str):
    """For ``boardfind``: which points of its picture its own fingers cover."""
    from edwin_sim import eyecut

    return lambda uv, size: eyecut.covered(uv, size, fingers, 0.02)


class What:
    """One board: its lines, its corners, what player 4 must see of it."""

    def __init__(self, scene: str, t=None):
        from edwin_sim import eyecut

        self.scene, self.t = scene, t or stand(scene)
        self.lines, self.corners = boardfind.grid_lines(self.t), eyecut.corners(self.t)
        self.must = eyecut.must_see(self.t, player())


# ====================================================================== placing it
@dataclass
class Says:
    """What one picture says of how arm 1 stands."""

    fits: bool
    words: list
    found: boardfind.Found | None = None
    q: np.ndarray | None = None


def turns(q, q_plan=None, least: float = 1.0) -> list[str]:
    """Which joints to turn, the worst first, and which way, in words of somebody who stands behind arm 1 and looks at the board."""
    from edwin_sim import three_arms

    q, want = np.asarray(q, float), plan() if q_plan is None else np.asarray(q_plan, float)
    pos, _ = base()
    ahead = -pos / np.linalg.norm(pos[:2]) * [1, 1, 0]
    side = {}
    for a in three_arms.ARMS:                                    # the arm on each hand of somebody who stands there
        p = three_arms.stands(a, TABLE)[0] - pos
        side[int(np.sign(ahead[0] * p[1] - ahead[1] * p[0]))] = side.get(int(np.sign(ahead[0] * p[1] - ahead[1] * p[0]))) or three_arms.real_number(a, TABLE)
    left = np.array([-ahead[1], ahead[0], 0.0])
    names = {1: f"toward arm {side.get(1)}", -1: f"toward arm {side.get(-1)}"}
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
                (abs(v @ left), names[1 if v @ left > 0 else -1])]
        ways.sort(reverse=True)
        said = " and ".join(w for x, w in ways[:2] if x > 0.45 * ways[0][0])
        out.append(f"joint {i + 1}, {NAMES[i]}: {_deg(d)}, so that the fingertips go {said}")
    return out


def _deg(a: float) -> str:
    n = round(abs(a) / DEG)
    return f"{n} degree{'s' * (n != 1)}"


class Placing:
    """Picture after picture, how arm 1 stands and what to turn. ``see`` a picture; once ``Says.fits`` held for a while, ``keep``."""

    def __init__(self, scene: str, fingers: str | None = None):
        self.fingers = fingers or fingers_now()
        self.what = {s: What(s) for s in scenes()}
        if scene not in self.what:
            raise Refused(f"no board {scene} on this table: there is {', '.join(self.what)}")
        self.scene, self.q_plan, self.last = scene, plan(), None
        self.T_plan = cameras_at(self.q_plan)
        self.turned = bool(self.T_plan[2, 1] < 0)               # its picture is shown the right way up
        self.k, self.since, self.first = 0, None, None

    def find(self, rgb) -> boardfind.Found:
        """Where the camera is: near where it just was, else anywhere around the plan. Raises ``NotFound``."""
        w = self.what[self.scene]
        if self.last is not None:
            try:
                return boardfind.follow(rgb, w.lines, self.last, 60, hidden(self.fingers))
            except boardfind.NotFound:
                self.last = None
        wide = (6.0, 12.0)[self.k % 2]                          # the joints this far off the plan, a try each
        self.k += 1
        rng = np.random.default_rng(self.k)
        Ts = cameras_at(np.vstack([self.q_plan, self.q_plan + rng.uniform(-wide, wide, (5000 if wide < 10 else 12000, 6)) * DEG]))
        return boardfind.find(rgb, w.lines, self.T_plan, places=Ts, hidden=hidden(self.fingers), seed=self.k)

    def see(self, rgb) -> Says:
        try:
            f = self.find(rgb)
        except boardfind.NotFound as e:
            self.last = self.first = None
            return Says(False, [f"{e}. Nothing on the board's cells yet, no hand in front of it", "turn the arm until the board fills the green outline"])
        self.last = f
        q = joints(f.T, self.q_plan)
        if q is None or np.abs(q - self.q_plan).max() > TOO_FAR:
            self.first = None
            return Says(False, ["the board is there, but arm 1 can't stand like that from where it's bolted, or it holds its hand there another way: start "
                                "from the plan's pose, joint by joint"], f, q)
        no = self.misses(f)
        far = float(np.linalg.norm(parts(q) - parts(self.q_plan), axis=1).max())
        if far > NEAR_PLAN:
            no.append(f"it stands {1000 * far:.0f} mm off its plan somewhere ({1000 * NEAR_PLAN:.0f} at most: the other arms' moves were checked around the plan)")
        if no:
            self.first = None
            return Says(False, [*no, *turns(q, self.q_plan)], f, q)
        now = time.monotonic()
        if self.first is None or boardfind.moved(self.first[0], f, self.what[self.scene].corners) > STILL_PX:
            self.first = f, now
        rest = turns(q, self.q_plan)
        return Says(True, ["it fits: let go of it, slowly" + (f" (it could still be nearer the plan: {rest[0]})" if rest else "")], f, q)

    def still(self) -> bool:
        return self.first is not None and time.monotonic() - self.first[1] >= STILL_S

    def misses(self, f: boardfind.Found) -> list[str]:
        """What it must see and doesn't, in words: both boards, and player 4's cubes."""
        from edwin_sim import eyecut

        out = []
        for s, w in self.what.items():
            uv = f.pixels(w.must)
            m = ROOM * f.size[1]
            gone = (uv < m).any(1) | (uv > np.array(f.size) - m).any(1)
            behind = eyecut.covered(uv, f.size, self.fingers, ROOM)
            name = {"tictactoe": "the 3x3", "tictactoe4": "the 4x4"}.get(s, s)
            if gone.any():
                out.append(f"part of {name} or of player {player()}'s cubes is out of its picture")
            elif behind.any():
                out.append(f"its fingers hide part of {name} or of player {player()}'s cubes")
        return out

    def keep(self, says: Says, rgb=None, write: bool = True) -> Kept:
        k = Kept(says.found, says.q, how_wrong(says.found, says.q), self.fingers, self.scene, time.strftime("%Y-%m-%d %H:%M"))
        if write:
            from edwin_real import others, seats

            serial = seats.serial_at("gen3_lite", SEAT)
            if serial is None:
                raise Refused("arm 1 has no seat (seats.json), so the other arms couldn't be told where it stands. It keeps its seat with its power off: give it back")
            others.saw(serial, SimpleNamespace(q=k.q, grip=float(self.fingers == "closed")), f"{k.when}, by its own camera")
            k.save(rgb)
        return k

    # ---- for people ----------------------------------------------------------------------------------------------------
    def drawn(self, rgb, says: Says | None = None, wide: int = 1280) -> np.ndarray:
        """Its picture the right way up, the outline the board must fill in green, the board as it was found in yellow."""
        from PIL import Image, ImageDraw

        h0, w0 = rgb.shape[:2]
        w, h = wide, wide * h0 // w0
        im = Image.fromarray(rgb).resize((w, h))
        c, d = self.what[self.scene].corners, ImageDraw.Draw(im)
        plan_ = boardfind.Found(self.T_plan, boardfind.FOV, (0, 0), 0, 0, (w, h))
        loop = lambda p: [tuple(x) for x in np.vstack([p, p[:1]])]                                           # noqa: E731
        d.line(loop(plan_.pixels(c)), fill=(40, 220, 80), width=5)
        if says is not None and says.found is not None:
            d.line(loop(says.found.pixels(c) * w / w0), fill=(255, 220, 40), width=3)
        a = np.asarray(im)
        return a[::-1, ::-1] if self.turned else a


# ====================================================================== watching it
class Watch:
    """Arm 1's camera while others move. ``take``: f() -> ``cameras.Shot`` of its camera."""

    def __init__(self, kept: Kept, what: What, take):
        self.kept, self.what, self.take, self.last = kept, what, take, None

    def look(self):
        """Its picture, now, if the board is still where it was when arm 1 was placed. Raises ``Refused``: nobody moves."""
        try:
            shot = self.take()
        except CameraError as e:
            raise Refused(f"arm 1's camera gives no picture ({e}): whether arm 1 still stands there isn't known, so nobody moves") from None
        self.check(shot.rgb)
        return shot

    def check(self, rgb) -> float:
        again = f"Look at arm 1, then place it again: ./edwin arm1 {self.what.scene}"
        try:
            self.last = boardfind.shifted(rgb, self.what.lines, self.kept.found, self.what.corners, SHIFT)
        except boardfind.NotFound:
            raise Refused(f"arm 1's camera doesn't see the board where it was: arm 1 has moved, or something stands in front of its camera. Nobody moves. {again}") from None
        if self.last > SHIFT:
            f = self.kept.found
            mm = 1000 * self.last * float(np.linalg.norm(f.T[:3, 3] - self.what.corners.mean(0))) / boardfind.focal(f.fov, 1080)
            raise Refused(f"the board has shifted in arm 1's picture, by about {mm:.0f} mm on the table: arm 1 has sunk or was pushed, or the board was. Nobody "
                          f"moves. {again}")
        return self.last

    def picture(self, rgb, player_: int, size: tuple) -> tuple[np.ndarray, dict]:
        """(what the player gets: cut around the board, straight; what to write down with it)."""
        from edwin_sim import eyecut

        f = self.kept.found
        k = rgb.shape[0] / f.size[1]
        out, T, fov = eyecut.cut(rgb, f.T, f.fov, self.what.t, player_, size, tuple(k * v for v in f.lens))
        return out, {"camera_at": np.round(T, 5).tolist(), "fov_deg": round(fov, 3), "board_shift_px": round(float(self.last or 0.0), 2)}


def before_moving(say=print):
    """For one command that moves an arm: if arm 1 was placed, it has to stand there still. Raises ``Refused``."""
    k = kept()
    if k is None:
        return
    from edwin_real import camlook

    say("(arm 1's camera: is it still where it was placed?)")
    try:
        Watch(k, What(k.scene), lambda: camlook.one(SEAT, keep_it=False)[0]).look()
    except Refused as e:
        raise Refused(f"{e}. If the marks' sheet or something else has to lie on the board: ./edwin arm1 off, and place arm 1 again after") from None


# ====================================================================== the command
PAGE = """<!doctype html><meta charset="utf-8"><title>arm 1</title>
<style>body{margin:0;background:#111;color:#eee;font:22px/1.4 sans-serif}img{width:100%;max-width:1280px;display:block;margin:auto}
#w,#w2{max-width:1240px;margin:12px auto;padding:0 20px}#w p{margin:4px 0}.ok{color:#5e5;font-weight:700}small{color:#999}</style>
<img id="i"><div id="w"></div><div id="w2"><small>Arm 1 only looks: WHO.</small></div>
<script>
const i=document.getElementById('i'),w=document.getElementById('w');
async function go(){try{const r=await fetch('/says');const s=await r.json();w.replaceChildren();
for(const x of s.words){const p=document.createElement('p');p.textContent=x;if(s.fits)p.className='ok';w.append(p)}
const m=document.createElement('small');m.textContent='green: where the board must be. yellow: where it is. '+s.more;w.append(m);
i.src='/picture.jpg?'+Date.now()}catch(e){w.textContent='the command has ended'}setTimeout(go,400)}go()
</script>"""


def _who() -> str:
    from edwin_game import players

    return players.who_does_what(player(), {"robot": "gen3_lite", "arms": 3, "table": TABLE})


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
                body, kind = {"/": (PAGE.replace("WHO", _who()).encode(), "text/html; charset=utf-8"), "/says": (json.dumps(page.says).encode(), "application/json"),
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


def place(scene: str, fingers: str | None = None, pretend: bool = False, port: int = PORT, once: bool = False, say=print, camera=None) -> int:
    """The command: shows and says until arm 1 stands where it must, keeps it, and goes on watching until Ctrl+C. ``once``: ends when it's kept."""
    p = Placing(scene, fingers)
    cams = camera or open_camera(pretend)
    if pretend and camera is None:                               # a pretend arm 1, a little off its plan
        from edwin_real.pretendcam import Paper

        q = p.q_plan + np.array([1.5, -1.0, 1.0, -2.0, 1.0, 2.0]) * DEG
        cams.tell(SEAT, eye_photo(Paper(p.what[scene].t), q, cams.size(SEAT), p.fingers))
    page = Page(port)
    say(f"arm 1's picture: http://localhost:{page.port}. Its fingers are {p.fingers} (--fingers {'open' if p.fingers == 'closed' else 'closed'} if not). Its power stays "
        "off. Hold it, and turn it until the board fills the green outline. Ctrl+C ends.")
    done, told, more = None, None, ""
    try:
        while True:
            shot = cams.take(SEAT)
            says = p.see(shot.rgb)
            if done is not None and says.found is not None and boardfind.moved(done.found, says.found, p.what[scene].corners) > SHIFT:
                say("it has moved since it was kept: not counted any more")
                done, more = None, "It moved since it was kept."
            if done is None and says.fits and p.still():
                done = p.keep(says, shot.rgb, write=not pretend)
                more = (f"Kept at {done.when}: the camera to within {1000 * done.found.within[0]:.0f} mm and {done.found.within[1]:.1f} degrees, the arm to within "
                        f"{1000 * done.wrong:.0f} mm.")
                say(("(pretend: nothing is written) " if pretend else "") + more + " If it sinks or somebody pushes it, no arm moves until it's placed again.")
            page.show(p.drawn(shot.rgb, says), says if done is None else Says(True, ["arm 1 is placed. " + more]), more)
            if done is None and says.words[:2] != told:
                told = says.words[:2]
                say("  " + "; ".join(says.words[:3]))
            if done is not None and once:
                return 0
    except KeyboardInterrupt:
        say("ended: arm 1 is placed" if done is not None else "ended: arm 1 is NOT placed")
        return 0 if done is not None else 1
    finally:
        page.close()
        if camera is None:
            cams.close()


def eye_photo(paper, q, size: tuple, fingers: str, blocks: dict = {}, spots: dict = {}, colours: dict = {}) -> tuple:
    """What a pretend camera is told (``Cameras.tell``) so that it shows what arm 1's sees with joints ``q``."""
    from edwin_real.pretendcam import cubes
    from edwin_sim import eyecut

    T = cameras_at(q)
    return "photo", paper, T, boardfind.FOV, cubes(blocks, spots, colours, T, size, boardfind.FOV), eyecut.fingers_hide(fingers)
