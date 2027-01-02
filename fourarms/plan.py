"""How an arm makes a move on this table, worked out whole before anything moves: which arm, which cube, how the hand leans, the way there and back.

    m = Mover()                                          # arms 2, 3 and 4 play, arm 1 stands still (Mover(helped=False): the four play)
    way = m.put(2, "C5", where)                          # one of seat 2's cubes goes there. where: {cube: pocket}, the 20 of them
    way.arm, way.cube, way.start, way.end, way.seconds
    for leg in way.legs: leg.t, leg.q, leg.then          # joint angles (rad) every 10 ms, then what the fingers do (``Leg``)
    m.move("blue7", "A2", where)                         # a cube on the board to another pocket, or back to a waiting one
    NoWay                                                # raised, with the reason, when there's none. Nothing is ever half planned

An arm waits where its camera sees the whole board, its fingers open. A move starts and ends there: over the cube, down, close, up, over the pocket,
down, let go 5 mm over the table, up, back, open. The pocket's slopes straighten the cube. Of the ways to hold one, the hand takes one that leaves it
turned as it waits (``SPIN``). ``touch``: before it goes back, the closed fingertips come down on the cube's top, which settles one that hangs on an
edge. Only for who asks.

A pocket near the arm's base is reached by a hand that points straight down; a far one only by a hand that leans outward. So the hand may lean one
way to take a cube and another to put it down: the cube is then let go tilted, its underside over the middle of the pocket. Simulated drops, turned up
to 9 degrees, tilted up to 20: let go 1 to 4 mm off, all 1,152 sit by themselves; 5 mm off, 278 of 288, and a touch settles nearly all
the others.

Checked at every step: the arm's links, its camera and its holder, and the cube it holds, against the table, the grid, every cube, the other arms
where they stand, and the arm itself. In MuJoCo, on convex shapes. Metres and radians here; the board's names and millimetres are ``board.py``'s.
"""

from __future__ import annotations

import functools
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from fourarms import arm as A
from fourarms.board import BASE_UP, BASES, CELLS, CUBE, GRID, GRID_HIGH, HOME, POCKETS, SEATS

DEG = math.pi / 180.0
SIDE = CUBE / 1000.0
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "poses.json"), encoding="utf-8") as _f:
    POSES = json.load(_f)

# ---- the arm's own limits (Kinova's guide, tables 16 and 25 to 27; for joint 3 it gives two numbers that don't agree: the lower one)
SPEED = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.57])            # rad/s
ACCEL = np.array([1.0, 0.5, 0.4, 1.0, 10.0, 10.0])           # rad/s2
HAND_SPEED = 0.25                                            # m/s, at the gripper's centre
USE = 0.95                                                   # the share of them a move uses
CENTRE = 0.130                                               # m, the last joint to the gripper's centre

# ---- the move
TIP_GAP = 0.010            # m: the fingertips stop this far over the table: 3 mm over the grid
SIDE_GAP = 0.006           # m: the fingers open this much wider than the cube, each side: half of what's free between two cubes
LIFT = 0.060               # m: a cube travels with its underside this high: the others' tops are at 35
DROP = 0.005               # m: it's let go this high over the table
TOUCH = 0.0355             # m: how low the closed fingertips come on it: 0.5 mm over the top of a cube that sits
SPIN = 60.0 * DEG, 105.0 * DEG, math.inf                     # how far joints 4 and 6 turn from how they are where the arm waits: the first that leaves a way
#   (a cube can be held two ways, half a turn apart: in the other one the camera goes round, down and up again.)
TIP_HALF = 0.012           # m: half a fingertip's width, across the opening
TOUCH_AT = (-0.012, 0.008) # m: a leaning hand touches with the edge of its fingertips: once near the arm, once farther out
SLOW = (0.035, 0.10)       # m, m/s: the hand no faster than that so near a cube
LEANS = tuple(v * DEG for v in POSES["leans_deg"])           # what a hand may lean, outward
TILT = POSES["tilt_deg"] * DEG                               # the most a cube may be tilted when it's let go
NOT = {tuple(v) for v in POSES["not_deg"]}                   # (taking, putting down): a pair where one drop of 32 stayed on an edge
AHEAD = 0.006              # m: the fingers are closer together toward the hand, so they hold a cube by its top edges: a leaning hand takes it
#                                 a little farther out, or it swings (seen in physics from 13 degrees on)

# ---- how much air each kind of pair keeps (m)
AIR = {"table": 0.0015, "grid": 0.002, "cube": 0.0025, "self": 0.0065, "held": 0.0015}
NEAR_ARM, NEAR_STILL = 0.025, 0.100                          # an arm that plays, and arm 1, whose place is only known from its picture
MORE_AIR = (0.035, 0.015, 0.003)                             # over that: the first that leaves a way
LIMITS = 3.3 * DEG                                           # kept off every joint's limit
STEP = 0.03                                                  # rad between the checked poses of a way


class NoWay(Exception):
    """No way found for this move, and why. Nothing moved."""


@dataclass
class Leg:
    """One motion from stop to stop."""

    name: str
    t: np.ndarray                  # s
    q: np.ndarray                  # (n, 6), rad
    then: float | None = None      # what the fingers do at its end: the driven joint's angle (rad), or None. ``ratio`` turns it into Kinova's 0 to 1


@dataclass
class Way:
    arm: int
    cube: str
    start: str
    end: str
    legs: list
    fingers: float                 # the driven finger joint's angle at the start (rad)
    held: tuple                    # (position, rotation) of the cube in the gripper's frame while it's held
    lean: tuple                    # (taking, putting down), rad
    spins: bool = False            # the camera goes round: there was no way without that

    @property
    def seconds(self) -> float:
        return float(sum(leg.t[-1] for leg in self.legs))


@dataclass
class Standing:
    """An arm that doesn't move now. ``fingers``: the driven joint's angle. ``keep``: how far another arm stays from it (m). ``camera``: how its camera
    leans (``arm.mount``)."""

    q: np.ndarray
    keep: float = NEAR_ARM
    fingers: float = A.GRIP_OPEN
    camera: float = A.LEANING


def ratio(g: float) -> float:
    """Kinova's gripper position (0 open, 1 closed) for the driven finger joint's angle."""
    return float((A.GRIP_OPEN - g) / (A.GRIP_OPEN - A.GRIP_CLOSED))


def base(arm: int, up: float = BASE_UP) -> tuple:
    """(position (m), turn (rad)) of an arm's base, ``up`` mm over the table."""
    x, y, turn = BASES[arm]
    return np.array([x, y, up]) / 1000.0, turn * DEG


def pose(what: str, arm: int) -> np.ndarray:
    """``look`` (where it waits too), ``still``, ``aside``...: that arm's joint pose (rad), from ``poses.json``."""
    return np.array(POSES[what][str(arm)], float) * DEG


def at(pocket: str, z: float = 0.0) -> np.ndarray:
    x, y = POCKETS[pocket]
    return np.array([x / 1000.0, y / 1000.0, z])


# ---- turns -------------------------------------------------------------------------------------------------------------
def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _about(axis, a):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def _rotvec(R):
    import mujoco

    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, np.array(A.quat(R)), 1.0)
    return v


def hand(yaw: float, lean: float = 0.0, out: float = 0.0) -> np.ndarray:
    """The gripper's turn: pointing down, its camera's side (x) toward ``yaw``, the fingers opening square to it; leaning by ``lean`` about the line
    through the two fingertips, so that they point toward ``out`` as well as down (``yaw`` is then ``out`` or half a turn from it)."""
    if not lean:
        c, s = math.cos(yaw), math.sin(yaw)
        x, z = np.array([c, s, 0.0]), np.array([0.0, 0.0, -1.0])
        return np.column_stack([x, np.cross(z, x), z])
    s = 1.0 if math.cos(yaw - out) > 0 else -1.0
    u, up = np.array([math.cos(out), math.sin(out), 0.0]), np.array([0.0, 0.0, 1.0])
    z = math.sin(lean) * u - math.cos(lean) * up
    x = s * (math.cos(lean) * u + math.sin(lean) * up)
    return np.column_stack([x, np.cross(z, x), z])


# ---- the fingers -------------------------------------------------------------------------------------------------------
class Fingers:
    """The gap between the two fingertips and where they are, from their solid shapes, for the driven joint's angle."""

    ANGLES = np.linspace(A.GRIP_CLOSED, A.GRIP_OPEN, 43)
    Z = np.arange(0.120, 0.1601, 0.002)

    @classmethod
    @functools.lru_cache(maxsize=1)
    def _points(cls):
        """{angle: {finger part: its points in the gripper's frame}}."""
        import mujoco

        m = A.spec(camera=False, drawn=False).compile()
        d = mujoco.MjData(m)
        home, out = m.body(A.HAND).id, {}
        parts = [g for g in range(m.ngeom) if m.geom_contype[g] and "finger" in m.body(m.geom_bodyid[g]).name]
        for a in cls.ANGLES:
            for n, v in zip(A.FINGERS, A.finger_angles(a)):
                d.qpos[m.joint(n).qposadr[0]] = v
            mujoco.mj_kinematics(m, d)
            out[a] = {}
            for g in parts:
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
                out[a][m.body(m.geom_bodyid[g]).name] = (w - d.xpos[home]) @ d.xmat[home].reshape(3, 3)
        return out

    @classmethod
    @functools.lru_cache(maxsize=1)
    def _table(cls):
        """(gap[angle, height], the lowest point[angle])."""
        from scipy.spatial import ConvexHull

        gap, tip = np.full((len(cls.ANGLES), len(cls.Z)), np.nan), np.zeros(len(cls.ANGLES))
        for i, a in enumerate(cls.ANGLES):
            face = {}
            for n in ("right_finger_dist_link", "left_finger_dist_link"):
                p = cls._points()[a][n]
                tip[i] = max(tip[i], p[:, 2].max())
                eq = ConvexHull(p).equations
                for k, z in enumerate(cls.Z):                # the shape cut by the line x = 0, height z: its two ends
                    b, up, dn = eq[:, 2] * z + eq[:, 3], eq[:, 1] > 1e-9, eq[:, 1] < -1e-9
                    hi, lo = np.min(-b[up] / eq[up, 1]), np.max(-b[dn] / eq[dn, 1])
                    if lo <= hi:
                        face[(n[0], k)] = (lo, hi)
            for k in range(len(cls.Z)):
                if ("r", k) in face and ("l", k) in face:
                    gap[i, k] = face[("l", k)][0] - face[("r", k)][1]
        return gap, tip

    @classmethod
    @functools.lru_cache(maxsize=16)
    def low(cls, lean: float, upto: float = 0.6) -> float:
        """How far under the gripper's frame the fingers reach when it leans, the driven joint anywhere from 0 to ``upto``."""
        return max(float((p[:, 2] * math.cos(lean) + np.abs(p[:, 0]) * math.sin(lean)).max())
                   for a, parts in cls._points().items() if -0.02 <= a <= upto for p in parts.values())

    @classmethod
    def angle_for(cls, width: float, z_lo: float, z_hi: float) -> float:
        """The driven joint's angle whose narrowest gap over these heights of the gripper's frame is ``width``."""
        gap = cls._table()[0]
        k = [i for i, z in enumerate(cls.Z) if z_lo - 1e-9 <= z <= z_hi + 1e-9] or [int(np.argmin(np.abs(cls.Z - (z_lo + z_hi) / 2)))]
        narrow = np.array([np.nanmin(gap[i, k]) if not np.all(np.isnan(gap[i, k])) else np.nan for i in range(len(cls.ANGLES))])
        ok = ~np.isnan(narrow)
        return float(np.interp(width, narrow[ok], cls.ANGLES[ok]))


@dataclass(frozen=True)
class Grasp:
    """How a hand that leans so much holds a cube: its frame this far from the cube's middle, along the hand, and the fingers."""

    lean: float
    up: float
    ahead: float                   # m: how much farther out than the cube's middle
    open: float                    # rad, the driven finger joint
    hold: float


@functools.lru_cache(maxsize=16)
def grasp(lean: float = 0.0, gap: float = TIP_GAP, wide: float = SIDE_GAP) -> Grasp:
    h = SIDE
    top = float(Fingers._table()[1][(Fingers.ANGLES >= 0) & (Fingers.ANGLES <= 0.6)].max())           # the fingertips' lowest point, open or closed
    up = (Fingers.low(round(lean, 6)) + gap - h / 2) / math.cos(lean) if lean else top + gap - h / 2
    half = h / 2 / math.cos(lean) - h / 2 * math.tan(lean)                                             # the part of the cube's side the fingers face
    z = (max(up - half, 0.120), min(up + half, top - 0.004))
    return Grasp(lean, up, h / 2 * math.tan(lean) + AHEAD * min(1.0, lean / DEG / 10) if lean else 0.0,
                 Fingers.angle_for(h + 2 * wide, *z), Fingers.angle_for(h, *z))


# ---- the joints for a place of the hand --------------------------------------------------------------------------------
class IK:
    """Damped least squares on the six joints, in the arm's base frame."""

    def __init__(self):
        import mujoco

        self.mj = mujoco
        self.m = A.spec(camera=False, drawn=False).compile()
        self.d = mujoco.MjData(self.m)
        self.hand = self.m.body(A.HAND).id
        self.lo, self.hi = self.m.jnt_range[:6, 0].copy(), self.m.jnt_range[:6, 1].copy()

    def fk(self, q):
        """(position, rotation) of the gripper's frame."""
        self.d.qpos[:6] = q[:6]
        self.mj.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.hand].copy(), self.d.xmat[self.hand].reshape(3, 3).copy()

    def solve(self, pos, R, seed, iters=80):
        """The joint angles that put the gripper's frame at (pos, R), from ``seed``: (q, how far off (m), how far turned (rad))."""
        lo, hi = self.lo + LIMITS + 1e-3, self.hi - LIMITS - 1e-3
        q = np.clip(np.asarray(seed, float)[:6], lo, hi)
        jp, jr, w = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv)), 0.25                          # w: the metres a radian counts for
        pe = re = 1e9
        for _ in range(iters):
            p, Rq = self.fk(q)
            ep, er = pos - p, _rotvec(R @ Rq.T)
            pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if pe < 5e-5 and re < 5e-4:
                break
            self.mj.mj_comPos(self.m, self.d)
            self.mj.mj_jac(self.m, self.d, jp, jr, p, self.hand)
            J, e = np.vstack([jp[:, :6], w * jr[:, :6]]), np.r_[ep, w * er]
            lam = 1e-3 + 0.05 * float(np.linalg.norm(e))
            dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
            q = np.clip(q + dq * min(1.0, 0.35 / max(float(np.max(np.abs(dq))), 1e-9)), lo, hi)
        return q, pe, re


# ---- one arm's ways ----------------------------------------------------------------------------------------------------
class Planner:
    """One arm among what stands around it. ``bases``: {arm: (position, turn)}; ``standing``: {arm: Standing} of the others. ``more_no``: one more
    thing to ask about a pose, f(q) -> a reason or '' (the real arms' guards). ``wait``: where its moves end, its fingers open (default: where it looks
    from)."""

    def __init__(self, arm: int, bases: dict | None = None, standing: dict | None = None, wait=None, grid: bool = True, more_no=None):
        import mujoco

        self.mj, self.id, self.more_no = mujoco, arm, more_no
        bases = bases or {a: base(a) for a in SEATS}
        self.pos, self.turn = np.asarray(bases[arm][0], float), float(bases[arm][1])
        self.R = _rz(self.turn)
        self.wait = pose("look", arm) if wait is None else np.asarray(wait, float)
        self.standing = standing if standing is not None else {a: Standing(pose("look", a)) for a in SEATS if a != arm}
        self.out = round(math.atan2(-self.pos[1], -self.pos[0]) / (math.pi / 2)) * math.pi / 2         # outward: over the board's middle
        self.ik = IK()
        self.lo, self.hi = self.ik.lo + LIMITS, self.ik.hi - LIMITS
        self.air, self.more = MORE_AIR[-1], 0.0
        self._ends: dict = {}
        self._build(bases, grid)
        self.look_at({})
        self.hold(None)

    # ---- the model ----
    def _build(self, bases, grid):
        mj = self.mj
        spec = A.spec(drawn=False)
        spec.option.disableflags |= mj.mjtDisableBit.mjDSBL_EQUALITY
        wb = spec.worldbody
        root = next(b for b in spec.bodies if b.name == "base_link")
        root.pos, root.quat = list(self.pos), A.quat(self.R)
        for b in spec.bodies:                                              # bits: 1 the arm, 2 what's around it, 4 the cube it holds
            for g in b.geoms:
                if g.contype or g.conaffinity:
                    g.contype, g.conaffinity, g.margin = 1, 1 | 2, 0.015

        def box(to, name, half, pos=(0, 0, 0)):
            g = to.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, size=list(half), pos=list(pos))
            g.contype, g.conaffinity, g.group = 2, 0, 4
            return g

        box(wb, "the table", (0.9, 0.9, 0.015), (0, 0, -0.015))
        if grid:
            o, a, h = GRID["outline"]["out"] / 1000, GRID["outline"]["arm"] / 1000, GRID_HIGH / 2000
            box(wb, "the grid", (o, a, h), (0, 0, h))
            box(wb, "the grid ", (a, o, h), (0, 0, h))
        for k, s in self.standing.items():
            self._stand(spec, k, bases[k], s)
        for i in range(len(HOME)):
            b = wb.add_body(name=f"cube {i}", mocap=True, pos=[0, 0, -20])
            box(b, f"cube {i}", (SIDE / 2,) * 3)
        for i in range(len(HOME), len(POCKETS)):                           # more than there are: "every pocket full" is asked on paper
            b = wb.add_body(name=f"cube {i}", mocap=True, pos=[0, 0, -20])
            box(b, f"cube {i}", (SIDE / 2,) * 3)
        held = next(b for b in spec.bodies if b.name == A.HAND).add_body(name="held")
        g = held.add_geom(name="held", type=mj.mjtGeom.mjGEOM_BOX, size=[SIDE / 2] * 3)
        g.mass, g.contype, g.conaffinity, g.margin = 1e-3, 4, 3, 0.015
        for o in (A.HAND, "camera_link", *(b.name for b in spec.bodies if "finger" in b.name)):
            spec.add_exclude(bodyname1="held", bodyname2=o)
        m = self.m = spec.compile()
        self.d = mj.MjData(m)
        np.maximum.at(m.body_margin, m.geom_bodyid, m.geom_margin)         # whole bodies are sorted out by their own margin first
        self.qa = [int(m.joint(n).qposadr[0]) for n in A.JOINTS]
        self.fa = [int(m.joint(n).qposadr[0]) for n in A.FINGERS]
        self.held_body, self.held_geom = m.body("held").id, m.geom("held").id
        self.cube_mocap = [int(m.body_mocapid[m.body(f"cube {i}").id]) for i in range(len(POCKETS))]
        self.cube_names: list = []

        kind, self.link, part = np.empty(m.ngeom, object), [], []
        for i in range(m.ngeom):
            n, b = m.geom(i).name, m.body(m.geom_bodyid[i]).name
            kind[i] = ("held" if n == "held" else "table" if n == "the table" else "grid" if n.startswith("the grid") else "cube" if n.startswith("cube")
                       else b if b.startswith("arm ") else "me")
            self.link.append({"camera_link": "the camera", "held": "the cube it holds"}.get(b, b if kind[i] == "me" else kind[i] if kind[i].startswith("arm ")
                                                                                           else n.strip()))
        self.kind = kind
        mine = np.array([k in ("me", "held") for k in kind])
        need, soft = np.full((m.ngeom, m.ngeom), -np.inf), np.zeros((m.ngeom, m.ngeom))                # the air each pair needs; and if "more" counts
        self.arm_pairs = np.zeros((m.ngeom, m.ngeom))
        for i in np.flatnonzero(mine):
            for j in range(m.ngeom):
                a, b = kind[i], kind[j]
                if mine[j]:
                    v, s = AIR["self"], 1.0
                elif b.startswith("arm "):
                    v, s = self.standing[int(b[4:])].keep, 0.0
                    self.arm_pairs[i, j] = self.arm_pairs[j, i] = 1.0
                elif a == "held":
                    v, s = {"table": -0.001, "grid": -np.inf, "cube": AIR["held"]}[b], float(b == "cube")
                else:
                    v, s = AIR[b], float(b not in ("table", "grid"))
                need[i, j] = need[j, i] = v
                soft[i, j] = soft[j, i] = s
        self.need, self.soft = need, soft
        self._neighbours(np.flatnonzero(kind == "me"))

    def _stand(self, spec, k, where, s: Standing):
        """The solid shapes of an arm that stands there."""
        mj = self.mj
        one = _model(s.camera)
        d = mj.MjData(one)
        d.qpos[[one.joint(n).qposadr[0] for n in A.JOINTS]] = s.q
        d.qpos[[one.joint(n).qposadr[0] for n in A.FINGERS]] = A.finger_angles(s.fingers)
        mj.mj_kinematics(one, d)
        b, Rb = spec.worldbody.add_body(name=f"arm {k}"), _rz(where[1])
        for i in range(one.ngeom):
            if not one.geom_contype[i]:
                continue
            mesh = one.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
            j = one.geom_bodyid[i]
            p, R = (d.xpos[j], d.xmat[j]) if mesh else (d.geom_xpos[i], d.geom_xmat[i])               # a mesh's own frame is its body's
            g = b.add_geom(name=f"arm {k} {i}", pos=list(np.asarray(where[0]) + Rb @ p), quat=A.quat(Rb @ R.reshape(3, 3)))
            g.type = mj.mjtGeom(int(one.geom_type[i]))
            if mesh:
                g.meshname = one.mesh(one.geom_dataid[i]).name
            else:
                g.size = list(one.geom_size[i])
            g.contype, g.conaffinity, g.group, g.margin = 2, 0, 4, s.keep + MORE_AIR[0] + 0.001

    def _neighbours(self, mine):
        """Links whose shapes overlap in nearly every pose touch by shape, not by accident: those pairs don't count."""
        rng, seen, n = np.random.default_rng(0), {}, 300
        for _ in range(n):
            self._pose(rng.uniform(self.ik.lo, self.ik.hi), 0.0)
            c = self.d.contact
            near = c.dist < AIR["self"]
            for i, j in {tuple(sorted((int(self.m.geom_bodyid[a]), int(self.m.geom_bodyid[b])))) for a, b in c.geom[near]
                         if self.kind[a] == "me" and self.kind[b] == "me"}:
                seen[(i, j)] = seen.get((i, j), 0) + 1
        its = [b for b in range(self.m.nbody) if self.m.body(b).name in (A.HAND, "camera_link") or "finger" in self.m.body(b).name]
        for (i, j) in {k for k, v in seen.items() if v > 0.9 * n} | {(a, b) for a in its for b in its}:                      # the hand's own parts
            a, b = [g for g in mine if self.m.geom_bodyid[g] == i], [g for g in mine if self.m.geom_bodyid[g] == j]
            self.need[np.ix_(a, b)] = self.need[np.ix_(b, a)] = -np.inf

    # ---- what's on the table ----
    def look_at(self, cubes: dict):
        """{cube: its pocket}, or {name: (position of its middle, rotation)}: the cubes on the table, but the one in the hand."""
        self.cube_names = list(cubes)
        self.d.mocap_pos[:] = (0, 0, -20)
        for i, c in zip(self.cube_mocap, cubes.values()):
            p, R = (at(c, SIDE / 2), None) if isinstance(c, str) else c
            self.d.mocap_pos[i], self.d.mocap_quat[i] = p, (1, 0, 0, 0) if R is None else A.quat(R)

    def hold(self, cube: tuple | None):
        """(position, rotation) of the cube in the gripper's frame; None: nothing in the hand."""
        on, g = cube is not None, self.held_geom
        self.m.geom_contype[g], self.m.geom_conaffinity[g] = (4, 3) if on else (0, 0)
        if on:
            self.m.body_pos[self.held_body], self.m.body_quat[self.held_body] = cube[0], A.quat(cube[1])

    # ---- the check ----
    def _pose(self, q, g):
        self.d.qpos[self.qa], self.d.qpos[self.fa] = q[:6], A.finger_angles(g)
        self.mj.mj_kinematics(self.m, self.d)
        self.mj.mj_collision(self.m, self.d)

    def hits(self, q, g: float) -> list:
        """What the arm at this joint pose, its driven finger joint at ``g``, comes too near to; [] if nothing."""
        q = np.asarray(q, float)
        if np.any(q[:6] < self.lo) or np.any(q[:6] > self.hi):
            return ["a joint's limit"]
        self._pose(q, g)
        c = self.d.contact
        if len(c.dist):
            i, j = c.geom[:, 0], c.geom[:, 1]
            bad = c.dist < self.need[i, j] + self.more * self.soft[i, j] + self.air * self.arm_pairs[i, j]
            if bad.any():
                return sorted({self._say(a, b) for a, b in c.geom[bad]})
        no = self.more_no(q) if self.more_no else ""
        return [no] if no else []

    def _say(self, a, b) -> str:
        if self.kind[a] not in ("me", "held"):
            a, b = b, a
        its = self.link[b]
        if self.kind[b] == "cube":
            k = int(its.split()[1])
            its = self.cube_names[k] if k < len(self.cube_names) else its
        return f"{self.link[a]} - {its}"

    # ---- poses ----
    def fk(self, q):
        """(position, rotation) of the gripper's frame in the board's axes (m)."""
        p, R = self.ik.fk(q)
        return self.pos + self.R @ p, self.R @ R

    def solve(self, pos, R, seed):
        """The joint angles for the gripper's frame at (pos, R) near ``seed``, or None."""
        q, pe, re = self.ik.solve(self.R.T @ (np.asarray(pos, float) - self.pos), self.R.T @ R, seed)
        return q if pe < 4e-4 and re < 4e-3 else None

    def _seeds(self, pos, R):
        """Starts for a hand that points down: the arm turned toward it, elbow up, the wrist on either side."""
        v, x = self.R.T @ (np.asarray(pos, float) - self.pos), self.R.T @ R[:, 0]
        pan, yaw, r = math.atan2(v[1], v[0]), math.atan2(x[1], x[0]), float(np.clip(math.hypot(v[0], v[1]), 0.12, 0.52))
        q2 = float(np.interp(r, [0.12, 0.25, 0.35, 0.45, 0.52], [-0.29, -0.47, -0.70, -0.98, -1.35]))
        q3 = float(np.interp(r, [0.12, 0.25, 0.35, 0.45, 0.52], [2.5, 2.18, 1.70, 1.10, 0.4]))
        for s in (1.0, -1.0):
            q1 = pan - s * 0.10
            for turn in (0.0, 2 * math.pi, -2 * math.pi):
                q6 = s * math.pi / 2 - (yaw - q1) + turn
                if self.lo[5] - 0.3 <= q6 <= self.hi[5] + 0.3:
                    yield np.array([np.clip(q1, self.lo[0], self.hi[0]), q2, q3, s * math.pi / 2, s * max(0.05, -0.15 + 1.35 * (r - 0.12) * 2), q6])

    def _leaning_seeds(self, pos, R, steps=6):
        """For a hand that leans: pointing down first, nearer to the base if it must be, then little by little there."""
        z = R[:, 2]
        v = np.cross(z, [0.0, 0.0, -1.0])
        a = math.atan2(float(np.linalg.norm(v)), float(-z[2]))
        ax = v / np.linalg.norm(v)
        d = pos[:2] - self.pos[:2]
        r = float(np.linalg.norm(d))
        p0, R0 = np.r_[self.pos[:2] + d * float(np.clip(r, 0.20, 0.42)) / r, pos[2]], _about(ax, a) @ R
        for s in self._seeds(p0, R0):
            q = self.solve(p0, R0, s)
            for k in range(1, steps + 1) if q is not None else ():
                f = k / steps
                q, pe, _ = self.ik.solve(self.R.T @ (p0 + (pos - p0) * f - self.pos), self.R.T @ _about(ax, a * (1 - f)) @ R, q, iters=40)
                if pe > 0.05:
                    q = None
                    break
            if q is not None:
                yield q

    def solutions(self, pos, R) -> list:
        """Every different joint pose found for the gripper's frame at (pos, R)."""
        out = []
        for s in self._seeds(pos, R) if R[2, 2] < -0.9999 else self._leaning_seeds(np.asarray(pos, float), R):
            q = self.solve(pos, R, s)
            if q is not None and not any(np.max(np.abs(q - o)) < 0.05 for o in out):
                out.append(q)
        return out

    # ---- ways: lists of joint poses, the start included ----
    def joint(self, q0, q1, g):
        """Straight from one joint pose to the other: (way or None, why)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(1, int(math.ceil(float(np.max(np.abs(q1 - q0))) / STEP)))
        way = [q0 + (q1 - q0) * (k / n) for k in range(n + 1)]
        for k in sorted(range(1, n + 1), key=lambda k: (-(k & -k), k)):                # the middle first: a blocked one is refused after few looks
            h = self.hits(way[k], g)
            if h:
                return None, "; ".join(h)
        return way, ""

    def line(self, q0, pos, R, g, step=0.01):
        """The gripper's frame straight from where ``q0`` has it to (pos, R): (way or None, why)."""
        p0, R0 = self.fk(q0)
        pos, rv = np.asarray(pos, float), _rotvec(R @ R0.T)
        ang = float(np.linalg.norm(rv))
        n = max(1, int(math.ceil(max(float(np.linalg.norm(pos - p0)) / step, ang / 0.1))))
        way = [np.asarray(q0, float)]
        for k in range(1, n + 1):
            f = k / n
            p = p0 + (pos - p0) * f
            q = self.solve(p, _about(rv / ang, ang * f) @ R0 if ang > 1e-6 else R, way[-1])
            if q is None:
                return None, f"out of reach at {np.round(1000 * p).astype(int).tolist()} mm"
            if np.max(np.abs(q - way[-1])) > 0.35:
                return None, f"the arm would flip over at {np.round(1000 * p).astype(int).tolist()} mm"
            h = self.hits(q, g)
            if h:
                return None, "; ".join(h) + f" at {np.round(1000 * p).astype(int).tolist()} mm"
            way.append(q)
        return way, ""

    def connect(self, q0, q1, g):
        """Straight in joints, else around what's in the way: (way or None, why the straight one doesn't go)."""
        way, why = self.joint(q0, q1, g)
        if way is None:
            way = self._around(np.asarray(q0, float), np.asarray(q1, float), g)
        return way, "" if way is not None else why

    def _around(self, q0, q1, g, nodes=1500, grow=0.25):
        """RRT-connect, always with the same random numbers."""
        rng, w = np.random.default_rng(1), 1.0 / SPEED
        if self.hits(q0, g) or self.hits(q1, g):
            return None
        lo, hi = np.maximum(self.lo, np.minimum(q0, q1) - 0.9), np.minimum(self.hi, np.maximum(q0, q1) + 0.9)
        P, Q, first = [[q0], [-1]], [[q1], [-1]], True

        def extend(T, target):
            i = int(np.argmin(np.sum(((np.asarray(T[0]) - target) * w) ** 2, axis=1)))
            while True:
                d = target - T[0][i]
                n = float(np.max(np.abs(d)))
                new = T[0][i] + d * min(1.0, grow / max(n, 1e-9))
                if self.joint(T[0][i], new, g)[0] is None:
                    return i, False
                T[0].append(new)
                T[1].append(i)
                i = len(T[0]) - 1
                if n <= grow:
                    return i, True

        def back(T, i):
            out = []
            while i >= 0:
                out.append(T[0][i])
                i = T[1][i]
            return out

        while len(P[0]) + len(Q[0]) < nodes:
            i, _ = extend(P, rng.uniform(lo, hi))
            j, met = extend(Q, P[0][i])
            if met:
                a, b = back(P, i)[::-1], back(Q, j)
                return self._shorter(a + b[1:] if first else b[::-1] + a[::-1][1:], g, rng)
            P, Q, first = Q, P, not first
        return None

    def _shorter(self, way, g, rng, tries=60):
        for _ in range(tries):
            if len(way) < 3:
                break
            i, j = sorted(rng.choice(len(way), 2, replace=False))
            if j - i >= 2 and self.joint(way[i], way[j], g)[0] is not None:
                way = way[:i + 1] + way[j:]
        out = [way[0]]
        for a, b in zip(way[:-1], way[1:]):
            n = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / STEP)))
            out += [a + (b - a) * (k / n) for k in range(1, n + 1)]
        return out

    # ---- times ----
    def timed(self, ways, g, name="", then=None, blend=0.12):
        """One motion from ways that follow each other: corners rounded, checked again much finer, then as fast as the arm's limits allow:
        (Leg or None, why)."""
        way = [np.asarray(ways[0][0], float)]
        for p in ways:
            way += [np.asarray(q, float) for q in p[1:] if np.max(np.abs(q - way[-1])) > 1e-9]
        if len(way) < 2:
            return Leg(name, np.array([0.0]), np.asarray(way), then), ""
        why = ""
        for b in (blend, blend / 3, 0.0):                       # less round if the rounded one touches something
            q = _even(np.asarray(way), b)
            bad = next((h for h in (self.hits(x, g) for x in q) if h), None)
            if not bad:
                return Leg(name, *self._times(q), then), ""
            why = "; ".join(bad)
        return None, "with its corners rounded: " + why

    def _times(self, q, dt=0.01):
        n = len(q)
        ds = 1.0 / (n - 1)
        q1 = np.gradient(q, ds, axis=0)
        q2 = np.gradient(q1, ds, axis=0)
        pts = np.array([(lambda p, R: p + R[:, 2] * CENTRE)(*self.fk(x)) for x in q])
        x1 = np.linalg.norm(np.gradient(pts, ds, axis=0), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.min(np.where(np.abs(q1) > 1e-9, USE * SPEED / np.abs(q1), np.inf), axis=1)
            v = np.minimum(v, np.where(x1 > 1e-9, USE * HAND_SPEED / x1, np.inf))
            v = np.minimum(v, np.min(np.where(np.abs(q2) > 1e-9, np.sqrt(0.6 * USE * ACCEL / np.abs(q2)), np.inf), axis=1))
        near = np.minimum(np.linalg.norm(pts - pts[0], axis=1), np.linalg.norm(pts - pts[-1], axis=1)) < SLOW[0]
        v = np.where(near & (x1 > 1e-9), np.minimum(v, SLOW[1] / np.maximum(x1, 1e-9)), v)
        v[0] = v[-1] = 0.0

        def room(i):
            with np.errstate(divide="ignore"):
                a = np.where(np.abs(q1[i]) > 1e-9, (USE * ACCEL - np.abs(q2[i]) * v[i] * v[i]) / np.abs(q1[i]), np.inf)
            return max(float(np.min(a)), 1e-3)

        for i in range(1, n):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * room(i - 1) * ds))
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * room(i + 1) * ds))
        t = np.r_[0.0, np.cumsum(2 * ds / np.maximum(v[1:] + v[:-1], 1e-9))]
        T = np.arange(0.0, t[-1] + dt, dt)                      # even steps of time, then a short running mean: no jump in the acceleration
        out, k = np.column_stack([np.interp(T, t, q[:, j]) for j in range(6)]), 7
        c = np.cumsum(np.vstack([np.zeros(6), np.repeat(out[:1], k, 0), out, np.repeat(out[-1:], k, 0)]), axis=0)
        out = np.vstack([(c[k:] - c[:-k]) / k, q[-1:]])
        return np.arange(len(out)) * dt, out

    # ---- a whole move ----
    def _takes(self, pos, lift=LIFT):
        """Every way the hand can stand over a cube at ``pos`` (its middle): [(lean, yaw, turn, place of the frame, joints)]."""
        key = tuple(np.round(pos, 5))
        if key not in self._ends:
            out = []
            for v in LEANS:
                g = grasp(v)
                for y in ([self.out, self.out + math.pi] if v else [self.out + k * math.pi / 2 for k in range(4)]):
                    R = hand(y, v, self.out)
                    p = pos - R[:, 2] * g.up + g.ahead * np.array([math.cos(self.out), math.sin(self.out), 0.0])
                    out += [(v, y, R, p, q) for q in self.solutions(p + [0, 0, lift], R)]
            self._ends[key] = out
        return self._ends[key]

    def _puts(self, take, to):
        """The same over the pocket at ``to`` for a cube held as ``take`` holds it: [(lean, turn, place, joints, how far the cube is tilted)]."""
        v0, y0, R0, p0, _ = take
        key = ("put", v0, round(math.cos(y0 - self.out)), round(math.sin(y0 - self.out)), tuple(np.round(to, 5)))
        if key not in self._ends:
            out, g = [], grasp(v0)
            ahead = g.ahead * np.array([math.cos(self.out), math.sin(self.out), 0.0])
            off = R0.T @ (R0[:, 2] * g.up - ahead)                                      # the cube's middle, seen from the hand
            for v in LEANS:
                if (round(v0 / DEG), round(v / DEG)) in NOT:
                    continue
                for y in ([self.out, self.out + math.pi] if v else [self.out + k * math.pi / 2 for k in range(4)]):
                    R = hand(y, v, self.out)
                    up = (R @ R0.T)[:, 2]                                               # where the cube's top points
                    tilt = math.acos(float(np.clip(up[2], -1, 1)))
                    if tilt > TILT + 1e-6:
                        continue
                    middle = np.asarray(to, float) + [0, 0, SIDE / 2 + DROP] + SIDE / 2 * np.array([up[0], up[1], 0.0])      # its underside is over the pocket
                    p = middle - R @ off
                    out += [(v, R, p, q, tilt) for q in self.solutions(p + [0, 0, LIFT], R)]
            self._ends[key] = out
        return self._ends[key]

    def _carry(self, qa, qb, g):
        """From over the cube to over the pocket: straight in joints, else the same higher up, else around."""
        why, (pa, Ra), (pb, Rb) = "", self.fk(qa), self.fk(qb)
        for r in (0.0, 0.05, 0.10):
            up, down = ([qa], [qb]) if not r else (self.line(qa, pa + [0, 0, r], Ra, g, 0.02)[0], self.line(qb, pb + [0, 0, r], Rb, g, 0.02)[0])
            if up is None or down is None:
                continue
            way, w = self.joint(up[-1], down[-1], g)
            why = why or w
            if way is not None:
                return up + way[1:] + down[::-1][1:], ""
        way, w = self.connect(qa, qb, g)
        return way, "" if way is not None else why or w

    def _join(self, find, whole, g, name, then=None):
        """A way (``find``) and the motion with it (``whole``), its corners rounded. If the rounded one grazes something, a way with more air."""
        why = ""
        for self.more in (0.0, 0.004, 0.010):
            way, w = find()
            self.more = 0.0
            if way is None:
                return None, why or w
            leg, w = self.timed(whole(way), g, name, then)
            if leg is not None:
                return leg, ""
            why = why or w
        return None, why

    def _touches(self, q, R, lean, to):
        """The closed fingertips on the cube's top and up again, from over the pocket: ([way, ...], why): it stops at the end of each."""
        u, g = np.array([math.cos(self.out), math.sin(self.out), 0.0]), A.GRIP_CLOSED
        tip = np.array([0.0, 0.0, float(Fingers._table()[1][0])])
        if lean:                                                                        # the edge of the fingertips on the arm's side is the lowest
            tip = tip + [-math.copysign(TIP_HALF, float(R[:, 0] @ u)), 0.0, 0.0]
        spots = [np.asarray(to, float) + u * x + [0, 0, TOUCH] for x in (TOUCH_AT if lean else (0.0,))]
        ways, here = [], [q]
        for k, s in enumerate(spots):
            high = s + [0, 0, LIFT + DROP + SIDE - TOUCH if k == 0 else 0.012]
            over, why = self.line(here[-1], high - R @ tip, R, g)
            down, why = self.line(over[-1], s - R @ tip, R, g) if over is not None else (None, why)
            if down is None:
                return None, why
            ways.append(here[:-1] + over + down[1:])
            here = self.line(down[-1], s + [0, 0, 0.012] - R @ tip, R, g)[0]
            if here is None:
                return None, "no way up from the cube"
        off, why = self.line(here[-1], spots[-1] + [0, 0, LIFT] - R @ tip, R, g)
        return (None, why) if off is None else ([*ways, here + off[1:]], "")

    def way(self, cube: str, end: str, where: dict, now=None, touch: bool = False, tries: int = 24) -> Way:
        """The whole move of ``cube`` from its pocket to ``end``, starting from joint pose ``now`` (default: where the arm waits), where it goes back
        to. ``where``: {cube: pocket} of all of them. Raises ``NoWay``."""
        start, now = where[cube], self.wait if now is None else np.asarray(now, float)
        others = {k: p for k, p in where.items() if k != cube}
        if end in others.values():
            raise NoWay(f"{end} is taken")
        pos, to, first, tried = at(start, SIDE / 2), at(end), "", 0
        takes = self._takes(pos)
        if not takes:
            raise NoWay(f"arm {self.id} doesn't reach {start}")
        pairs = []
        for a in takes:
            for b in self._puts(a, to):
                pairs.append((_seconds(now, a[4]) + _seconds(a[4], b[3]) + _seconds(b[3], self.wait) + 0.3 * a[0] / DEG + 0.1 * b[4] / DEG, len(pairs), a, b))
        if not pairs:
            raise NoWay(f"arm {self.id} doesn't reach {end}")
        pairs.sort(key=lambda x: x[:2])
        turns = [max(self._turns(x[2][4]), self._turns(x[3][3])) for x in pairs]
        for self.air, least, most in ((air, a, b) for a, b in zip((-1.0, *SPIN), SPIN) for air in MORE_AIR):               # less air before a spin
            downs, lands, tried = {}, {}, 0
            for _, _, a, b in (x for x, r in zip(pairs, turns) if least < r <= most):
                if tried >= tries:
                    break
                ka, kb = id(a), (a[0], round(math.cos(a[1] - self.out)), round(math.sin(a[1] - self.out)), id(b))
                try:
                    if ka not in downs:
                        downs[ka] = self._down(a, {cube: start, **others})
                    if isinstance(downs[ka], NoWay):
                        raise downs[ka]
                    if kb not in lands:
                        lands[kb] = self._land(a, b, others)
                    if isinstance(lands[kb], NoWay):
                        raise lands[kb]
                    tried += 1
                    legs = self._whole(cube, a, b, downs[ka], lands[kb], pos, to, end, start, others, now, touch)
                except NoWay as e:
                    first = first or str(e)
                    continue
                v0, _, R0, p0, _ = a
                return Way(self.id, cube, start, end, legs, grasp(v0).open, (R0.T @ (pos - p0), R0.T), (v0, b[0]), math.isinf(most))
        raise NoWay(f"arm {self.id}, {cube} from {start} to {end}: {first or 'no way found'}")

    def _turns(self, q) -> float:
        """How far the camera goes round on the way there (rad)."""
        return float(np.abs(np.asarray(q) - self.wait)[[3, 5]].max())

    def _down(self, a, cubes):
        """Down to the cube, the fingers open."""
        v0, _, R0, p0, qa = a
        self.hold(None)
        self.look_at(cubes)
        h = self.hits(qa, grasp(v0).open)
        way, why = (None, "; ".join(h)) if h else self.line(qa, p0, R0, grasp(v0).open)
        return NoWay("over the cube: " + why) if way is None else way

    def _land(self, a, b, others):
        """Down to the pocket, the cube in the hand."""
        v0, _, R0, p0, _ = a
        _, R1, p1, qb, _ = b
        g = grasp(v0)
        self.look_at(others)
        off = R0.T @ (R0[:, 2] * g.up - g.ahead * np.array([math.cos(self.out), math.sin(self.out), 0.0]))
        self.hold((off, R0.T))
        h = self.hits(qb, g.hold)
        way, why = (None, "; ".join(h)) if h else self.line(qb, p1, R1, g.hold)
        return NoWay("over the pocket: " + why) if way is None else way

    def _whole(self, cube, a, b, down, land, pos, to, end, start, others, now, touch) -> list:
        v0, _, R0, p0, qa = a
        v1, R1, p1, qb, _ = b
        g, shut = grasp(v0), A.GRIP_CLOSED
        held = (R0.T @ (pos - p0), R0.T)

        def need(x, what):
            if x[0] is None:
                raise NoWay(f"{what}: {x[1]}")
            return x[0]

        self.look_at(others)
        self.hold(held)
        lift = need(self.line(down[-1], p0 + [0, 0, LIFT], R0, g.hold), "lifting")
        carry = need(self._join(lambda: self._carry(lift[-1], land[0], g.hold), lambda way: [lift, way, land], g.hold, "to the pocket", g.open), "carrying")
        self.hold(None)
        self.look_at({cube: start, **others})
        go = need(self._join(lambda: self.connect(now, qa, g.open), lambda way: [way, down], g.open, "to the cube", g.hold), "going to the cube")
        self.look_at({cube: end, **others})                                              # it has fallen into its pocket
        off = need(self.line(land[-1], p1 + [0, 0, LIFT], R1, g.open), "leaving the pocket")
        if not touch:
            return [go, carry, need(self._join(lambda: self.connect(off[-1], self.wait, g.open), lambda way: [off, way], g.open, "back", A.GRIP_OPEN), "going back")]
        up = need(self.timed([off], g.open, "up", shut), "leaving the pocket")
        self.look_at(others)                                                             # the cube itself is what it touches
        ways = need(self._touches(off[-1], R1, v1, to), "touching the cube")
        legs = [need(self.timed([w], shut, "onto the cube"), "touching the cube") for w in ways[:-1]]
        back = need(self._join(lambda: self.connect(ways[-1][-1], self.wait, shut), lambda way: [ways[-1], way], shut, "back", A.GRIP_OPEN), "going back")
        return [go, carry, up, *legs, back]


@functools.lru_cache(maxsize=2)
def _model(camera: float):
    return A.spec(drawn=False, tilt=camera).compile()


def _seconds(a, b) -> float:
    """About how long a joint move takes."""
    d = np.abs(np.asarray(a) - np.asarray(b))
    return float(np.max(np.where(d > SPEED ** 2 / ACCEL, d / SPEED + SPEED / ACCEL, 2 * np.sqrt(d / ACCEL))))


def _even(way, blend):
    """The way at even steps of joint travel, its corners rounded over ``blend`` (none at its two ends)."""
    s = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(way, axis=0)) / SPEED, axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-12]
    way, s = way[keep], s[keep]
    n = int(np.clip(s[-1] / 0.008, 60, 1500))
    S = np.linspace(0.0, s[-1], n)
    if blend <= 0:
        return np.column_stack([np.interp(S, s, way[:, j]) for j in range(6)])
    u = np.linspace(-1.0, 1.0, 21)
    k = (1 - u * u) ** 2
    k /= k.sum()
    where = S[:, None] + np.minimum(blend, np.minimum(S, s[-1] - S))[:, None] * u[None, :]
    return np.column_stack([np.interp(where, s, way[:, j]) @ k for j in range(6)])


# ---- who moves what ----------------------------------------------------------------------------------------------------
@dataclass
class Mover:
    """The table's arms. ``helped``: arm 1 only looks (``still``: its joint pose, default ``poses.json``'s), arms 2 and 3 move its cubes. ``bases``:
    {arm: (position (m), turn (rad))} where they were measured. ``more_no``: {arm: f(q)}, see ``Planner``."""

    helped: bool = True
    bases: dict | None = None
    still: np.ndarray | None = None
    more_no: dict = field(default_factory=dict)
    planners: dict = field(default_factory=dict)

    @property
    def arms(self) -> tuple:
        return tuple(a for a in SEATS if not (self.helped and a == 1))

    def planner(self, arm: int) -> Planner:
        if arm not in self.planners:
            stand = {a: Standing(pose("look", a)) for a in SEATS if a != arm}
            if self.helped:
                stand[1] = Standing(pose("still", 1) if self.still is None else np.asarray(self.still, float), NEAR_STILL, A.GRIP_CLOSED, A.STRAIGHT)
            self.planners[arm] = Planner(arm, self.bases, stand, more_no=self.more_no.get(arm))
        return self.planners[arm]

    def choices(self, seat: int, pocket: str, where: dict) -> list:
        """[(cube, arm)] for a seat's next cube, the likeliest first: from its own row, else from the fullest one an arm of it reaches, else by any
        arm that can (once in 2,000 moves of random games: its row is empty and so are those beside it)."""
        rows = {s: [c for c, p in where.items() if p.startswith(f"{s}-")] for s in SEATS}
        out = []
        for hands in (self.hands(seat), [a for a in self.arms if a not in self.hands(seat)]):
            for s in sorted(SEATS, key=lambda s: (s != seat, -len(rows[s]), SEATS.index(s))):
                out += sorted(((c, a) for c in rows[s] for a in hands if known(a, where[c], pocket)),
                              key=lambda x: (far(x[1], where[x[0]]) + far(x[1], pocket), x[0]))
        return out

    def hands(self, seat: int) -> tuple:
        """The arms that move this seat's cubes."""
        return (2, 3) if self.helped and seat == 1 else (seat,)

    def put(self, seat: int, pocket: str, where: dict, now=None, touch: bool = False) -> Way:
        """One of the seat's cubes to a free pocket."""
        return self._first(self.choices(seat, pocket, where), pocket, where, now, touch, f"seat {seat} has no cube that can go to {pocket}")

    def move(self, cube: str, pocket: str, where: dict, now=None, touch: bool = False) -> Way:
        """This cube to a free pocket, by its seat's arm, else by any that can."""
        mine = self.hands(int(HOME[cube][0]))
        arms = [a for a in (*sorted(mine, key=lambda a: far(a, where[cube]) + far(a, pocket)), *(a for a in self.arms if a not in mine))
                if known(a, where[cube], pocket)]
        return self._first([(cube, a) for a in arms], pocket, where, now, touch, f"no arm takes {cube} from {where[cube]} to {pocket}")

    def _first(self, choices, pocket, where, now, touch, why) -> Way:
        for cube, a in choices:
            try:
                return self.planner(a).way(cube, pocket, where, (now or {}).get(a), touch)
            except NoWay as e:
                why = str(e)
        raise NoWay(why)


def far(arm: int, pocket: str) -> float:
    """mm from an arm's base."""
    return math.dist(BASES[arm][:2], POCKETS[pocket])


def known(arm: int, start: str, end: str) -> bool:
    """Does this arm go between these two pockets, whatever stands in the others? ``poses.json``'s ``reach``: worked out once, all of them."""
    return all(p in CELLS or p in POSES["reach"][str(arm)].split() for p in (start, end))
