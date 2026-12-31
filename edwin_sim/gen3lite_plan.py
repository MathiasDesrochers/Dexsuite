"""Planning for one Gen3 lite, all in MuJoCo, nothing moves: what a joint pose would touch, straight lines and joint
moves that touch nothing, and their timing inside Kinova's limits.

    pl = Planner(arm_id, bases, home, table=..., fixed=[...])      # world frame, metres
    pl.set_pieces({"X1": Solid("box", (.036, .036, .036), pos, R), ...})
    pl.hold(Solid(...in the hand's frame...))                      # the piece in the gripper, or None
    pl.hits(q, g)                                                  # [] or ["camera_link - arm 2", ...]
    path, why = pl.line(q, pos, R, g)       # the hand straight to (pos, R)
    path, why = pl.connect(q0, q1, g)       # a joint move, else around what's in the way (RRT)
    traj = pl.timed([path, ...])            # smoothed at the corners, checked again, timed: Traj(t, q)

What it checks: the arm's links, its camera and collar, and the held piece, against the other three arms standing at
home, the table, the scene's fixed parts, every piece, AND the arm's own body (Genesis has self-collision off).
Shapes: the links' convex hulls (as Genesis has them), boxes and cylinders for the rest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from edwin_sim import gen3lite as G

# How much air each kind of pair must keep (m).
MARGIN = {"arm": 0.015, "table": 0.0015, "fixed": 0.004, "piece": 0.0025, "self": 0.004, "held": 0.0015,
          "held-table": -0.001}
STEP = 0.03          # rad between the checked poses of a path (largest joint)
N_PIECES = 60
# MuJoCo's first filter compares boxes it worked out when the model was built, and never again. The pieces are resized
# later, so they are built as large as they may ever be: half sizes (m) of a piece about its middle, and of the space
# in front of the hand (its middle at HELD_AT) a held piece must stay in.
PIECE_ROOM, HELD_ROOM, HELD_AT = 0.06, (0.10, 0.10, 0.12), (0.0, 0.0, 0.16)


@dataclass
class Solid:
    shape: str                 # "box" (size: full x, y, z) or "cylinder" (size: diameter, height; its axis is z)
    size: tuple
    pos: np.ndarray
    R: np.ndarray = field(default_factory=lambda: np.eye(3))

    def half(self):
        if self.shape == "box":
            return np.asarray(self.size, float) / 2
        return np.array([self.size[0] / 2, self.size[1] / 2, 0.0])


@dataclass
class Traj:
    t: np.ndarray              # s
    q: np.ndarray              # (n, 6) rad

    @property
    def duration(self):
        return float(self.t[-1])


class Planner:
    def __init__(self, arm_id: int, bases: dict, home, table: Solid, fixed: dict | None = None, lean=0.0):
        """``bases``: {arm: (pos, yaw)}; ``home``: the joint pose the other arms wait in; ``fixed``: {name: Solid}; ``lean``: how
        far the hand leans outward to take a piece and to put it down (rad): from a base far from the board, straight down
        doesn't reach (``hand``). Several: the ones a move may take, in that order."""
        import mujoco

        self.mj = mujoco
        self.id = arm_id
        self.base_pos = np.asarray(bases[arm_id][0], float)
        self.base_R = G.rotz(bases[arm_id][1])
        self.base_yaw = float(bases[arm_id][1])
        self.more = 0.0                    # m: this much more air than MARGIN, while a way is looked for (``moves_gen3.plan``)
        self.leans = tuple(float(v) for v in lean) if isinstance(lean, (tuple, list)) else (float(lean),)
        self.lean = self.leans[0]
        # outward: along the board's axis (the world's) that goes from this base over the board's middle
        self.out = round(math.atan2(-self.base_pos[1], -self.base_pos[0]) / (math.pi / 2)) * math.pi / 2
        self.home = np.asarray(home, float)
        self.ik_ = G.IK()
        self.lo, self.hi = self.ik_.lo + 0.02, self.ik_.hi - 0.02
        self._build(bases, table, fixed or {})
        self.hold(None)
        self.pieces: dict = {}

    # ------------------------------------------------------------------ the model
    def _build(self, bases, table, fixed):
        mj = self.mj
        one = mj.MjModel.from_xml_path(G.model_path())
        d1 = mj.MjData(one)
        d1.qpos[:6] = self.home
        for n, v in zip(G.FINGERS, (G.GRIP_CLOSED, -G.GRIP_CLOSED, G.tip_angle(G.GRIP_CLOSED), G.tip_angle(G.GRIP_CLOSED))):
            d1.qpos[one.joint(n).qposadr[0]] = v
        mj.mj_kinematics(one, d1)

        spec = mj.MjSpec.from_file(G.model_path())
        spec.option.disableflags |= mj.mjtDisableBit.mjDSBL_EQUALITY
        wb = spec.worldbody
        root = next(b for b in spec.bodies if b.name == "base_link")
        root.pos, root.quat = list(self.base_pos), list(G.mat_to_quat(self.base_R))
        # bits: 1 the arm, 2 what stands around it, 4 the held piece
        for b in spec.bodies:
            for g in b.geoms:
                if g.contype or g.conaffinity:
                    g.contype, g.conaffinity = 1, 1 | 2

        def env(name, shape, half, pos, quat, mesh=None):
            g = wb.add_geom(name=name)
            g.type = {"box": mj.mjtGeom.mjGEOM_BOX, "cylinder": mj.mjtGeom.mjGEOM_CYLINDER,
                      "mesh": mj.mjtGeom.mjGEOM_MESH}[shape]
            if mesh:
                g.meshname = mesh
            else:
                g.size = list(half)
            g.pos, g.quat = list(pos), list(quat)
            g.contype, g.conaffinity, g.group = 2, 0, 4

        env("table", table.shape, table.half(), table.pos, G.mat_to_quat(table.R))
        for n, s in fixed.items():
            env(f"fixed {n}", s.shape, s.half(), s.pos, G.mat_to_quat(s.R))
        for a, (bp, by) in bases.items():
            if a == self.id:
                continue
            Rb = G.rotz(by)
            for gi in range(one.ngeom):
                if not one.geom_contype[gi]:
                    continue
                nm = f"arm {a} {one.body(one.geom_bodyid[gi]).name} {gi}"
                if one.geom_type[gi] == mj.mjtGeom.mjGEOM_MESH:      # the mesh's own frame is its body's
                    bi = one.geom_bodyid[gi]
                    p, R = d1.xpos[bi], d1.xmat[bi].reshape(3, 3)
                    env(nm, "mesh", None, np.asarray(bp) + Rb @ p, G.mat_to_quat(Rb @ R),
                        mesh=one.mesh(one.geom_dataid[gi]).name)
                else:
                    sh = "box" if one.geom_type[gi] == mj.mjtGeom.mjGEOM_BOX else "cylinder"
                    env(nm, sh, one.geom_size[gi], np.asarray(bp) + Rb @ d1.geom_xpos[gi],
                        G.mat_to_quat(Rb @ d1.geom_xmat[gi].reshape(3, 3)))
        for i in range(N_PIECES):
            for sh in ("box", "cylinder"):
                b = wb.add_body(name=f"{sh}{i}", mocap=True, pos=[0, 0, -20])
                g = b.add_geom(name=f"{sh}{i}", size=[PIECE_ROOM] * 3)
                g.type = mj.mjtGeom.mjGEOM_BOX if sh == "box" else mj.mjtGeom.mjGEOM_CYLINDER
                g.contype, g.conaffinity = 2, 0
        hand = next(b for b in spec.bodies if b.name == G.HAND)
        for sh in ("box", "cylinder"):
            b = hand.add_body(name=f"held {sh}")
            r = HELD_ROOM if sh == "box" else (HELD_ROOM[0], HELD_ROOM[2], 0)
            g = b.add_geom(name=f"held {sh}", size=list(r), pos=list(HELD_AT))
            g.type = mj.mjtGeom.mjGEOM_BOX if sh == "box" else mj.mjtGeom.mjGEOM_CYLINDER
            g.mass = 1e-3
            g.contype, g.conaffinity = 4, 3      # built switched on: a body built without contacts never gets any
            for o in G.HAND_BODIES + ("camera_link",):
                spec.add_exclude(bodyname1=b.name, bodyname2=o)
        m = self.m = spec.compile()
        m.geom_sameframe[:] = 0             # the geoms this class resizes and moves are not at their body's frame
        self.d = mj.MjData(m)
        self.qa = [int(m.joint(n).qposadr[0]) for n in G.JOINTS]
        self.fa = [int(m.joint(n).qposadr[0]) for n in G.FINGERS]
        self.what, self.link = {}, {}
        for gi in range(m.ngeom):
            nm, body = m.geom(gi).name, m.body(m.geom_bodyid[gi]).name
            if nm.startswith("held"):
                self.what[gi], self.link[gi] = "held", "the held piece"
            elif nm == "table":
                self.what[gi], self.link[gi] = "table", "the table"
            elif nm.startswith("fixed "):
                self.what[gi], self.link[gi] = "fixed", nm[6:]
            elif nm.startswith("arm "):
                self.what[gi], self.link[gi] = "arm", " ".join(nm.split()[:2])
            elif nm.startswith(("box", "cylinder")):
                self.what[gi], self.link[gi] = "piece", nm
            else:
                self.what[gi], self.link[gi] = "me", {"camera_link": "the camera"}.get(body, body)
        big = max(MARGIN.values())
        for gi, w in self.what.items():
            m.geom_margin[gi] = big if w in ("me", "held") else 0.0
        # MuJoCo sorts out whole bodies by their own margin first, worked out at compile time: without this a link that is
        # near something but doesn't touch it can be missed (S16)
        np.maximum.at(m.body_margin, m.geom_bodyid, m.geom_margin)
        self.gid = {m.geom(gi).name: gi for gi in range(m.ngeom) if m.geom(gi).name}
        self.hold(None)
        self.always = self._always() | {("left_finger_dist_link", "right_finger_dist_link")}      # closed, they meet

    def _always(self):
        """Pairs of the arm's own links whose hulls overlap in nearly every pose (neighbours by shape, not contacts)."""
        rng = np.random.default_rng(0)
        n, seen = 300, {}
        for _ in range(n):
            for a, b in self._own_pairs(rng.uniform(self.ik_.lo, self.ik_.hi)):
                seen[(a, b)] = seen.get((a, b), 0) + 1
        return {k for k, v in seen.items() if v > 0.9 * n}

    def _own_pairs(self, q):
        self._pose(q, 0.0)
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.what[g1] == "me" and self.what[g2] == "me" and c.dist < MARGIN["self"]:
                out.add(tuple(sorted((self.link[g1], self.link[g2]))))
        return out

    # ------------------------------------------------------------------ pieces
    def _resize(self, gi, s: Solid, held=False):
        h = s.half()
        ext = np.abs(s.R) @ h if s.shape == "box" else np.abs(s.R[:, :2]) @ h[[0, 0]] + np.abs(s.R[:, 2]) * h[1]
        if (np.any(np.abs(np.asarray(s.pos) - HELD_AT) + ext > HELD_ROOM) if held else np.max(h) > PIECE_ROOM):
            raise ValueError(f"a {s.shape} of {np.round(1000 * np.asarray(s.size), 1).tolist()} mm is larger than the planner "
                             f"has room for: raise PIECE_ROOM or HELD_ROOM")
        self.m.geom_size[gi] = h
        r = float(np.linalg.norm(h)) if s.shape == "box" else float(math.hypot(h[0], h[1]))
        self.m.geom_rbound[gi] = r
        self.m.geom_aabb[gi] = np.r_[0, 0, 0, (h if s.shape == "box" else np.array([h[0], h[0], h[1]]))]

    def set_pieces(self, pieces: dict):
        """{id: Solid}: every loose piece on the table (not the held one)."""
        self.pieces = dict(pieces)
        if len(pieces) > N_PIECES:
            raise ValueError(f"at most {N_PIECES} pieces")
        self.d.mocap_pos[:] = (0, 0, -20)
        for i, (pid, s) in enumerate(pieces.items()):
            gi = self.gid[f"{s.shape}{i}"]
            self._resize(gi, s)
            k = self.m.body_mocapid[self.m.geom_bodyid[gi]]
            self.d.mocap_pos[k], self.d.mocap_quat[k] = s.pos, G.mat_to_quat(s.R)
            self.link[gi] = pid

    def hold(self, s: Solid | None):
        """The piece in the gripper, its pose in the hand's frame; None: the gripper is empty."""
        self.held = s
        for sh in ("box", "cylinder"):
            gi = self.gid[f"held {sh}"]
            on = s is not None and s.shape == sh
            self.m.geom_contype[gi], self.m.geom_conaffinity[gi] = (4, 3) if on else (0, 0)
            if on:
                self._resize(gi, s, held=True)
                self.m.geom_pos[gi], self.m.geom_quat[gi] = s.pos, G.mat_to_quat(s.R)

    # ------------------------------------------------------------------ the check
    def _pose(self, q, g):
        d = self.d
        d.qpos[self.qa] = q[:6]
        d.qpos[self.fa] = (g, -g, G.tip_angle(g), G.tip_angle(g))
        self.mj.mj_kinematics(self.m, d)
        self.mj.mj_collision(self.m, d)

    def hits(self, q, g: float, skip=(), extra: float = 0.0) -> list:
        """What the arm at joint pose ``q``, driven finger at ``g``, touches or comes too near to; [] if nothing.
        ``skip``: pieces and fixed parts that don't count; ``extra``: this much more air than MARGIN everywhere but at the table."""
        q = np.asarray(q, float)
        if np.any(q[:6] < self.lo) or np.any(q[:6] > self.hi):
            return ["a joint limit"]
        self._pose(q, g)
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            w1, w2 = self.what[g1], self.what[g2]
            if w1 not in ("me", "held") or (w1 == "me" and w2 == "held"):
                g1, g2, w1, w2 = g2, g1, w2, w1
            # g1 is now the arm's (or the held piece's) side
            if w2 == "me":
                pair = tuple(sorted((self.link[g1], self.link[g2])))
                if pair in self.always:
                    continue
                need = MARGIN["self"]
            elif w1 == "held":
                need = MARGIN["held-table"] if w2 == "table" else max(MARGIN["held"], MARGIN["arm"] if w2 == "arm" else 0.0)
            else:
                need = MARGIN[w2]
            if w2 in ("piece", "fixed") and self.link[g2] in skip:
                continue
            if c.dist < need + (0.0 if w2 == "table" else extra + self.more):
                out.add(f"{self.link[g1]} - {self.link[g2]}")
        return sorted(out)

    # ------------------------------------------------------------------ poses
    def fk(self, q):
        """World pose (position, rotation) of the gripper's frame."""
        p, R = self.ik_.fk(q)
        return self.base_pos + self.base_R @ p, self.base_R @ R

    def solve(self, pos, R, seed, tol=(4e-4, 4e-3)):
        """Joint angles for the gripper's frame at world (pos, R) near ``seed``, or None."""
        q, pe, re = self.ik_.solve(self.base_R.T @ (np.asarray(pos, float) - self.base_pos), self.base_R.T @ R, seed)
        return q if pe < tol[0] and re < tol[1] else None

    def hand(self, yaw: float) -> np.ndarray:
        """The hand's turn to take a piece or put it down, its camera's side toward ``yaw``."""
        return G.hand_down(yaw) if not self.lean else G.hand_leaning(yaw, self.lean, self.out)

    def yaws(self, yaws) -> list:
        """Those of these yaws the hand can have: leaning, only with the fingers opening square to where it leans. A piece that lies up
        to 3 degrees off is taken as if it lay straight: the fingers turn it."""
        if not self.lean:
            return list(yaws)
        return [self.out + math.pi * round((y - self.out) / math.pi) for y in yaws if abs(math.sin(y - self.out)) < 0.053]

    def seeds(self, pos, R):
        """Starts for a pose anywhere: the arm turned toward it, elbow up, the wrist on either side."""
        v = self.base_R.T @ (np.asarray(pos, float) - self.base_pos)
        pan = math.atan2(v[1], v[0])
        x = self.base_R.T @ R[:, 0]
        r = float(np.clip(math.hypot(v[0], v[1]), 0.12, 0.52))
        q2 = float(np.interp(r, [0.12, 0.25, 0.35, 0.45, 0.52], [-0.29, -0.47, -0.70, -0.98, -1.35]))
        q3 = float(np.interp(r, [0.12, 0.25, 0.35, 0.45, 0.52], [2.5, 2.18, 1.70, 1.10, 0.4]))
        out = []
        for s in (1.0, -1.0):
            q1 = pan - s * 0.10
            yaw = math.atan2(x[1], x[0])
            for turn in (0.0, 2 * math.pi, -2 * math.pi):
                q6 = s * math.pi / 2 - (yaw - q1) + turn      # straight down: joint 6 turns the hand about z
                if self.lo[5] - 0.3 <= q6 <= self.hi[5] + 0.3:
                    out.append(np.array([np.clip(q1, self.lo[0], self.hi[0]), q2, q3, s * math.pi / 2,
                                         s * max(0.05, -0.15 + 1.35 * (r - 0.12) * 2), q6]))
        return out

    def solutions(self, pos, R):
        """Every different joint pose found for world (pos, R) from ``seeds``."""
        out = []
        for s in self.seeds(pos, R) if R[2, 2] < -0.9999 else self._leaning_seeds(np.asarray(pos, float), R):
            q = self.solve(pos, R, s)
            if q is not None and not any(np.max(np.abs(q - o)) < 0.05 for o in out):
                out.append(q)
        return out

    def _leaning_seeds(self, pos, R, steps=6):
        """The same for a hand that leans: straight down first, nearer to the base if it must be, then little by little there."""
        z = R[:, 2]
        v = np.cross(z, [0.0, 0.0, -1.0])
        a = math.atan2(float(np.linalg.norm(v)), float(-z[2]))
        ax = v / np.linalg.norm(v)
        R0 = _rot(ax, a) @ R
        d = pos[:2] - self.base_pos[:2]
        r = float(np.linalg.norm(d))
        p0 = np.r_[self.base_pos[:2] + d * float(np.clip(r, 0.20, 0.42)) / r, pos[2]]
        for s in self.seeds(p0, R0):
            q = self.solve(p0, R0, s)
            for k in range(1, steps + 1) if q is not None else ():
                f = k / steps
                q, pe, _ = self.ik_.solve(self.base_R.T @ (p0 + (pos - p0) * f - self.base_pos), self.base_R.T @ _rot(ax, a * (1 - f)) @ R, q, iters=40)
                if pe > 0.05:
                    q = None
                    break
            if q is not None:
                yield q

    # ------------------------------------------------------------------ paths: lists of joint poses, the start included
    def joint(self, q0, q1, g, skip=()):
        """The straight joint move; (path or None, why)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(1, int(math.ceil(float(np.max(np.abs(q1 - q0))) / STEP)))
        path = [q0 + (q1 - q0) * (k / n) for k in range(n + 1)]
        # the ends and the middle first: a blocked move is refused after few looks
        for k in sorted(range(1, n + 1), key=lambda k: (-(k & -k), k)):
            h = self.hits(path[k], g, skip)
            if h:
                return None, "; ".join(h)
        return path, ""

    def line(self, q0, pos, R, g, skip=(), step=0.01):
        """The gripper's frame straight from where ``q0`` has it to world (pos, R); (path or None, why)."""
        p0, R0 = self.fk(q0)
        pos = np.asarray(pos, float)
        rv = G.rotvec(R @ R0.T)
        n = max(1, int(math.ceil(max(float(np.linalg.norm(pos - p0)) / step, float(np.linalg.norm(rv)) / 0.1))))
        path = [np.asarray(q0, float)]
        ang = float(np.linalg.norm(rv))
        for k in range(1, n + 1):
            f = k / n
            Rk = _rot(rv / ang, ang * f) @ R0 if ang > 1e-6 else R
            q = self.solve(p0 + (pos - p0) * f, Rk, path[-1])
            at = np.round(1000 * (p0 + (pos - p0) * f)).astype(int).tolist()
            if q is None:
                return None, f"out of reach at {at} mm"
            if np.max(np.abs(q - path[-1])) > 0.35:
                return None, f"the arm would flip over at {at} mm"
            h = self.hits(q, g, skip)
            if h:
                return None, "; ".join(h) + f" at {at} mm"
            path.append(q)
        return path, ""

    def connect(self, q0, q1, g, skip=(), via=(), rrt=True):
        """From q0 to q1: the straight joint move, else through one of the ``via`` poses, else around what's in the way
        (RRT-connect, fixed seed). (path or None, why the straight one doesn't go)."""
        path, why = self.joint(q0, q1, g, skip)
        if path is not None:
            return path, ""
        for v in via:
            a, _ = self.joint(q0, v, g, skip)
            if a is None:
                continue
            b, _ = self.joint(v, q1, g, skip)
            if b is not None:
                return a + b[1:], ""
        if rrt:
            path = self._rrt(np.asarray(q0, float), np.asarray(q1, float), g, skip)
            if path is not None:
                return path, ""
        return None, why

    def _rrt(self, q0, q1, g, skip, nodes=1500, grow=0.25):
        rng = np.random.default_rng(1)
        w = 1.0 / G.QD_MAX
        if self.hits(q0, g, skip) or self.hits(q1, g, skip):
            return None
        lo = np.maximum(self.lo, np.minimum(q0, q1) - 0.9)      # around the two ends, not the whole joint space
        hi = np.minimum(self.hi, np.maximum(q0, q1) + 0.9)
        A, B = [[q0], [-1]], [[q1], [-1]]
        first = True

        def extend(T, target):
            Q = np.asarray(T[0])
            i = int(np.argmin(np.sum(((Q - target) * w) ** 2, axis=1)))
            while True:
                d = target - Q[i] if i < len(Q) else target - T[0][i]
                n = float(np.max(np.abs(d)))
                new = T[0][i] + d * min(1.0, grow / max(n, 1e-9))
                p, _ = self.joint(T[0][i], new, g, skip)
                if p is None:
                    return i, False
                T[0].append(new)
                T[1].append(i)
                i = len(T[0]) - 1
                Q = np.asarray(T[0])
                if n <= grow:
                    return i, True

        def back(T, i):
            out = []
            while i >= 0:
                out.append(T[0][i])
                i = T[1][i]
            return out

        while len(A[0]) + len(B[0]) < nodes:
            i, _ = extend(A, rng.uniform(lo, hi))
            j, met = extend(B, A[0][i])
            if met:
                a, b = back(A, i)[::-1], back(B, j)
                way = a + b[1:] if first else (b[::-1] + a[::-1][1:])
                return self._shorten(way, g, skip, rng)
            A, B, first = B, A, not first
        return None

    def _shorten(self, way, g, skip, rng, tries=60):
        way = [np.asarray(q, float) for q in way]
        for _ in range(tries):
            if len(way) < 3:
                break
            i, j = sorted(rng.choice(len(way), 2, replace=False))
            if j - i < 2:
                continue
            p, _ = self.joint(way[i], way[j], g, skip)
            if p is not None:
                way = way[:i + 1] + way[j:]
        out = [way[0]]
        for a, b in zip(way[:-1], way[1:]):
            n = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / STEP)))
            out += [a + (b - a) * (k / n) for k in range(1, n + 1)]
        return out

    # ------------------------------------------------------------------ timing
    def timed(self, paths, g=None, skip=(), slow=None, blend=0.12, dt=0.01) -> tuple:
        """One motion, start to stop, from paths that follow each other: corners rounded, checked again at finger angle
        ``g`` (not checked if None), then as fast as the joints' speeds and accelerations and the hand's speed allow.
        ``slow``: (metres, m/s): the hand no faster than that within so many metres of its two ends.
        Returns (Traj or None, why)."""
        way = [np.asarray(paths[0][0], float)]
        for p in paths:
            way += [np.asarray(q, float) for q in p[1:] if np.max(np.abs(q - way[-1])) > 1e-9]
        if len(way) < 2:
            return Traj(np.array([0.0]), np.asarray(way)), ""
        why = ""
        for b in (blend, blend / 3, 0.0):         # less rounding if the rounded way touches something
            q = _resample(np.asarray(way), b)
            if g is not None:
                bad = next((h for h in (self.hits(x, g, skip) for x in q) if h), None)
                if bad:
                    why = "; ".join(bad)
                    continue
            return self._time(q, slow, dt), ""
        return None, "the rounded path: " + why

    def _time(self, q, slow, dt):
        n = len(q)
        ds = 1.0 / (n - 1)
        q1 = np.gradient(q, ds, axis=0)
        q2 = np.gradient(q1, ds, axis=0)
        pts = np.array([self._centre(x) for x in q])
        x1 = np.linalg.norm(np.gradient(pts, ds, axis=0), axis=1)
        V, A = G.USE * G.QD_MAX, G.USE * G.QDD_MAX
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.min(np.where(np.abs(q1) > 1e-9, V / np.abs(q1), np.inf), axis=1)
            v = np.minimum(v, np.where(x1 > 1e-9, G.USE * G.HAND_SPEED / x1, np.inf))
            v = np.minimum(v, np.min(np.where(np.abs(q2) > 1e-9, np.sqrt(0.6 * A / np.abs(q2)), np.inf), axis=1))
        if slow:
            dist, vs = slow
            near = np.minimum(np.linalg.norm(pts - pts[0], axis=1), np.linalg.norm(pts - pts[-1], axis=1)) < dist
            v = np.where(near & (x1 > 1e-9), np.minimum(v, vs / np.maximum(x1, 1e-9)), v)
        v[0] = v[-1] = 0.0

        def room(i, vi):
            with np.errstate(divide="ignore"):
                a = np.where(np.abs(q1[i]) > 1e-9, (A - np.abs(q2[i]) * vi * vi) / np.abs(q1[i]), np.inf)
            return max(float(np.min(a)), 1e-3)

        for i in range(1, n):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * room(i - 1, v[i - 1]) * ds))
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * room(i + 1, v[i + 1]) * ds))
        t = np.r_[0.0, np.cumsum(2 * ds / np.maximum(v[1:] + v[:-1], 1e-9))]
        # even steps of time, then a short running average: no jump in acceleration
        T = np.arange(0.0, t[-1] + dt, dt)
        out = np.column_stack([np.interp(T, t, q[:, j]) for j in range(6)])
        k = 7
        pad = np.vstack([np.repeat(out[:1], k, 0), out, np.repeat(out[-1:], k, 0)])
        c = np.cumsum(np.vstack([np.zeros(6), pad]), axis=0)
        out = (c[k:] - c[:-k]) / k
        out = np.vstack([out, q[-1:]])
        return Traj(np.arange(len(out)) * dt, out)

    def _centre(self, q):
        p, R = self.fk(q)
        return p + R[:, 2] * G.CENTRE_Z


def _rot(axis, a):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def _resample(way, blend, n=None):
    """The way at even steps of joint travel, its corners rounded over ``blend`` rad (none at its two ends)."""
    w = 1.0 / G.QD_MAX
    seg = np.max(np.abs(np.diff(way, axis=0)) * w, axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    keep = np.r_[True, np.diff(s) > 1e-12]
    way, s = way[keep], s[keep]
    n = n or int(np.clip(s[-1] / 0.008, 60, 1500))
    S = np.linspace(0.0, s[-1], n)
    if blend <= 0:
        return np.column_stack([np.interp(S, s, way[:, j]) for j in range(6)])
    out = np.zeros((n, 6))
    u = np.linspace(-1.0, 1.0, 21)
    k = (1 - u * u) ** 2                      # a smooth bump
    k /= k.sum()
    r = np.minimum(blend, np.minimum(S, s[-1] - S))[:, None] * u[None, :]
    at = S[:, None] + r
    for j in range(6):
        out[:, j] = np.interp(at, s, way[:, j]) @ k
    return out
