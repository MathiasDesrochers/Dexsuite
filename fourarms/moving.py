"""The table whose arms move. S25's planner says how an arm goes (``plan.py``, the same for the real arms); here motors drive the arms along it,
and physics does the rest: the cube falls into its pocket, its slopes straighten it, the closed fingertips tap it down.

One thing isn't physics: a cube in closed fingers is fixed to the hand until they open. And a cube that nobody handles floats where it sits, weightless,
so that it costs no time; anything that touches it moves it, and then the game stops and says so.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from fourarms import arm as A
from fourarms import board as B
from fourarms import scene
from fourarms.drawn import CV, Painter, lens, renderer, seen_from
from fourarms.tables import Moved, Picture, TableStopped, TextTable

MM = scene.MM
FAST, FINE = 0.002, 0.0005                                   # s: a step while an arm travels, and while a cube is loose
GRIP_TIME, REST = 0.45, 0.10                                 # s: the fingers' way, and the wait after
SITS = {"aside": 1.3, "up": 0.5, "tilt": 1.0}                # mm, mm, degrees: a cube that sits in its pocket is no farther off
ARRIVES = 0.01                                               # rad: a joint that ends farther from its target didn't arrive
TOUCHED = 0.3                                                # mm: another cube that moved more was touched


def own_cut():
    """The planner asks SciPy for the outline of the two fingertips, and nothing else. MuJoCo has it already: the same numbers without SciPy, which
    is bigger than all the rest together."""
    from fourarms.plan import Fingers

    def outlines():
        """{finger part: (corners of every face of its outline)}, as numbers of its points."""
        m, out = A.spec(camera=False, drawn=False).compile(), {}
        for g in range(m.ngeom):
            n = m.body(m.geom_bodyid[g]).name
            if m.geom_contype[g] and n.endswith("_finger_dist_link"):
                at = m.mesh_graphadr[m.geom_dataid[g]]
                points, faces = m.mesh_graph[at:at + 2]
                first = at + 2 + 3 * points + 3 * faces      # after it: two lists by point, the list of edges, then the faces
                out[n] = m.mesh_graph[first:first + 3 * faces].reshape(-1, 3)
        return out

    def table(cls):
        gap, tip, faces = np.full((len(cls.ANGLES), len(cls.Z)), np.nan), np.zeros(len(cls.ANGLES)), outlines()
        for i, a in enumerate(cls.ANGLES):
            ends = {}
            for n, f in faces.items():
                p = cls._points()[a][n]
                tip[i] = max(tip[i], p[:, 2].max())
                out = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
                size = np.linalg.norm(out, axis=1)
                out, on = out[size > 1e-12] / size[size > 1e-12, None], p[f[size > 1e-12, 0]]
                out *= np.sign(np.sum(out * (on - p[np.unique(f)].mean(axis=0)), axis=1))[:, None]
                far = np.sum(out * on, axis=1)[:, None] - out[:, 2:] * cls.Z                    # (face, height): how far along y, times its slope
                up, down = out[:, 1] > 1e-9, out[:, 1] < -1e-9
                ends[n[0]] = np.max(far[down] / out[down, 1:2], axis=0), np.min(far[up] / out[up, 1:2], axis=0)
            hit = (ends["r"][0] <= ends["r"][1]) & (ends["l"][0] <= ends["l"][1])
            gap[i, hit] = (ends["l"][0] - ends["r"][1])[hit]
        return gap, tip

    Fingers._table = classmethod(functools.lru_cache(maxsize=1)(table))


class World:
    """The physics. Everything in it runs on the painter's thread."""

    def __init__(self, game: str, signs: bool, helped: bool):
        scene.gl()
        import mujoco

        from fourarms.plan import Mover

        self.mj, self.helped = mujoco, helped
        self.m = m = scene.build(game, signs, free=True).compile()
        self.d = mujoco.MjData(m)
        own_cut()
        self.mover = Mover(helped=helped)
        self.qa = {s: [int(m.joint(f"{s} {n}").qposadr[0]) for n in A.JOINTS] for s in B.SEATS}
        self.fa = {s: [int(m.joint(f"{s} {n}").qposadr[0]) for n in A.FINGERS] for s in B.SEATS}
        self.ua = {s: [m.actuator(f"{s} a_{n}").id for n in A.JOINTS] for s in B.SEATS}
        self.ug = {s: m.actuator(f"{s} a_gripper").id for s in B.SEATS}
        self.lead = {s: -m.actuator_biasprm[self.ua[s], 2] / m.actuator_gainprm[self.ua[s], 0] for s in B.SEATS}        # how far ahead a moving target is put
        self.cq = {c: int(m.joint(c).qposadr[0]) for c in B.CUBES}
        self.cv = {c: int(m.joint(c).dofadr[0]) for c in B.CUBES}
        self.body = {c: m.body(c).id for c in B.CUBES}
        self.solid = {c: m.geom(c).id for c in B.CUBES}
        name = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        self.thing = np.array([n if n in B.CUBES else f"arm {n[0]}" if n[:2] in {f"{s} " for s in B.SEATS} else "the table" for n in name])
        self.of_arm = np.array([t.startswith("arm ") for t in self.thing])
        self.handled, self.hit = "", ""                      # the cube an arm may touch now; the first thing touched that shouldn't be
        self.wait = {s: scene.poses("still" if helped and s == 1 else "wait")[s] for s in B.SEATS}
        self.looks = {s: scene.poses("look")[s] for s in B.SEATS}
        self.ways: dict = {}
        self.looking: int | None = None
        self.each = None                                     # f(world), called every ``every`` seconds of the sim's time: a film
        self.every, self.next, self.most_off = 0.04, 0.0, 0.0
        self.K = lens()
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = [k in (0, A.DRAWN) for k in range(len(self.options.geomgroup))]
        self.options.sitegroup[:] = 0
        self.renderer = renderer(m)
        self.home(dict(B.HOME))

    # ---- cubes ----
    def home(self, where: dict[str, str]) -> None:
        """Every cube in its pocket, every arm where it waits, all at rest."""
        self.mj.mj_resetData(self.m, self.d)
        for s in B.SEATS:
            self.d.qpos[self.qa[s]], self.d.qpos[self.fa[s]] = self.wait[s], A.finger_angles(A.GRIP_CLOSED)
            self.d.ctrl[self.ua[s]], self.d.ctrl[self.ug[s]] = self.wait[s], A.GRIP_CLOSED
        for c, p in where.items():
            x, y = B.POCKETS[p]
            self.d.qpos[self.cq[c]:self.cq[c] + 7] = (x * MM, y * MM, B.CUBE / 2 * MM, 1, 0, 0, 0)
            self.loose(c, False)
        self.looking, self.next, self.handled, self.hit = None, 0.0, "", ""
        self.mj.mj_forward(self.m, self.d)

    def loose(self, cube: str, yes: bool) -> None:
        """A loose cube has its weight and lies on things. The others stay where they are, at rest, until something touches them."""
        self.m.body_gravcomp[self.body[cube]] = 0.0 if yes else 1.0
        self.m.geom_conaffinity[self.solid[cube]] = scene.CUBE_BIT | (scene.TABLE_BIT if yes else 0)
        self.d.qvel[self.cv[cube]:self.cv[cube] + 6] = 0.0

    def hold(self, arm: int, cube: str, yes: bool) -> None:
        e = self.m.equality(f"{arm} holds {cube}").id
        if yes:                                              # as it is in the hand now: nothing jumps
            h = self.m.body(f"{arm} {A.HAND}").id
            R = self.d.xmat[h].reshape(3, 3)
            self.m.eq_data[e, :3] = 0.0
            self.m.eq_data[e, 3:6] = R.T @ (self.d.xpos[self.body[cube]] - self.d.xpos[h])
            self.m.eq_data[e, 6:10] = A.quat(R.T @ self.d.xmat[self.body[cube]].reshape(3, 3))
            self.m.eq_data[e, 10] = 1.0
        self.d.eq_active[e] = yes

    def off(self, cube: str, pocket: str) -> tuple[float, float, float]:
        """How far a cube is from sitting in a pocket: mm aside, mm up, degrees."""
        q = self.d.qpos[self.cq[cube]:self.cq[cube] + 7]
        x, y = B.POCKETS[pocket]
        R = np.zeros(9)
        self.mj.mju_quat2Mat(R, q[3:])
        return (math.hypot(q[0] / MM - x, q[1] / MM - y), q[2] / MM - B.CUBE / 2, math.degrees(math.acos(min(1.0, float(np.abs(R.reshape(3, 3)[2]).max())))))

    # ---- time ----
    def step(self, seconds: float, dt: float, do=None) -> None:
        n = max(1, round(seconds / dt))
        self.m.opt.timestep = dt
        for i in range(n):
            if do is not None:
                do((i + 1) / n)
            self.mj.mj_step(self.m, self.d)
            if self.d.ncon and not self.hit:
                self.touches()
            if self.each is not None and self.d.time >= self.next:
                self.next = self.d.time + self.every
                self.each(self)

    def touches(self) -> None:
        """Does an arm touch anything but the cube it handles?"""
        g = self.d.contact.geom[self.d.contact.dist < 0]
        for a, b in g[self.of_arm[g].any(axis=1)]:
            a, b = sorted((str(self.thing[a]), str(self.thing[b])))
            if self.handled not in (a, b):
                self.hit = f"{a} touched {b}"
                return

    def fingers(self, arm: int, to: float, dt: float) -> None:
        a = float(self.d.ctrl[self.ug[arm]])
        if abs(a - to) > 1e-6:
            self.step(GRIP_TIME, dt, lambda f: self.d.ctrl.__setitem__(self.ug[arm], a + (to - a) * f))
            self.step(REST, dt)

    def follow(self, arm: int, leg, dt: float) -> None:
        """One leg of a way: the target runs along it, a little ahead, as the motors lag."""
        t, q = np.asarray(leg.t), np.asarray(leg.q)
        if len(t) > 1 and t[-1] > 0:
            v = np.gradient(q, t, axis=0)
            v[0] = v[-1] = 0.0

            def do(f):
                x = f * t[-1]
                i = min(int(x / (t[1] - t[0])), len(t) - 2)
                u = (x - t[i]) / (t[i + 1] - t[i])
                self.d.ctrl[self.ua[arm]] = q[i] + u * (q[i + 1] - q[i]) + self.lead[arm] * (v[i] + u * (v[i + 1] - v[i]))

            self.step(float(t[-1]), dt, do)
        self.d.ctrl[self.ua[arm]] = q[-1]
        self.step(REST, dt)
        off = float(np.abs(self.d.qpos[self.qa[arm]] - q[-1]).max())
        self.most_off = max(self.most_off, off)
        if off > ARRIVES:
            self.hit = self.hit or f"arm {arm} stayed {math.degrees(off):.1f} degrees short"

    # ---- what an arm does ----
    def look(self, seat: int) -> None:
        """The seat's arm goes where it sees the board; one that looked before goes back first."""
        if self.looking == seat:
            return
        self.back()
        self.follow(seat, self._look_way(seat)[0], FAST)
        self.fingers(seat, A.GRIP_OPEN, FAST)                # only there: folded back, open fingers touch the arm
        self.looking = seat

    def back(self) -> None:
        if (s := self.looking) is not None:
            self.fingers(s, A.GRIP_CLOSED, FAST)
            self.follow(s, self._look_way(s)[1], FAST)
            self.looking = None

    def _look_way(self, seat: int):
        """(there, back), worked out once, with a cube in every pocket: then it's free whatever is on the table."""
        if seat not in self.ways:
            p = self.mover.planner(seat)
            p.hold(None)
            p.look_at({f"x{i}": k for i, k in enumerate(B.POCKETS)})
            way, why = p.connect(self.wait[seat], self.looks[seat], A.GRIP_CLOSED)
            legs = [p.timed([w], A.GRIP_CLOSED, "look") for w in (way, way[::-1])] if way is not None else [(None, why)]
            if any(leg is None for leg, _ in legs):
                raise TableStopped(f"arm {seat} finds no way to where it looks from: {next(w for leg, w in legs if leg is None)}")
            self.ways[seat] = [leg for leg, _ in legs]
        return self.ways[seat]

    def carry(self, way, where: dict[str, str]) -> float:
        """A whole move. ``TableStopped`` if the cube doesn't sit at the end, or if anything else was touched."""
        arm, cube, start = way.arm, way.cube, self.d.time
        self.handled = cube
        self.fingers(arm, way.fingers, FAST)
        held = False
        for i, leg in enumerate(way.legs):
            self.follow(arm, leg, FINE if i >= 2 else FAST)
            if leg.then is None:
                continue
            if i == 0:                                       # it closes on the cube
                self.loose(cube, True)
                self.fingers(arm, leg.then, FINE)
                self.hold(arm, cube, held := True)
            elif held:                                       # it lets go
                self.hold(arm, cube, held := False)
                self.fingers(arm, leg.then, FINE)
            else:
                self.fingers(arm, leg.then, FINE)
        self.step(0.2, FINE)
        self.loose(cube, False)
        self.handled = ""
        bad = dict(zip(SITS, self.off(cube, way.end)))
        if any(v > SITS[k] for k, v in bad.items()):
            raise TableStopped(f"{cube} doesn't sit in {way.end}: {bad['aside']:.1f} mm aside, {bad['up']:.1f} mm up, {bad['tilt']:.1f} degrees")
        for c, p in where.items():
            if c != cube and np.linalg.norm(self.d.qpos[self.cq[c]:self.cq[c] + 3] / MM - self.rest[c]) > TOUCHED:
                self.hit = self.hit or f"{c} in {p} moved"
        if self.hit:
            raise TableStopped(f"{self.hit}, while arm {arm} took {cube} from {way.start} to {way.end}")
        return float(self.d.time - start)

    def go(self, plan, where: dict[str, str]) -> Moved:
        """``plan``: f(mover, now) -> a way. An arm that looked starts from there."""
        from fourarms.plan import NoWay

        self.rest = {c: self.d.qpos[self.cq[c]:self.cq[c] + 3].copy() / MM for c in B.CUBES}
        begin = self.d.time
        try:
            try:
                now = {self.looking: self.looks[self.looking]} if self.looking in self.mover.arms else {}
                way = plan(self.mover, now)
                if self.looking is not None and way.arm != self.looking:
                    raise NoWay("another arm moves it")
            except NoWay:
                self.back()
                way = plan(self.mover, {})
        except NoWay as e:
            raise TableStopped(str(e)) from None
        self.looking = None
        self.carry(way, where)
        return Moved(way.cube, way.arm, way.start, way.end, round(float(self.d.time - begin), 2))

    def eye(self, camera: str) -> tuple:
        """(R, t, K) of a camera of the model now: a point p of the board's axes (mm) is at R p + t for it."""
        k = self.m.camera(camera).id
        R = CV @ self.d.cam_xmat[k].reshape(3, 3).T
        f = self.K[0, 0] * math.tan(math.radians(A.FOV_V / 2)) / math.tan(math.radians(self.m.cam_fovy[k] / 2))
        return R, -R @ (self.d.cam_xpos[k] / MM), np.array([[f, 0, self.K[0, 2]], [0, f, self.K[1, 2]], [0, 0, 1.0]])

    def photo(self, camera: str, seat: int | None = None):
        """What a camera of the model sees now. ``seat``: upright for it, as a Picture."""
        k = self.m.camera(camera).id
        self.mj.mj_camlight(self.m, self.d)
        self.renderer.update_scene(self.d, k, self.options)
        image = self.renderer.render().copy()
        return image if seat is None else seen_from(seat, image, self.K, self.d.cam_xpos[k], self.d.cam_xmat[k])


    def as_if(self, seat: int):
        """The picture of an arm that stands still, drawn as if it were where the others look from. It doesn't move."""
        self.back()
        now = self.d.qpos.copy()
        self.d.qpos[self.qa[seat]], self.d.qpos[self.fa[seat]] = self.looks[seat], A.finger_angles(A.GRIP_OPEN)
        self.mj.mj_kinematics(self.m, self.d)
        picture = self.photo(f"look {seat}", seat)
        self.d.qpos[:] = now
        self.mj.mj_kinematics(self.m, self.d)
        return picture


class MovingTable(TextTable):
    def __init__(self, game: str = "connect5", plates: str = "signs", helped: bool = False, **_):
        super().__init__(helped=helped)
        self.world = Painter.thread().submit(World, game, game == "meeting" and plates == "signs", helped).result()

    def do(self, f, *a):
        return Painter.thread().submit(f, *a).result()

    def put(self, seat: int, pocket: str) -> Moved:
        self.free(pocket)
        return self._done(self.do(self.world.go, lambda m, now: m.put(seat, pocket, self.at, now), self.at))

    def move(self, cube: str, pocket: str) -> Moved:
        self.free(pocket)
        return self._done(self.do(self.world.go, lambda m, now: m.move(cube, pocket, self.at, now), self.at))

    def _done(self, m: Moved) -> Moved:
        self.at[m.cube] = m.end
        return m

    def picture(self, seat: int) -> Picture:
        def both():
            if self.helped and seat == 1:
                return self.world.as_if(seat)
            self.world.look(seat)
            return self.world.photo(f"look {seat}", seat)

        return self.do(both)

    def clear(self) -> None:
        super().clear()
        self.do(self.world.home, self.at)

    def close(self) -> None:
        if self.world is not None:
            world, self.world = self.world, None
            self.do(world.renderer.close)


__all__ = ["MovingTable", "World"]
