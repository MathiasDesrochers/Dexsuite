"""One Gen3 lite in the Genesis scene: it plays the planner's timed joint paths, opens and closes, holds a piece.

    arm.planner                 # gen3lite_plan.Planner for this arm in this scene
    arm.run(traj)               # (ok, why): the joints follow the path; not ok if something held the arm back
    arm.grip(g, seconds)        # the driven finger joint to g (gen3lite.GRIP_OPEN .. GRIP_CLOSED)
    arm.holds(piece), arm.weld(piece), arm.let_go(g_open), arm.go_home()

Everything it is told to do is kept in ``arm.path`` (time, joints, grip) until ``start_path``: ``Table.do_move`` writes it
as the move's joint path, for the real arm.
"""

from __future__ import annotations

import math

import numpy as np

from edwin_sim import gen3lite as G
from edwin_sim.gen3lite_plan import Planner, Solid, Traj

# Position servos on the joints, with the path's speed fed forward. Gravity is compensated, as the real arm's own
# controller does; the torques stay inside the ones in Kinova's description (gen3lite.TORQUE).
KP = np.array([4000.0, 5000.0, 4000.0, 1500.0, 1500.0, 800.0])
KV = np.array([200.0, 250.0, 200.0, 60.0, 60.0, 30.0])
LAG = 0.05             # rad: further than this off the path, something is holding the arm


def add_arm(gs, sc, pos, yaw, collar_rgb):
    return sc.add_entity(gs.morphs.MJCF(file=G.model_path(tuple(round(float(c), 3) for c in collar_rgb)),
                                        pos=tuple(float(x) for x in pos), euler=(0.0, 0.0, math.degrees(yaw))),
                         material=gs.materials.Rigid(gravity_compensation=1.0))


def stand_still(e, q, closed: float = 0.0):
    """An arm nobody drives, held in this pose. ``closed``: its fingers, 0 open, 1 closed."""
    g = G.GRIP_OPEN + closed * (G.GRIP_CLOSED - G.GRIP_OPEN)
    ja, jf = ([e.get_joint(n).dofs_idx_local[0] for n in names] for names in (G.JOINTS, G.FINGERS))
    out = np.zeros(e.n_dofs)
    out[ja] = q
    out[jf] = (g, -g, G.tip_angle(g), G.tip_angle(g))
    e.set_dofs_kp(KP, ja)
    e.set_dofs_kv(KV, ja)
    e.set_dofs_force_range(-G.TORQUE, G.TORQUE, ja)
    e.set_dofs_kp(np.array([60.0]), jf[:1])
    e.set_dofs_kv(np.array([3.0]), jf[:1])
    e.set_dofs_position(out)
    e.zero_all_dofs_velocity()
    e.control_dofs_position(out[ja], ja)
    e.control_dofs_position(out[jf[:1]], jf[:1])


class Arm:
    n = 6              # joints, the fingers not counted

    def __init__(self, table, entity, arm_id: int):
        self.table, self.world, self.ent, self.id = table, table.world, entity, arm_id
        L = table.L
        self.home = np.asarray(L.HOME_Q, float).copy()
        self.base_pos, self.base_yaw = L.arm_base_pose(arm_id)
        self.ja = [entity.get_joint(n).dofs_idx_local[0] for n in G.JOINTS]
        self.jf = [entity.get_joint(n).dofs_idx_local[0] for n in G.FINGERS]
        self.grip_link = entity.get_link(G.HAND)
        entity.set_dofs_kp(KP, self.ja)
        entity.set_dofs_kv(KV, self.ja)
        entity.set_dofs_force_range(-G.TORQUE, G.TORQUE, self.ja)
        entity.set_dofs_kp(np.array([60.0]), self.jf[:1])
        entity.set_dofs_kv(np.array([3.0]), self.jf[:1])
        entity.set_dofs_force_range(np.array([-G.GRIP_TORQUE]), np.array([G.GRIP_TORQUE]), self.jf[:1])
        self.target = self.home.copy()
        self.g = G.GRIP_CLOSED
        self.path: list = []
        self.lag = 0.0
        self.qd_seen, self.reach_deg = np.zeros(6), np.zeros(6)
        self._planner = None
        self.snap_home()

    # ---------- state ----------
    @property
    def planner(self) -> Planner:
        if self._planner is None:
            L = self.table.L
            self._planner = L.planner(self.id, self.table.solids) if getattr(L, "leans", None) else Planner(self.id, {a: L.arm_base_pose(a) for a in L.ARM_DIRS}, L.HOME_Q, table_solid(L),
                                    self.table.solids)
        return self._planner

    def q(self) -> np.ndarray:
        return self.ent.get_dofs_position(self.ja).cpu().numpy().astype(float).reshape(-1)

    def grip_angle(self) -> float:
        return float(self.ent.get_dofs_position(self.jf[:1]).cpu().numpy().reshape(-1)[0])

    def hand_pose(self):
        p = self.grip_link.get_pos().cpu().numpy().reshape(-1).astype(float)
        return p, G.quat_to_mat(self.grip_link.get_quat().cpu().numpy().reshape(-1).astype(float))

    def pan_axis(self) -> np.ndarray:
        return np.asarray(self.base_pos[:2], float)

    def snap_home(self):
        """At home at once, still, the gripper closed (only to set a scene up)."""
        self.target, self.g = self.home.copy(), G.GRIP_CLOSED
        q = np.zeros(self.ent.n_dofs)
        q[self.ja] = self.home
        q[self.jf] = (self.g, -self.g, G.tip_angle(self.g), G.tip_angle(self.g))
        self.ent.set_dofs_position(q)
        self.ent.zero_all_dofs_velocity()
        self._hold()

    # ---------- driving ----------
    def _hold(self):
        self.ent.control_dofs_position(self.target, self.ja)
        self.ent.control_dofs_position(np.array([self.g]), self.jf[:1])

    def start_path(self):
        self.path, self.lag = [], 0.0
        self.qd_seen, self.reach_deg = np.zeros(6), np.zeros(6)      # the fastest and farthest each joint really went

    def _watch(self):
        """The joints as the sim has them now: how far off the path, how fast, how far from 0."""
        q = self.q()
        qd = self.ent.get_dofs_velocity(self.ja).cpu().numpy().astype(float).reshape(-1)
        self.lag = max(self.lag, float(np.max(np.abs(q - self.target))))
        self.qd_seen = np.maximum(self.qd_seen, np.abs(qd))
        self.reach_deg = np.maximum(self.reach_deg, np.degrees(np.abs(q)))
        return float(np.max(np.abs(q - self.target)))

    def _log(self):
        self.path.append((self.world.t * self.world.dt, self.target.copy(), self.g))

    def _step(self, n=1):
        for _ in range(n):
            self._log()
            self.world.step()

    def run(self, traj: Traj, settle: float = 0.15):
        """Play a timed path from where the last one ended. (ok, why)."""
        qd = np.gradient(traj.q, traj.t, axis=0) if len(traj.t) > 2 else np.zeros_like(traj.q)
        ahead = 0
        for q, v in zip(traj.q, qd):
            self.target = q.copy()
            self.ent.control_dofs_position_velocity(q, v, self.ja)
            self._step()
            ahead += 1
            if ahead % 5 == 0:
                off = self._watch()
                if off > LAG:
                    self.target = self.q()
                    self._hold()
                    return False, f"held back ({off:.2f} rad off the path)" + self._touch()
        self._hold()
        self._step(int(round(settle / self.world.dt)))
        off = self._watch()
        return (True, "") if off < LAG / 2 else (False, f"didn't get there ({off:.2f} rad off)" + self._touch())

    def _touch(self):
        f = [x for x in self.world.touching(self.ent)]
        return "; touching " + ", ".join(f) if f else ""

    def grip(self, g: float, seconds: float = 0.4, wait: bool = True, settle: float = 0.2):
        """The driven finger joint to ``g``. ``wait=False``: it goes there while the arm moves on."""
        g0, self.g = self.g, float(np.clip(g, G.GRIP_CLOSED, G.GRIP_OPEN))
        if not wait:
            self.ent.control_dofs_position(np.array([self.g]), self.jf[:1])
            return
        end, n = self.g, max(1, int(round(seconds / self.world.dt)))
        for k in range(1, n + 1):
            self.g = g0 + (end - g0) * k / n
            self.ent.control_dofs_position(np.array([self.g]), self.jf[:1])
            self._step()
        self._step(int(round(settle / self.world.dt)))

    # ---------- a piece in the hand ----------
    def holds(self, p):
        """(True, '') if both fingertips press on the piece and the fingers stopped at its width."""
        ct = p.ent.get_contacts(with_entity=self.ent)
        links = self.world.scene.rigid_solver.links
        names = {links[int(i)].name for a, b in zip(ct["link_a"].cpu().numpy().reshape(-1), ct["link_b"].cpu().numpy().reshape(-1))
                 for i in (a, b) if links[int(i)].entity.idx == self.ent.idx}
        if self.grip_angle() < G.GRIP_CLOSED + 0.03:
            return False, "the fingers closed on nothing"
        if not any(n.startswith("right_finger") for n in names) or not any(n.startswith("left_finger") for n in names):
            return False, f"only {', '.join(sorted(names)) or 'nothing'} touches it"
        return True, ""

    def weld(self, p):
        """Hold the piece to the hand until ``let_go``: Genesis' soft contacts let a held piece creep. Only after
        ``holds``. The fingers stay where they stopped."""
        self.g = self.grip_angle()
        self._hold()
        self._step(8)
        s = self.world.scene.sim.rigid_solver
        a, b = int(p.ent.links[0].idx), int(self.grip_link.idx)
        s.add_weld_constraint(a, b)
        self.table._weld = (a, b)

    def let_go(self, g_open: float, seconds: float = 0.35):
        from edwin_sim.scenes import unweld

        unweld(self.table)
        if g_open > self.g + 1e-3:
            self.grip(g_open, seconds)

    # ---------- home ----------
    def at_home(self, tol=0.05) -> bool:
        return bool(np.max(np.abs(self.q() - self.home)) < tol)

    def go_home(self, speed=None):
        """Home from anywhere: straight up a little first, around the pieces and the other arms."""
        from edwin_sim.moves_gen3 import around

        if self.at_home() and np.max(np.abs(self.target - self.home)) < 1e-6:
            return
        pl = self.planner
        pl.hold(None)
        pl.set_pieces(around(self.table, None))
        q = self.q()
        self.target = q.copy()
        p, R = pl.fk(q)
        for up in (0.0, 0.03, 0.08, 0.15):
            rise = [q]
            if up:
                a = pl.solve(p + [0, 0, up], R, q)
                if a is None:
                    continue
                rise = [q + (a - q) * f for f in np.linspace(0, 1, 6)]
            way, _ = pl.connect(rise[-1], self.home, self.g)
            if way is not None:
                tr, _ = pl.timed([rise, way], None)
                self.run(tr)
                return
        tr, _ = pl.timed([[q, self.home]], None)       # last way out: straight home
        self.run(tr)


def table_solid(L) -> Solid:
    return Solid("box", (L.TABLE_SIZE, L.TABLE_SIZE, L.TABLE_THICK), np.array([0.0, 0.0, -L.TABLE_THICK / 2]))
