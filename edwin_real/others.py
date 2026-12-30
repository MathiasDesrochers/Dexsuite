"""The other arms of the table: does this one come near them on its way?

The guards know one arm and its table. Four arms around one table reach each other, so before a command moves one of them
the three others are read (``around``), and every path is checked against where they are at that moment. Where they stand:
as their marks say, once this arm and the other have done theirs. Before that, as somebody said (``place.told``). Without that
all that's known is that the four stand as in the sim, not which one stands where: each is tried at every place it may have. An arm that doesn't answer is switched
off, and an arm without power sinks: it's taken where it was last seen, and kept farther away from. One that ``table.json`` leaves
out and that doesn't answer was taken off the table: it doesn't count.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field

import numpy as np

from edwin_real import home_folder, model, shape

DEG = model.DEG
KEEP_MARKS = 0.025      # m: a path comes no nearer than this to another arm, once the marks have said where both stand. An arm leaves its
#                         path by 0.8 deg at most (1 cm at the hand), and the camera's cable sticks out
KEEP = 0.060            # m: the same if nobody measured where they stand
KEEP_TOLD = 0.100       # m: the same where somebody said where they stand: that's to a few cm, and there's no second guess
KEEP_OFF = 0.100        # m: the same for one that doesn't answer
SLACK = 0.003           # m: an arm that starts nearer than that may go away, or stay as near
FAR = 0.5               # m: beyond this it doesn't matter how far
STEP = 0.015            # m: no part of the arm goes much farther than this between two checked poses
LEVER = np.array([0.81, 0.81, 0.53, 0.30, 0.28, 0.14])      # m: no part of the arm, its camera included, is ever farther than this
#                                                            from the axis of each joint (from 20,000 poses, a little added)


@dataclass
class Seen:
    """Another arm as it was when it was read."""

    q: np.ndarray
    grip: float
    where: list                       # [(what to call it, base position (m), yaw)]: every place it may stand
    keep: float = KEEP
    off: bool = False
    when: str = ""


class Pair:
    """This arm and another one, their solid parts as in ``body.SelfCheck``. ``camera``: this arm has one on its hand. The other one
    always counts as if it had."""

    def __init__(self, camera: bool = True):
        import mujoco

        self.mj = mj = mujoco
        top = mj.MjSpec()
        for who in ("me ", "it "):
            stand = top.worldbody.add_body(name=who + "stand", mocap=True)
            top.attach(self._arm(camera or who == "it "), prefix=who, frame=stand.add_frame())
        m = self.m = top.compile()
        self.d = mj.MjData(m)
        self.parts, self.adr, self.fingers, self.stand = {}, {}, {}, {}
        for who in ("me ", "it "):
            self.parts[who] = [g for g in range(m.ngeom)
                               if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(who)]
            self.adr[who] = [int(m.joint(who + n).qposadr[0]) for n in model.JOINTS]
            self.fingers[who] = [int(m.joint(who + n).qposadr[0]) for n in (
                "right_finger_bottom_joint", "left_finger_bottom_joint", "right_finger_tip_joint", "left_finger_tip_joint")]
            self.stand[who] = int(m.body_mocapid[m.body(who + "stand").id])
        self._points: dict = {}
        self._dirs = shape.directions(400)
        self._one = threading.Lock()

    def _arm(self, camera):
        mj = self.mj
        s = mj.MjSpec.from_file(shape.MODEL)
        for k in model.camera_solids() if camera else ():
            g = s.body("gripper_base_link").add_geom()
            q = np.zeros(4)
            mj.mju_mat2Quat(q, np.asarray(k["R"], float).flatten())
            g.name, g.pos, g.quat = k["name"], list(k["pos"]), list(q)
            if k["shape"] == "box":
                g.type, g.size = mj.mjtGeom.mjGEOM_BOX, list(np.asarray(k["size"]) / 2)
            else:
                g.type, g.size = mj.mjtGeom.mjGEOM_CYLINDER, [k["size"][0], k["size"][1] / 2, 0]
            g.contype, g.conaffinity, g.group = 1, 1, 3
        return s

    def put(self, who: str, pos=None, yaw: float = 0.0, q=None, grip: float | None = None):
        """``who``: "me " or "it "."""
        if pos is not None:
            self.d.mocap_pos[self.stand[who]] = pos
            self.d.mocap_quat[self.stand[who]] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        if q is not None:
            self.d.qpos[self.adr[who]] = q
        if grip is not None:
            x = shape.OPEN + float(np.clip(grip, 0, 1)) * (shape.CLOSED - shape.OPEN)          # as shape.set_fingers
            self.d.qpos[self.fingers[who]] = [x, -x, 0.149 - 0.676 * x, 0.149 - 0.676 * x]

    def gap(self) -> tuple[float, str, str]:
        """(m between the two arms, my part, its part). ``FAR``: at least that."""
        m, d, mj = self.m, self.d, self.mj
        mj.mj_kinematics(m, d)
        A, B = self.parts["me "], self.parts["it "]
        r = m.geom_rbound
        least = np.linalg.norm(d.geom_xpos[A][:, None] - d.geom_xpos[B][None], axis=2) - r[A][:, None] - r[B][None]
        best, mine, its, seg = FAR, "", "", np.zeros(6)
        for k in np.argsort(least, axis=None):
            i, j = divmod(int(k), len(B))
            if least[i, j] >= best:
                break
            x = mj.mj_geomDistance(m, d, A[i], B[j], best, seg)
            if x < 0.001:                             # now and then it says 0 for two parts far apart, in one exact pose
                x = max(x, min(self._at_least(A[i], B[j]), best))
            if x < best:
                best, mine, its = float(x), self._name(A[i]), self._name(B[j])
        return best, mine, its

    def _at_least(self, a: int, b: int) -> float:
        """The two parts are at least this far apart (m; under 0: nothing says they are). Seen along any direction, the
        space between two convex parts is never more than the space between them."""
        lo, hi = [], []
        for g in (a, b):
            if g not in self._points:
                self._points[g] = self._outline(g)
            R, p = self.d.geom_xmat[g].reshape(3, 3), self.d.geom_xpos[g]
            along = self._points[g] @ (self._dirs @ R).T + self._dirs @ p
            lo.append(along.min(axis=0))
            hi.append(along.max(axis=0))
        return float((lo[1] - hi[0]).max())

    def _outline(self, g: int) -> np.ndarray:
        m, s = self.m, self.m.geom_size[g]
        if m.geom_type[g] == self.mj.mjtGeom.mjGEOM_BOX:
            return np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * s
        if m.geom_type[g] == self.mj.mjtGeom.mjGEOM_CYLINDER:
            a = np.linspace(0, 2 * math.pi, 36, endpoint=False)
            r = s[0] / math.cos(math.pi / 36)                                # around the circle, not inside it
            return np.array([[r * math.cos(x), r * math.sin(x), z] for x in a for z in (-s[1], s[1])])
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
        return shape.extremes(v, shape.directions(3000))

    def _name(self, g: int) -> str:
        from edwin_real.body import _GROUP, _NAME

        n = self.m.geom(g).name[3:]
        if n:
            return "the camera" if n.startswith("camera") else "the camera's collar"
        return _NAME[_GROUP.get(self.m.body(self.m.geom_bodyid[g]).name[3:], 0)]


@dataclass
class Others:
    """What the guards ask (``Guards.others``). ``arms``: {number: Seen}; ``me``: (base position, yaw) of this arm.
    ``links``: {number: driver.Arm} of the arms this program is connected to: they are read again at every question."""

    arms: dict
    me: tuple = field(default_factory=lambda: _sim_place(1))
    pair: Pair = field(default_factory=Pair)
    links: dict = field(default_factory=dict)

    def check(self, p, grip: float) -> list[str]:
        """Why this path comes too near another arm, for each arm it does."""
        self.refresh(self.links)
        gone = np.r_[0.0, np.cumsum(np.abs(np.diff(p.q, axis=0)) @ LEVER)]          # no part of the arm has gone farther than this
        rows = np.unique(np.r_[0, np.searchsorted(gone, np.arange(STEP, gone[-1], STEP)), len(p.q) - 1])
        return self._no([(p.q[i], grip, f"at {p.t[i]:.1f} s") for i in rows], gone[rows])

    def gripper(self, q, now: float, to: float) -> list[str]:
        """The same for the fingers opening or closing where the arm is."""
        self.refresh(self.links)
        return self._no([(q, x, "with its fingers there") for x in np.linspace(now, to, 5)])

    def keeps(self, of=None) -> float:
        """The most any of them is kept away (m). ``of``: only these numbers."""
        return max([self._keep(s) for k, s in self.arms.items() if of is None or k in of], default=0.0)

    @staticmethod
    def _keep(s) -> float:
        return max(s.keep, KEEP_OFF if s.off else 0.0)

    def spare(self, q, grip: float) -> float:
        """How much farther than it must this pose is from the nearest of them (m)."""
        with self.pair._one:
            return min([x - self._keep(self.arms[k]) for k, (x, _) in self.nearest(q, grip).items()], default=FAR)

    def boxes(self, here, but=()) -> tuple:
        """For the planner, ({name: Solid}, how far to stay from them (m)): the arms that aren't in ``but`` (those it knows already),
        where they are now, a box around each part. ``here``: this arm's ``place.Place``, in the axes the planner uses. One that may
        stand in several places is left out: the guards ask about it all the same."""
        from edwin_sim.gen3lite_plan import Solid

        m, d, out = self.pair.m, self.pair.d, {}
        R = model.rz(here.yaw - self.me[1])
        keep = min([self._keep(s) for k, s in self.arms.items() if k not in but and len(s.where) == 1], default=0.0)
        with self.pair._one:
            for k, s in self.arms.items():
                if k in but or len(s.where) > 1:
                    continue
                self.pair.put("it ", s.where[0][1], s.where[0][2], s.q, s.grip)
                self.pair.mj.mj_kinematics(m, d)
                for i, g in enumerate(self.pair.parts["it "]):
                    at, half = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
                    X = d.geom_xmat[g].reshape(3, 3)
                    out[f"arm {k} {i}"] = Solid("box", tuple(2 * (half + self._keep(s) - keep)),
                                                np.asarray(here.pos) + R @ (d.geom_xpos[g] + X @ at - np.asarray(self.me[0])), R @ X)
        return out, keep

    def refresh(self, links: dict):
        """Where they are now, for arms this program is connected to: {number: driver.Arm}."""
        from edwin_real.guards import Refused

        for k in self.arms:
            if k in links:
                s = links[k].read()
                if not s.still:
                    raise Refused(f"arm {k} is moving: one at a time")
                self.arms[k].q, self.arms[k].grip = s.q, s.grip if np.isfinite(s.grip) else 0.0

    def nearest(self, q, grip: float) -> dict:
        """{number: (m, where it would stand)}: the nearest each one can be to this pose."""
        out = {}
        for k, s in self.arms.items():
            r = [(self._gaps(s, w, [(q, grip, "")])[0][0], w[0]) for w in s.where]
            out[k] = min(r)
        return out

    def _gaps(self, s, where, poses, gone=None, keep: float = 0.0):
        """How near each pose is: [(m, my part, its part)]. With ``gone``, how far any part of this arm may have gone by each
        pose: where it can't have come nearer than ``keep`` (or than it was at the start) it isn't worked out, and says inf."""
        self.pair.put("me ", *self.me)
        self.pair.put("it ", where[1], where[2], s.q, s.grip)
        out, last, room = [], 0, -1.0
        for i, (q, grip, _) in enumerate(poses):
            if gone is not None and i < len(poses) - 1 and gone[i] - gone[last] < room:
                out.append((np.inf, "", ""))
                continue
            self.pair.put("me ", q=q, grip=grip)
            out.append(self.pair.gap())
            last, room = i, out[-1][0] - min(out[0][0] - SLACK, keep) - 0.002
        return out

    def _no(self, poses, gone=None) -> list[str]:
        no = []
        with self.pair._one:
            for k, s in self.arms.items():
                keep, worst = self._keep(s), None
                for w in s.where:
                    g = self._gaps(s, w, poses, gone, keep)
                    far = np.array([x[0] for x in g])
                    bad = far < min(far[0] - SLACK, keep)
                    if bad.any():
                        i = int(np.argmin(np.where(bad, far, np.inf)))
                        if worst is None or far[i] < worst[0]:
                            worst = far[i], g[i], poses[i][2], w[0]
                if worst:
                    x, (_, mine, its), when, w = worst
                    no.append(f"{mine} comes {f'{1000 * x:.0f} mm from' if x > 0 else 'into'} arm {k}, {its}, {when}"
                              f"{f' (if it stands {w})' if w else ''}; it keeps {1000 * keep:.0f}"
                              + (f". Arm {k} doesn't answer: that's where it was {s.when}" if s.off else ""))
        return no


# ---- where they are --------------------------------------------------------------------------------------------------
def _sim_place(arm: int):
    from edwin_sim import layout_gen3_lite as L

    pos, yaw = L.arm_base_pose(arm)
    return np.asarray(pos, float), float(yaw)


def _measured(arm: int):
    from edwin_real.place import kept

    p = kept(arm)
    return (p.pos, p.yaw) if p else None


def standing(me: int, others) -> tuple[tuple, dict]:
    """(this arm's place, {number: [(what to call it, position, yaw)]}). By the marks, else as somebody said (``told``): both
    count from the table's middle, and an arm whose marks are far from what was said has none (``place.kept``)."""
    from edwin_real.place import told

    mine, said = _measured(me), told(me)
    side = {2: "on its left", 3: "opposite", 4: "on its right"}                      # seen from the sim's place 1
    out = {}
    for k in others:
        its = (_measured(k) if mine or (said and told(k)) else None) or (told(k) if said else None)
        out[k] = [("", *its)] if its else None
    p1, y1 = _sim_place(1)
    here = mine or said or (p1, y1)
    if all(out.values()):
        return here, out
    c, s = math.cos(here[1] - y1), math.sin(here[1] - y1)       # nobody knows where one stands: at any place of the sim's table,
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])          # turned so that its place 1 is this arm's
    any_ = [(side[n], here[0] + R @ (p - p1), y + here[1] - y1) for n, p, y in ((n, *_sim_place(n)) for n in (2, 3, 4))]
    return here, {k: v or any_ for k, v in out.items()}


# ---- where they were last --------------------------------------------------------------------------------------------
def _file() -> str:
    return os.path.join(home_folder(), "last_seen.json")


def last_seen() -> dict:
    with suppress(OSError, ValueError):
        with open(_file()) as f:
            return json.load(f)
    return {}


_LOCK = threading.Lock()


def saw(serial: str, s, when: str | None = None):
    """Keep where this arm is, for the day it doesn't answer."""
    with _LOCK:
        d = last_seen()
        d[serial] = {"q_deg": np.round(np.asarray(s.q) / DEG, 1).tolist(), "grip": round(float(s.grip), 2),
                     "when": when or time.strftime("%Y-%m-%d %H:%M")}
        os.makedirs(home_folder(), exist_ok=True)
        with open(_file() + ".new", "w") as f:
            json.dump(d, f, indent=1)
        os.replace(_file() + ".new", _file())


def around(login, me: int, camera: bool = True) -> Others | None:
    """The other arms that have a seat, read now, all at once. None: there are none. Raises ``Refused`` if one is moving,
    or doesn't answer and was never seen."""
    from edwin_real import seats

    serial = {n: seats.serial_at("gen3_lite", n) for n in seats.seats_for("gen3_lite") if n != me}
    serial = {n: s for n, s in serial.items() if s}
    if not serial:
        return None
    got: dict = {}
    t = [threading.Thread(target=lambda n=n, s=s: got.update({n: _read(login, s)}), daemon=True) for n, s in serial.items()]
    [x.start() for x in t]
    [x.join(20.0) for x in t]
    serial = _that_count(serial, [n for n, r in got.items() if r is not None])
    return _as_they_are(me, serial, got, Pair(camera)) if serial else None


def _that_count(serial: dict, got) -> dict:
    """Of these arms, {number: serial}, those that are on the table. ``got``: the numbers of those that answered: they count anyway."""
    from edwin_real.place import off_the_table

    return {n: s for n, s in serial.items() if n in got or not off_the_table(n)}


@contextlib.contextmanager
def together(login, go: bool = False, camera: bool = True, say=print, logs: str | None = None, name: str = "together",
             plug: dict | None = None):
    """Every arm that has a seat and answers, connected for as long as this lasts: {number: driver.Arm}. Each one's guards know
    the others: those are read again before each of its moves; one that doesn't answer is where it was last seen. ``plug``: what
    ``doctor.gen3_serials`` just said, if somebody asked already."""
    from edwin_real import doctor, guards, seats, usb
    from edwin_real.driver import Arm, ArmError

    serial = {n: s for n in seats.seats_for("gen3_lite") if (s := seats.serial_at("gen3_lite", n))}
    plug, links = doctor.gen3_serials(login) if plug is None else plug, {}
    pair = Pair(camera)
    if logs:
        os.makedirs(logs, exist_ok=True)
    with contextlib.ExitStack() as st:
        for n, s in serial.items():
            if s in plug:
                log = os.path.join(logs, time.strftime(f"%Y%m%d-%H%M%S-{name}-arm{n}.jsonl")) if logs else None
                links[n] = st.enter_context(Arm(usb.ARM_IP, login, guards.make(camera=camera), go=go, plug=plug[s], expect=s, say=say,
                                                log=log, undo_dir=os.path.join(home_folder(), "undo")))
        now = {n: a.read() for n, a in links.items()}
        for n, a in links.items():
            rest = {k: s for k, s in _that_count(serial, links).items() if k != n}
            if rest:
                a.guards.others = _as_they_are(n, rest, now, pair)
                a.guards.others.links = {k: x for k, x in links.items() if k != n}
        try:
            yield links
        finally:
            for a in links.values():
                with suppress(ArmError):
                    saw(a.serial, a.read())


def _as_they_are(me: int, serial: dict, got: dict, pair: Pair) -> Others:
    """What this arm's guards need: ``serial``: {number: serial} of the others, ``got``: {number: state} of those that answered."""
    from edwin_real.guards import Refused
    from edwin_real.place import told

    mine, where = standing(me, serial)
    keep = {n: KEEP_MARKS if _measured(me) and _measured(n) else KEEP_TOLD if told(me) else KEEP for n in serial}
    arms = {}
    for n, s in serial.items():
        r = got.get(n)
        if r is not None:
            if not r.still:
                raise Refused(f"arm {n} is moving: one at a time")
            saw(s, r)
            arms[n] = Seen(r.q, r.grip if np.isfinite(r.grip) else 0.0, where[n], keep[n])
            continue
        old = last_seen().get(s)
        if old is None:
            raise Refused(f"arm {n} has a seat, doesn't answer and was never seen here: where it is isn't known. If nothing "
                          "of it is within reach, say so with --alone")
        arms[n] = Seen(np.array(old["q_deg"]) * DEG, old["grip"], where[n], keep[n], True, old["when"])
    return Others(arms, mine, pair)


def _read(login, serial: str):
    """This arm's state, or None: nothing answers with its number. Looks where it was plugged in last, and at plugs that
    are nobody's."""
    from edwin_real import doctor, guards, usb
    from edwin_real.driver import Arm, LinkLost

    kept = doctor.sockets()
    for p in usb.plugs():
        at = usb.where(p.name)
        if p.ours and p.addressed and (at == kept.get(serial) or at not in kept.values()):
            with suppress(LinkLost):
                with Arm(usb.ARM_IP, login, guards.Guards(), plug=p.name, say=lambda *_: None) as arm:
                    if arm.serial == serial:
                        return arm.read()
    return None
