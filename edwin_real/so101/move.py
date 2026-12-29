"""``do_move(arm, piece, to)`` on real SO-101 arms: the sim's own planner, the sim's names, no camera.

    t = RealTable({1: arm}, {1: place}, {"red1": Block("C2")})
    t.do_move(1, "red1", "C4")                   # {"ok", "reason", ...}

A move is planned whole with ``edwin_sim``'s planner for the SO-101 (``scenes``, ``so101``, ``mjik``), from where this arm
really stands, checked whole against the table, the risers, the other arms and the other pieces, then by ``guards.py``, then
played leg by leg.

How the grasp copes with an arm whose joints have play: the fingers open ``SIDE_GAP`` wider than the cube on each side and stop
``TIP_GAP`` over the table (3 and 4 mm in the sim, which has no play). The moving finger then pushes the cube against the fixed
one: whatever the error along the fingers' opening was, the cube ends at the same place in the hand. Across it, the error stays.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass, replace

import numpy as np

from edwin_real.guards import Refused
from edwin_real.move import NoPlan
from edwin_real.place import Place
from edwin_real.so101 import model
from edwin_real.so101.paths import Caps, Move, Path, pace, speeds, through, to_file

DEG = model.DEG
CUBE = 0.022
SIDE_GAP = 0.006             # m, each side
GAPS = (SIDE_GAP, 0.005, 0.004, 0.003)       # among other cubes there is less room: the widest that fits; the last is the sim's
TIP_GAP = 0.008              # m, the fingertips over the table
DROP = 0.002                 # m: let go this high over the table
CARRY = (0.046, 0.038)       # m: the middle of the cube's height while it's carried, the first that works (the sim: 0.038)
NEAR = 0.003                 # m: the table's margin during a measured move
WIDTH_OFF = 0.006
KEEP = 0.002                 # m: nothing but the cube it takes comes nearer than this to a piece
AT_HOME = 4.0 * DEG


@dataclass
class Block:
    """A cube at a place of the sim's board, its sides along the table's axes."""

    at: str
    side: float = CUBE


def _sim():
    """The sim's SO-101, told where its model is: asking DexSuite would load PyTorch and a simulator."""
    import edwin_sim.so101 as S

    S.model_path = lambda: model.FILE
    S.home_q = lambda: np.r_[model.HOME, 0.0]
    from edwin_sim import plancheck, scenes

    return S, scenes, plancheck


def places(board: str = "shape") -> dict:
    """The sim's places by name, {name: (x, y)} (m). ``board``: shape, tictactoe or tictactoe4: their names overlap."""
    from edwin_sim import layout as L

    n, pitch = {"shape": (5, L.PITCH), "tictactoe": (3, 0.045), "tictactoe4": (4, 0.045)}[board]
    out = {k: np.array(v, float) for k, v in L.grid(n, pitch=pitch).items()}
    for a, sl in L.corner_slots().items():
        out.update({f"s{a}_{k + 1}": np.array(xy, float) for k, xy in enumerate(sl)})
    return out


class Scene:
    """This arm, the table, every riser, the other arms at home, the pieces, the cube in the hand: what touches what, for a
    pose. On the sim's solid shapes, in this arm's base frame."""

    MANY = 40

    def __init__(self, place: Place, others: dict):
        import mujoco

        self.mj, self.place = mujoco, place
        spec = mujoco.MjSpec.from_file(model.FILE)
        w = spec.worldbody
        box = mujoco.mjtGeom.mjGEOM_BOX

        def quat(yaw):
            return [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

        def add(body, name, half, pos, yaw=0.0, margin=0.0):
            g = body.add_geom()
            g.name, g.type, g.size, g.pos, g.quat = name, box, list(half), list(pos), quat(yaw)
            g.contype = g.conaffinity = 1
            g.margin = margin

        add(w, "the table", (0.5, 0.5, 0.015), [*place.to_base([0, 0, 0])[:2], -place.pos[2] - 0.015], -place.yaw)
        for p in (place, *others.values()):
            h = max(p.pos[2], 0.002) / 2                     # an arm standing right on the table: next to nothing
            at = place.to_base(p.to_table([0.005, 0, -h]))
            add(w, f"arm {p.arm}'s riser", (0.065, 0.055, h), at, p.yaw - place.yaw, 0.006)
        for p in others.values():
            fr = w.add_frame(pos=list(place.to_base(p.pos)), quat=quat(p.yaw - place.yaw))
            fr.attach_body(mujoco.MjSpec.from_file(model.FILE).worldbody.first_body(), f"o{p.arm}_", "")
        for i in range(self.MANY):
            add(w, f"piece {i}", (0.01,) * 3, (0, 0, -5 - i), margin=KEEP)
        add(spec.body("gripper"), "held", (0.01,) * 3, (0, 0, 0))
        self.m = spec.compile()
        # its shortcut is drawn up once, here, and doesn't see what is moved later: the pieces, the cube in the hand
        self.m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
        self.d = mujoco.MjData(self.m)

        def gid(n):
            return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n)

        self.adr = [self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in model.JOINTS]
        for p in others.values():
            for n, v in zip(model.JOINTS, [*model.HOME, 0.0]):
                self.d.qpos[self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"o{p.arm}_{n}")]] = v
        self.slots = [gid(f"piece {i}") for i in range(self.MANY)]
        self.held = gid("held")
        self.names = {}
        self.word = []
        for g in range(self.m.ngeom):
            body, name = self.m.body(self.m.geom_bodyid[g]).name, self.m.geom(g).name
            if g == self.held:
                self.word.append("the held cube")
            elif body == "world":
                self.word.append("!" + name)
            elif body[0] == "o" and body[1:2].isdigit():
                self.word.append(f"!arm {body[1]}")
                self.m.geom_margin[g] = 0.004
            else:
                self.word.append(model._WORD[model._PART[body]] if "jaw" not in name else "a finger")
        self.hold(None)

    def pieces(self, blocks: dict, where: dict, height: float = 0.0):
        if len(blocks) > self.MANY:
            raise ValueError(f"{self.MANY} pieces at most")
        self.names = {}
        for g, (pid, b) in zip(self.slots, [*blocks.items(), *[(None, None)] * (self.MANY - len(blocks))]):
            if b is None:
                self.m.geom_pos[g] = (0, 0, -5 - g)
                continue
            self.names[g] = pid
            self.m.geom_size[g] = (b.side / 2,) * 3
            self.m.geom_rbound[g] = b.side
            self.m.geom_pos[g] = self.place.to_base([*where[b.at], height + b.side / 2])
            self.m.geom_quat[g] = [np.cos(self.place.yaw / 2), 0, 0, -np.sin(self.place.yaw / 2)]

    def hold(self, at, side: float = CUBE):
        """The cube in the hand, its middle at ``at`` (gripper frame), or None."""
        self.m.geom_contype[self.held] = self.m.geom_conaffinity[self.held] = int(at is not None)
        if at is not None:
            self.m.geom_pos[self.held], self.m.geom_size[self.held] = at, (side / 2,) * 3
            self.m.geom_rbound[self.held] = side

    def hits(self, q, grip: float, but: str | None = None) -> set[str]:
        """Everything that touches or comes too near. ``but``: this piece may be touched by the fingers."""
        for a, v in zip(self.adr, [*q[:5], grip]):
            self.d.qpos[a] = v
        self.mj.mj_fwdPosition(self.m, self.d)
        out = set()
        for c in self.d.contact[:self.d.ncon]:
            a, b = self.word[c.geom1], self.word[c.geom2]
            ga, gb = int(c.geom1), int(c.geom2)
            if a[0] == "!":
                a, b, ga, gb = b, a, gb, ga
            if a[0] == "!" or b[0] != "!":
                continue                                     # standing things among themselves; the arm itself: guards.py
            if gb in self.names:
                if self.names[gb] == but and a in ("a finger", "the held cube"):
                    continue
                b = "!" + self.names[gb]
            if a == "the held cube" and b == "!the table" and c.dist > -0.001:
                continue
            out.add(f"{a} - {b[1:]}")
        return out


_BASE = None


def Planner(place: Place, others: dict | None = None):
    """The sim's planner for this arm where it really stands. ``others``: {arm: Place} of the arms that stand by at home."""
    global _BASE
    if _BASE is None:
        _BASE = _planner_class()
    return _BASE(place, others or {})


def _planner_class():
    S, scenes, plancheck = _sim()

    class RealArm(plancheck.PlanArm):
        """``edwin_sim``'s arm without a simulator: what it would drive is written down instead."""

        def __init__(self, place: Place, others: dict):
            super().__init__(place.arm)
            self.place, self.others = place, others
            self.base_pos, self.base_yaw = np.asarray(place.pos, float), float(place.yaw)
            self.home = np.r_[model.HOME, 0.0]
            self.target = self.home.copy()
            self.q_lo[:5] += 4 * DEG                      # further in than the guards' 3
            self.q_hi[:5] -= 4 * DEG
            self.way: list = []
            self._scene = None
            self.itself = model.SelfCheck()

        def pan_axis(self):
            from edwin_sim import layout as L

            return self.place.to_table([L.PAN_OFFSET, 0.0, 0.0])[:2]

        @property
        def scene(self) -> Scene:
            if self._scene is None:
                self._scene = Scene(self.place, self.others)
            return self._scene

        def hits(self, q):
            """Also the arm against itself, as the guards see it: the planner looks for another way instead of being refused."""
            grip = float(q[5]) if len(q) > 5 else 0.2
            return sorted(self.scene.hits(q, grip, but=self.taking) | self.itself.hits([*q[:5], grip]))

        taking = None

        def q(self):
            return self.target.copy()

        def touching(self):
            return []

        def _drive(self, q_from, q_to, duration, settle=0.15):
            self.way.append(np.asarray(q_to, float)[:5].copy())
            self.target = np.asarray(q_to, float).copy()

        def follow(self, qs, dist, speed=0.08):
            self.way += [np.asarray(q, float)[:5].copy() for q in qs]
            self.target = np.r_[np.asarray(qs[-1], float)[:5], self.target[5]]

        def cut(self):
            """The way since the last cut, from where it was then."""
            w, self.way = self.way, [self.target[:5].copy()]
            return w

    return RealArm


def plan_move(pl, pid: str, blocks: dict, to: str, height: float = 0.0, board: str = "shape", gaps=GAPS) -> Move:
    """The whole move, from Home and back, in the sim's own steps. Raises ``NoPlan``."""
    S, scenes, _ = _sim()
    where = places(board)
    if pid not in blocks:
        raise NoPlan(f"there is no piece {pid}; there is {', '.join(sorted(blocks)) or 'none'}")
    if to not in where:
        raise NoPlan(f"there is no place {to}")
    taken = [k for k, b in blocks.items() if b.at == to]
    if taken:
        raise NoPlan(f"{to} is taken by {taken[0]}")
    b = blocks[pid]
    if not 0.012 <= b.side <= 0.035:
        raise NoPlan(f"a cube of {1000 * b.side:.0f} mm: this gripper takes 12 to 35")
    pl.scene.pieces(blocks, where, height)
    why = None
    for gap in gaps:
        for carry in CARRY:
            try:
                return _plan(pl, S, scenes, pid, b, where, to, height, gap, carry)
            except NoPlan as e:
                why = why or e
            finally:
                pl.scene.hold(None)
                pl.taking = None
    raise why


def _plan(pl, S, scenes, pid, b, where, to, height, side_gap, carry) -> Move:
    w = b.side
    wide = S.q_for_gap(w + 2 * side_gap)
    shut = S.q_for_gap(w)
    lp = np.array([S.FIXED_TIP_FACE_X + side_gap + w / 2, 0.0, S.LOW_Z - TIP_GAP + w / 2])
    lph = lp - [side_gap, 0, 0]                              # pushed against the fixed finger
    lift = height + carry
    pick, put = np.r_[where[b.at], height + w / 2], np.r_[where[to], height + w / 2 + DROP]
    legs = []

    def leg(name, then=None):
        legs.append((through(pl.cut(), name), then))

    def need(ok, why, what):
        if not ok:
            raise NoPlan(f"{what}: {why}")

    pl.target = pl.home.copy()
    pl.target[5] = wide
    pl.way = [pl.home[:5].copy()]
    pl.taking = pid
    picks = scenes.plan_grasp(pl, pick, scenes._prefer(pl, scenes._yaw_options(0.0), pick), lp, approach=lift - pick[2], all_=True)
    need(picks, "no way to hold it pointing down", f"taking {pid} at {b.at}")
    spots = {}
    chosen = None
    first = None
    for c in picks:                                          # a grasp from which the rest works too, before anything moves
        yaws = [S.wrap(k * np.pi / 2 + c[0]) for k in range(4)]
        for y in yaws:
            y = round(float(y), 6)
            if y not in spots:
                spots[y] = scenes.plan_grasp(pl, put, [y], lph, approach=lift - put[2])
        ends = [spots[round(float(y), 6)] for y in scenes._prefer(pl, yaws, put)]
        ends = [e for e in ends if e is not None]
        if not ends:
            first = first or NoPlan(f"putting it on {to}: no way to hold it pointing down there")
            continue
        pl.way, pl.target = [pl.home[:5].copy()], np.r_[model.HOME, wide]
        got, why = scenes.go_to_first(pl, [c], pick, lp)
        if got is None:
            first = first or NoPlan(f"going to {pid}: {why}")
            continue
        chosen, rest = _carry(pl, S, scenes, c, pick, put, lp, lph, lift, ends, w, shut)
        if chosen:
            break
        first = first or NoPlan(rest)
    if not chosen:
        raise first
    legs = [(through(x, n), a) for x, n, a in rest(pl)]
    return Move(legs, {"arm": pl.id, "piece": pid, "from": b.at, "to": to, "side": w, "height": height, "grip_start": wide,
                       "shut": shut, "held": lph.tolist(), "side_gap": side_gap})


def _carry(pl, S, scenes, c, pick, put, lp, lph, lift, ends, w, shut):
    """From over the piece: down, up, across, down, up, home. Returns (True, what gives the legs) or (False, why)."""
    yaw, wide = c[0], pl.target[5]
    over = np.r_[pick[:2], lift]
    out = [(pl.cut(), "over the piece", None)]
    ok, why = pl.move_line(over, pick, yaw, lp, step=0.01)
    if not ok:
        return False, f"going down to it: {why}"
    out.append((pl.cut(), "down to it", shut))
    pl.target[5] = shut
    pl.scene.hold(lph, w)
    try:
        a0 = pl.fk_world(pl.target, lph)[0]
        up = np.r_[a0[:2], lift]
        ok, why = pl.move_line(a0, up, yaw, lph, step=0.02)
        if not ok:
            return False, f"lifting it: {why}"
        legs, y1, why = scenes.plan_cube_carry(pl, up, np.r_[put[:2], lift], yaw, ends, lph, down=put)
        if legs is None:
            return False, f"carrying it: {why}"
        for qs, _ in legs:
            pl.follow(qs, 0.0)
        out.append((pl.cut(), "carrying it over", None))
        ok, why = pl.move_line(np.r_[put[:2], lift], put, y1, lph, step=0.01)
        if not ok:
            return False, f"putting it down: {why}"
        out.append((pl.cut(), "putting it down", wide))
    finally:
        pl.scene.hold(None)
    pl.target[5] = wide
    ok, why = pl.move_line(put, np.r_[put[:2], lift], y1, lph, step=0.01)
    if not ok:
        return False, f"leaving it: {why}"
    pl.come_back(lph)
    out.append((pl.cut(), "back home", None))
    return True, lambda _: out


def contacts(pl, mv: Move, blocks: dict, board: str = "shape", speed: float = 1.0) -> dict:
    """The path really sent, every half degree, in the sim's model: everything it touches or comes too near to, but the cube
    between its fingers. And how fast, how strong, how low it goes."""
    where = places(board)
    i = mv.info
    h, pid = i["height"], i["piece"]
    sc, held = pl.scene, np.array(i["held"])
    grip, holding, hits, looked, seconds, low = i["grip_start"], False, [], 0, 0.0, np.inf
    top, weight = {"joint": np.zeros(5), "hand": 0.0}, 0.0
    now = dict(blocks)
    for k, (p, then) in enumerate(mv.legs):
        f = pace(p, Caps.slow(speed))
        v = speeds(f)
        top = {"joint": np.maximum(top["joint"], v["joint"]), "hand": max(top["hand"], v["hand"])}
        weight = max(weight, float(np.abs(model.weight_torque(f.q)).max()))
        n = int(np.ceil(np.abs(np.diff(f.q, axis=0)).max(axis=1).sum() / (0.5 * DEG))) + 1
        sc.pieces({a: b for a, b in now.items() if not (holding and a == pid)}, where, h)
        sc.hold(held if holding else None, i["side"])
        for t in np.linspace(0, f.seconds, n):
            q = f.at(np.array([t]))[0]
            looked += 1
            x = sc.hits(q, grip, but=pid)
            if x:
                hits.append((k + 1, round(float(t), 2), sorted(x)))
        low = min(low, min(float(o[..., 2].min()) for o in model.outline(model.full(f.q, grip))[1:]) + pl.place.pos[2])
        seconds += f.seconds
        if then is not None:
            grip = then
            holding = not holding
            if not holding:
                R, x = model.frames(p.q[-1])
                end = pl.place.to_table(x[0, 4] + R[0, 4] @ held)
                now[pid] = replace(now[pid], at=i["to"])
    sc.hold(None)
    goal = np.r_[where[i["to"]], h + i["side"] / 2]
    return {"hits": hits, "looked": looked, "seconds": seconds, "lowest_mm": round(1000 * low, 1), "cube_off_mm":
            np.round(1000 * (end - goal), 2).tolist(), "joint_deg_s": np.round(top["joint"] / DEG, 1).tolist(),
            "hand_mm_s": round(1000 * top["hand"], 1), "weight_Nm": round(weight, 2)}


@contextlib.contextmanager
def near_the_table(arm, place: Place, needed: float):
    """The guards with this arm's own table, its margin brought down for one move, if the table was measured."""
    g = arm.guards
    old = (g.floor, g.margin)
    g.floor = place.floor()
    try:
        if needed < g.margin:
            if not place.measured:
                raise Refused("this goes near the table, and nobody has measured where the table is: touch the four marks first")
            g.margin = NEAR
        yield
    finally:
        g.floor, g.margin = old


class RealTable:
    def __init__(self, links: dict, places_: dict, blocks: dict, board: str = "shape", say=print):
        """``links``: {arm: driver.Arm}; ``places_``: {arm: Place}; ``blocks``: {piece: Block}; ``board``: whose names."""
        self.links, self.places, self.blocks, self.board, self.say = links, places_, dict(blocks), board, say
        self._planners: dict = {}

    def planner(self, arm: int):
        if arm not in self._planners:
            self._planners[arm] = Planner(self.places[arm], {a: p for a, p in self.places.items() if a != arm})
        return self._planners[arm]

    def do_move(self, arm: int, piece: str, to: str, height: float = 0.0, with_block: bool = True, speed: float = 1.0,
                keep: str | None = None) -> dict:
        """The same call as ``edwin_sim.api.do_move``. Never raises for a refusal: it says why. ``height``: the same move this
        much higher. ``with_block`` False: with nothing in the fingers. ``keep``: the joint path is written there."""
        if arm not in self.links:
            return {"ok": False, "reason": f"arm {arm} isn't connected", "moved": False}
        link = self.links[arm]
        try:
            for a, x in self.links.items():                  # one arm moves, the others stand at home
                off = np.abs(x.read().q[:5] - model.HOME).max()
                if off > AT_HOME:
                    raise Refused(f"arm {a} isn't at Home ({off / DEG:.0f} deg off): 'home' first")
            pl = self.planner(arm)
            mv = plan_move(pl, piece, self.blocks, to, height, self.board)
            c = contacts(pl, mv, self.blocks, self.board, speed)
            if c["hits"]:
                raise NoPlan(f"on the way, {c['hits'][0][2][0]}")
            if keep:
                with open(keep, "w") as f:
                    json.dump(to_file(mv), f)
            out = play(link, mv, self.places[arm], with_block, speed, self.say)
        except (NoPlan, Refused) as e:
            return {"ok": False, "reason": f"arm {arm}: {piece} to {to}: {e}; refused before moving", "moved": False}
        if out["ok"] and out["moved"] and with_block and not height:
            self.blocks[piece] = replace(self.blocks[piece], at=to)
        return out


def play(link, mv: Move, place: Place, with_block: bool = True, speed: float = 1.0, say=print) -> dict:
    """Play a whole move. Every leg is checked before the first one goes. If the fingers close on nothing, or on something that
    isn't the cube, it opens them, goes back the way it came and says so."""
    i = mv.info
    now = link.read()
    low = min(float((model.outline(model.full(p.q, i["grip_start"]))[k][..., 2]).min()) for p, _ in mv.legs for k in range(1, 6))
    with near_the_table(link, place, low + place.pos[2]):
        at, grip, seconds, lowest = now.q[:5], i["grip_start"], 0.0, np.inf
        for p, then in mv.legs:
            f = link.prepare(p, speed, at, grip)
            seconds += f.seconds
            lowest = min(lowest, float(link.guards.lowest(f.q, grip)[0].min()))
            at, grip = f.q[-1], grip if then is None else then
        out = {"ok": True, "reason": "done", "moved": False, "planned_s": round(seconds, 1), "lowest_mm": round(1000 * lowest, 1)}
        say(f"arm {i['arm']}: {i['piece']} to {i['to']}: checked whole, {len(mv.legs)} legs, {seconds:.0f} s of motion, never closer "
            f"than {1000 * lowest:.0f} mm to the table")
        if not link.go:
            return dict(out, reason="checked, NOT sent (no --go)")
        t0 = link.clock.now()
        link.gripper(i["grip_start"])
        out["moved"] = True
        holding, off, back = False, [], []
        for k, (p, then) in enumerate(mv.legs):
            r = link.follow(Path(p.t, p.q, p.name), speed, f"{k + 1} of {len(mv.legs)}, {p.name}")
            off.append(round(r.tip_off_mm, 1))
            back.append(p)
            if then is None:
                continue
            if not holding and then < i["grip_start"]:       # closing: asked further than the cube is wide, so it squeezes
                got = link.gripper(max(link.guards.lo[5], then - 12 * DEG))
                if with_block:
                    wrong = ("the fingers closed on nothing" if not got["holds"] else f"the fingers stopped at {got['mm']:.0f} mm, and "
                             f"the cube is {1000 * i['side']:.0f} wide" if abs(got["mm"] / 1000 - i["side"]) > WIDTH_OFF else "")
                    if wrong:
                        link.gripper(i["grip_start"])
                        for x in back[::-1]:
                            link.follow(Path(x.t, x.q[::-1], "back the way it came"), speed)
                        return dict(out, ok=False, reason=f"{wrong}; it opened them and went back", s=round(link.clock.now() - t0, 1))
                holding = True
            else:
                link.gripper(then)
                holding = False
        return dict(out, s=round(link.clock.now() - t0, 1), tip_off_mm=off, end_q=np.round(link.read().q, 4).tolist())


def save(mv: Move, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        json.dump(to_file(mv), f)
