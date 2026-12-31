"""The scripted moves of the Gen3 lite: take a piece straight down, carry it, put it down, go home.

``plan`` works out the whole move before anything moves (MuJoCo only: ``gen3lite_plan.Planner``) and says why when there
is none; ``run_move`` plays it in Genesis. A move is three motions without a stop in between: home to the piece, the
piece to its place, the place to home.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from edwin_sim import gen3lite as G
from edwin_sim.gen3lite_plan import Planner, Solid, Traj

TIP_GAP = 0.004        # m: the fingertips stop this far above the table
SIDE_GAP = 0.006       # m: the fingers open this much wider than the piece, each side
LIFT = 0.060           # m: a piece travels with its underside this high, over the others (cubes are 0.040)
DROP = 0.0015          # m: let go this high above its resting height
OVER_RACK = 0.008      # m: the fingertips stop this far above the rack (the planner keeps 4 mm, and opening lowers them)
HANG = 0.002           # m: the fingertips stop this far above a disc's middle: its lower half hangs free
SLOW = (0.035, 0.10)   # the hand no faster than 0.10 m/s in the last 35 mm to and from a piece
PLACE_TOL = 0.005


@dataclass
class Grasp:
    """How a piece may be held: the hand's yaws, how far the hand's frame is above the piece's middle, the fingers."""
    yaws: list
    up: float
    g_open: float
    g_hold: float
    ahead: float = 0.0         # m: how much farther out than the piece's middle a leaning hand takes it


@dataclass
class Plan:
    to_piece: Traj
    carry: Traj
    back: Traj
    grasp: Grasp
    yaw_pick: float
    yaw_place: float

    @property
    def seconds(self):
        return self.to_piece.duration + self.carry.duration + self.back.duration


# m: the fingers are a little closer together toward the hand (5 deg at a cube's width, by Kinova's meshes): they hold a cube by its
# top edges, all along them if the hand is straight, by the corner nearest to the hand if it leans. That corner is this far, and h/2 x
# tan(lean), from the middle of the cube: without moving the hand out as much the cube swings, and falls (S22, in physics, nothing
# but the fingers holding it, from 13 deg on).
AHEAD = 0.006


def cube_grasp(side: float, yaw: float, height: float | None = None, lean: float = 0.0, tip_gap: float | None = None,
               side_gap: float | None = None) -> Grasp:
    """``lean``: the hand leans that much (``gen3lite.hand_leaning``): ``up`` is then along the hand, and the lowest edge of the
    fingers stops ``tip_gap`` over the table."""
    h = side if height is None else height
    if lean:
        gap, wide = TIP_GAP if tip_gap is None else tip_gap, SIDE_GAP if side_gap is None else side_gap
        up = (G.Grip.low(round(lean, 6)) + gap - h / 2) / math.cos(lean)
        half = h / 2 / math.cos(lean) - side / 2 * math.tan(lean)               # the pads' part that faces the piece all across
        z = (max(up - half, 0.120), min(up + half, max(G.Grip.tip_z(g) for g in np.linspace(0.0, 0.6, 13)) - 0.004))
        return Grasp([G.wrap(yaw + k * math.pi / 2) for k in range(4)], up, G.Grip.angle_for(side + 2 * wide, *z),
                     G.Grip.angle_for(side, *z), h / 2 * math.tan(lean) + AHEAD * min(1.0, math.degrees(lean) / 10))
    tip = max(G.Grip.tip_z(g) for g in np.linspace(0.0, 0.6, 13))
    up = tip + TIP_GAP - h / 2                        # hand's frame above the piece's middle
    z = (max(tip + TIP_GAP - h, 0.120), tip - 0.004)  # the heights of the hand's frame where the pads face the piece
    return Grasp([G.wrap(yaw + k * math.pi / 2) for k in range(4)], up, G.Grip.angle_for(side + 2 * SIDE_GAP, *z),
                 G.Grip.angle_for(side, *z))


def disc_grasp(d: float, thick: float, axis_yaw: float) -> Grasp:
    """A disc standing on its edge, held across its thickness by its upper half."""
    tip = G.Grip.tip_z(G.Grip.angle_for(thick, 0.145, 0.158))
    z = (tip - (d / 2 - HANG), tip - 0.003)
    # the fingers open along the hand's y: the hand's x is a quarter turn from the disc's axis
    return Grasp([G.wrap(axis_yaw + math.pi / 2), G.wrap(axis_yaw - math.pi / 2)], tip + HANG,
                 G.Grip.angle_for(thick + 2 * SIDE_GAP, *z), G.Grip.angle_for(thick, *z))


def _time(a, b):
    """About how long a joint move takes (speed and acceleration limits)."""
    d = np.abs(np.asarray(a) - np.asarray(b))
    return float(np.max(np.where(d > G.QD_MAX ** 2 / G.QDD_MAX, d / G.QD_MAX + G.QD_MAX / G.QDD_MAX,
                                 2 * np.sqrt(d / G.QDD_MAX))))


def held_solid(piece: Solid, hand_pos, hand_R) -> Solid:
    return Solid(piece.shape, piece.size, hand_R.T @ (np.asarray(piece.pos) - hand_pos), hand_R.T @ piece.R)


def _raised_carry(pl: Planner, qa, qb, g, rises=(0.0, 0.05, 0.10, 0.18)):
    """From above the piece to above the place: a joint move; else the same higher up; else around (RRT)."""
    why = ""
    pa, Ra = pl.fk(qa)
    pb, Rb = pl.fk(qb)
    for r in rises:
        if r == 0.0:
            up, dn = [qa], [qb]
        else:
            up, _ = pl.line(qa, pa + [0, 0, r], Ra, g, step=0.02)
            dn, _ = pl.line(qb, pb + [0, 0, r], Rb, g, step=0.02)
            if up is None or dn is None:
                continue
        path, w = pl.joint(up[-1], dn[-1], g)
        why = why or w
        if path is not None:
            return up + path[1:] + dn[::-1][1:], ""
    path, w = pl.connect(qa, qb, g)
    return (path, "") if path is not None else (None, why or w)


def plan(pl: Planner, pid: str, piece: Solid, others: dict, grasp: Grasp, target, place_yaws, above_place=LIFT,
         q_start=None, tries=24, stand=()) -> tuple:
    """The whole move of ``piece`` (its pose now) to ``target`` (its middle's place, world), the hand at one of
    ``place_yaws`` there. ``others``: every other piece. ``above_place``: how far over the target it arrives. ``stand``:
    the fixed parts the piece leans on now (a disc's two blocks): it may touch those as it leaves.
    Returns (Plan or None, why)."""
    home = pl.home if q_start is None else np.asarray(q_start, float)
    lean = getattr(pl, "lean", 0.0)
    up = np.array([0.0, 0.0, grasp.up])
    if lean:                                          # along the hand, which leans, and a little farther out
        up = -pl.hand(pl.out)[:, 2] * grasp.up + grasp.ahead * np.array([math.cos(pl.out), math.sin(pl.out), 0.0])
    p_pick, p_place = np.asarray(piece.pos, float) + up, np.asarray(target, float) + up

    def ends(p, yaws, lift):
        out = []
        for y in pl.yaws(yaws) if lean else yaws:
            R = pl.hand(y) if lean else G.hand_down(y)
            for q in pl.solutions(p + [0, 0, lift], R):
                out.append((y, R, q))
        return out

    picks, places = ends(p_pick, grasp.yaws, LIFT), ends(p_place, place_yaws, above_place)
    if not picks:
        return None, f"{pid} is out of reach"
    if not places:
        return None, "the place is out of reach"
    pairs = sorted(((_time(home, a[2]) + _time(a[2], b[2]) + _time(b[2], pl.home), i, j)
                    for i, a in enumerate(picks) for j, b in enumerate(places)
                    if not lean or math.cos(a[0] - b[0]) > 0.999), key=lambda x: x[0])      # turned half around, a leaning hand
    #                                                                     would put the piece down on its edge
    downs, lands, first = {}, {}, ""
    here = {pid: piece, **others}

    def fail(w):
        nonlocal first
        first = first or w

    def joined(find, whole, g, skip=()):
        """A way (``find``), and the whole motion with it (``whole``), its corners rounded. A way is looked for at every ``STEP``, a motion
        is checked much finer: a way that just grazes something is then refused. A leaning hand passes closer to its neighbours:
        for it a way with more air is looked for."""
        why = ""
        for pl.more in (0.0, 0.004, 0.010) if lean else (0.0,):
            way, w = find()
            pl.more = 0.0
            if way is None:
                return None, why or w
            tr, w = pl.timed(whole(way), g, skip=skip, slow=SLOW)
            if tr is not None:
                return tr, ""
            why = why or w
        return None, why

    n = 0
    for _, i, j in pairs:
        if n >= tries:
            break
        yp, Rp, qa = picks[i]
        yt, Rt, qb = places[j]
        if i not in downs:                             # down to the piece, fingers open
            pl.hold(None)
            pl.set_pieces(here)
            h = pl.hits(qa, grasp.g_open)
            d, w = (None, "; ".join(h)) if h else pl.line(qa, p_pick, Rp, grasp.g_open)
            if d is None:
                fail(f"over {pid}: {w}")
            downs[i] = d
        if downs[i] is None:
            continue
        held = held_solid(piece, p_pick, Rp)
        if (i, j) not in lands:                        # down to the place, the piece in hand
            pl.set_pieces(others)
            pl.hold(held)
            h = pl.hits(qb, grasp.g_hold)
            d, w = (None, "; ".join(h)) if h else pl.line(qb, p_place, Rt, grasp.g_hold)
            if d is None:
                fail(f"over the place: {w}")
            lands[(i, j)] = d
        if lands[(i, j)] is None:
            continue
        n += 1
        pl.set_pieces(others)
        pl.hold(held)
        lift, w = pl.line(downs[i][-1], p_pick + [0, 0, LIFT], Rp, grasp.g_hold, skip=stand)
        if lift is None:
            fail("lifting: " + w)
            continue
        land = lands[(i, j)]
        carry, w = joined(lambda: _raised_carry(pl, lift[-1], land[0], grasp.g_hold), lambda way: [lift, way, land], grasp.g_hold, stand)
        if carry is None:
            fail("carrying: " + w)
            continue
        pl.hold(None)
        pl.set_pieces(here)
        go, w = joined(lambda: pl.connect(home, qa, grasp.g_open), lambda way: [way, downs[i]], grasp.g_open)
        if go is None:
            fail("going to the piece: " + w)
            continue
        R_end = Rt @ held.R
        put = Solid(piece.shape, piece.size, np.asarray(target, float), R_end)
        pl.set_pieces({pid: put, **others})
        off, w = pl.line(land[-1], p_place + [0, 0, above_place], Rt, grasp.g_open)
        if off is None:
            fail("leaving the place: " + w)
            continue
        ret, w = joined(lambda: pl.connect(off[-1], pl.home, grasp.g_open), lambda way: [off, way], grasp.g_open)
        if ret is None:
            fail("going home: " + w)
            continue
        return Plan(go, carry, ret, grasp, yp, yt), ""
    return None, first or "no way found"


def plan_for(pl: Planner, t, pid, dst, piece: Solid, others: dict, **kw) -> tuple:
    """``plan`` with what this scene's piece and place ask, by the first of the planner's leans that goes: (Plan or None, why, the
    grasp)."""
    first = ""
    for pl.lean in pl.leans:
        grasp, goal, yaws, over = spec(t, pid, dst, piece, pl.lean)
        mv, why = plan(pl, pid, piece, others, grasp, goal, yaws, over, **kw)
        if mv is not None:
            return mv, "", grasp
        first = first or why
    return None, first, grasp


# ====================================================================== what a scene's pieces and places ask
def solid_of(p) -> Solid:
    """A scene piece as the planner sees it, where it is now."""
    pos, q = p.pose()
    if p.kind == "disc":
        return Solid("cylinder", (p.size[0], p.size[1]), pos, G.quat_to_mat(q))
    return Solid("box", tuple(p.size), pos, G.quat_to_mat(q))


def resting(t, place) -> Solid:
    """A piece of the scene's kind as it would stand on ``place``."""
    p, pl = next(q for q in t.pieces.values() if q.movable), t.places[place]
    if p.kind == "disc":
        ax = np.array([1.0, 0.0, 0.0]) if pl.extra.get("axis_x") else np.array([0.0, 1.0, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        return Solid("cylinder", p.size[:2], np.r_[pl.xy, p.size[0] / 2], np.column_stack([up, np.cross(ax, up), ax]))
    return Solid("box", tuple(p.size), np.r_[pl.xy, pl.z + p.size[2] / 2])


def paper(t, arm_id, src, dst, planner=None, crowded=False):
    """A move from ``src`` to ``dst`` planned, nothing moved: (seconds or None, why). ``crowded``: a piece on every
    other place; else on none."""
    pid = next(k for k, p in t.pieces.items() if p.movable)
    piece, others = resting(t, src), {}
    if crowded:
        others = {f"the piece on {k}": resting(t, k) for k, p in t.places.items()
                  if k not in (src, dst) and p.kind != "column"}
    planner = planner or t.arms[arm_id].planner
    mv, why, _ = plan_for(planner, t, pid, dst, piece, others, stand=stand_of(t, src))
    return (mv.seconds, "") if mv else (None, why)


def reachable(t, arm_id, place):
    """(ok, why), on paper: a piece of the scene brought to ``place`` from one of the arm's own slots (an own slot, or
    another arm's: taken from there to the board), every other place taken. ``arm_id``: a player, where players share an arm."""
    pl = t.places[place]
    own = [k for k, p in t.places.items() if p.kind == "slot" and p.owner == arm_id and k != place]
    arm_id = t.arm_of(arm_id)
    board = [k for k, p in t.places.items() if p.kind in ("spot", "cell", "column") and not p.blocked]
    ends = board if pl.kind == "slot" else own
    base = t.arms[arm_id].pan_axis()
    if float(np.linalg.norm(pl.xy - base)) > 0.56:
        return False, f"too far ({np.linalg.norm(pl.xy - base) * 100:.0f} cm from the arm's base)"
    ends = sorted(ends, key=lambda k: (round(float(np.linalg.norm(t.places[k].xy - pl.xy)), 4), k))[:3]
    why = ""
    for e in ends:
        s, w = paper(t, arm_id, *((place, e) if pl.kind == "slot" else (e, place)), crowded=True)
        if s is not None:
            return True, ""
        why = why or w
    return False, why


def go_above(t, arm_id, pid):
    """The hand over a piece, for a picture. (ok, why)."""
    arm, p = t.arms[arm_id], t.pieces[pid]
    piece = solid_of(p)
    src = t.piece_place(pid)
    pl = arm.planner
    grasp, *_ = spec(t, pid, src, piece, pl.lean)
    pl.hold(None)
    pl.set_pieces({pid: piece, **around(t, pid)})
    for y in pl.yaws(grasp.yaws):
        R = pl.hand(y)
        for q in pl.solutions(np.asarray(piece.pos) - R[:, 2] * grasp.up + [0, 0, LIFT], R):
            way, _ = pl.connect(arm.target, q, grasp.g_open)
            tr = pl.timed([way], grasp.g_open)[0] if way is not None else None
            if tr is not None:
                arm.grip(grasp.g_open, 0.3)
                return arm.run(tr)
    return False, "no way there"


def around(t, pid) -> dict:
    return {k: solid_of(p) for k, p in t.pieces.items() if k != pid}


def stand_of(t, place) -> tuple:
    """The fixed parts a piece on ``place`` leans on."""
    return tuple(k for k in t.solids if k.startswith(f"a chock of {place} "))


def spec(t, pid, target, piece: Solid, lean: float = 0.0):
    """(grasp, the piece's middle at its place, hand yaws there, how far above it arrives) for a cube or a disc. ``lean``: the hand's."""
    p, pl = t.pieces[pid], t.places[target]
    if p.kind == "cube":
        yaw = math.atan2(piece.R[1, 0], piece.R[0, 0])
        g = cube_grasp(p.size[0], yaw, p.size[2], lean, **(t.L.gaps() if lean else {}))
        return g, np.r_[pl.xy, pl.z + p.size[2] / 2 + DROP], [k * math.pi / 2 for k in range(-1, 3)], LIFT
    ax = piece.R[:, 2]
    g = disc_grasp(p.size[0], p.size[1], math.atan2(ax[1], ax[0]))
    if pl.kind == "column":
        from edwin_sim.scenes import c4_frame

        _, n = c4_frame(t)
        a = math.atan2(n[1], n[0])
        z = t.config["c4"]["height"] + OVER_RACK - HANG       # the disc's middle with the fingertips over the rack
        over = p.size[0] / 2 + 0.006
    else:
        a = 0.0 if pl.extra.get("axis_x") else math.pi / 2
        z, over = p.size[0] / 2 + DROP, LIFT
    return g, np.r_[pl.xy, z], [G.wrap(a + math.pi / 2), G.wrap(a - math.pi / 2)], over


def run_move(t, arm_id, pid, target, who=None):
    """``arm_id``: the arm that moves; ``who``: how a refusal names who asked ("player 4"), the arm if not said."""
    arm = t.arms[arm_id]
    p = t.pieces[pid]
    if p.kind == "block":
        from edwin_sim.scenes import move_block

        return move_block(t, arm_id, pid, target)
    piece = solid_of(p)
    mv, why, grasp = plan_for(arm.planner, t, pid, target, piece, around(t, pid), q_start=arm.target,
                              stand=stand_of(t, t.piece_place(pid)))
    if mv is None:
        return {"ok": False, "reason": f"{who or f'arm {arm_id}'}: {pid} to {target}: {why}; refused before moving",
                "moved": False}
    before = {a: x.q() for a, x in t.arms.items()}
    others0 = t.others_snapshot(pid)

    def close():                        # the other arms' planners take an arm at home with its fingers closed
        arm.grip(G.GRIP_CLOSED, 0.3, settle=0.05)

    def stop(why):
        arm.let_go(grasp.g_open)
        arm.go_home()
        close()
        probs = _after(t, arm, before, others0)
        return {"ok": False, "reason": "; ".join([why] + probs), "moved": True}

    arm.grip(grasp.g_open, 0.2, wait=False)
    ok, why = arm.run(mv.to_piece)
    if not ok:
        return stop("going to the piece: " + why)
    arm.grip(G.GRIP_CLOSED, 0.5)
    ok, why = arm.holds(p)
    if not ok:
        return stop(f"grasp of {pid} missed: {why}")
    arm.weld(p)
    hand_p, hand_R = arm.hand_pose()
    off0 = hand_R.T @ (p.pose()[0] - hand_p)
    want = np.array([0.0, 0.0, grasp.up])
    if grasp.ahead:                                   # a leaning hand takes it a little farther out (``plan``)
        out = arm.planner.out
        want = want - grasp.ahead * hand_R.T @ np.array([math.cos(out), math.sin(out), 0.0])
    ok, why = arm.run(mv.carry)
    if not ok:
        return stop("carrying: " + why)
    hand_p, hand_R = arm.hand_pose()
    slip = float(np.linalg.norm(hand_R.T @ (p.pose()[0] - hand_p) - off0))
    if slip > 0.01:
        return stop(f"{pid} slipped {slip * 1000:.0f} mm in the fingers")
    arm.let_go(grasp.g_open)
    if t.places[target].kind == "column":
        t.world.step(40)
    ok, why = arm.run(mv.back)
    if not ok:
        return stop("going home: " + why)
    close()
    probs = _after(t, arm, before, others0)
    err, reasons = _landed(t, p, target)
    reasons += probs
    return {"ok": not reasons, "reason": "; ".join(reasons) if reasons else "done", "moved": True,
            "error_m": round(err, 4), "yaw_pick": round(mv.yaw_pick, 3), "yaw_place": round(mv.yaw_place, 3),
            "off_in_hand_mm": np.round(1000 * (off0 - want), 2).tolist()}


def _after(t, arm, before, others0):
    t.world.step(20)
    out = []
    kn = t.knocked(others0)
    if kn:
        out.append("knocked " + ", ".join(f"{k} ({d * 1000:.0f} mm)" for k, d in kn))
    hit = t.arms_still(arm.id, before)
    if hit:
        out.append("bumped arm " + ", ".join(hit))
    return out


def _landed(t, p, target):
    """(how far off its place, what's wrong with how it ended)."""
    from edwin_sim import scenes

    pl = t.places[target]
    pos, q = p.pose()
    R = G.quat_to_mat(q)
    if pl.kind == "column":
        g = t.config["c4"]
        a, _ = scenes._rack_coords(t, pos)
        err = abs(a - g["offs"][pl.extra["index"]])
        want = g["base_h"] + (scenes.column_count(t, target) - 0.5) * g["disc_d"]
        if not scenes.disc_in_rack(t, p.id) or err > g["pitch"] / 2:
            return err, [f"{p.id} did not go down {target} (z {pos[2] * 1000:.0f} mm)"]
        if abs(pos[2] - want) > 0.006:
            return err, [f"{p.id} stuck in {target} at z {pos[2] * 1000:.0f} mm (lowest free slot {want * 1000:.0f})"]
        return err, []
    err = float(np.linalg.norm(pos[:2] - pl.xy))
    out = []
    if err > PLACE_TOL:
        out.append(f"{p.id} ended {err * 1000:.1f} mm off {target}")
    if p.kind == "disc":
        if abs(pos[2] - p.size[0] / 2) > 0.006:
            out.append(f"{p.id} fell over (z {pos[2] * 1000:.0f} mm)")
        return err, out
    tilt = math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1))))
    if tilt > 10:
        out.append(f"{p.id} tipped ({tilt:.0f} deg)")
    if abs(pos[2] - (pl.z + p.size[2] / 2)) > 0.006:
        out.append(f"{p.id} not resting on {target} (z {pos[2] * 1000:.0f} mm)")
    return err, out
