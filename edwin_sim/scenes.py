"""The game scenes on the shared table, and the scripted moves for their pieces.

Scenes (one config each, same table and arms):
- ``shape``: a 5 x 5 grid of spots, cubes in each arm's supply slots, a target shape, blocked spots.
- ``tictactoe`` / ``tictactoe4``: a 3 x 3 (or 4 x 4) board, two teams of two arms, team-coloured cubes.
- ``connect4``: a vertical rack, 7 columns x 6 rows; a disc dropped in a column falls to its lowest free slot.
- ``jenga`` / ``jenga_leaning``: a tower of blocks, 3 per layer crossed; take a block out, put it on top.

No game rules here (whose turn, who wins): only the physical checks of a move.
"""

from __future__ import annotations

import math

import numpy as np

from edwin_sim import layout as L
from edwin_sim import so101

BUILDERS = {
    "shape": "shape", "tictactoe": "tictactoe", "tictactoe4": "tictactoe",
    "connect4": "connect4", "jenga": "jenga", "jenga_leaning": "jenga",
}

# Example target shapes on the 5 x 5 grid: two mirror images (the same pentomino, flipped left-right).
SHAPES = {
    "L": ["B2", "C2", "D2", "D3", "D4"],
    "L_mirror": ["B4", "C4", "D4", "D3", "D2"],
}

ARM_PIECE = {1: "red", 2: "blue", 3: "green", 4: "yellow"}


# ====================================================================== builders
def _supply(t, gs, sc, n_per_arm, colour_of, prefix_of, team_of=None):
    L, m = t.L, t.L.SIZES["slot_mark"]
    slots = L.corner_slots()
    for a, sl in slots.items():
        for k, xy in enumerate(sl):
            sid = f"s{a}_{k + 1}"
            t.places[sid] = so101_place(sid, "slot", xy, owner=a)
            tint = tuple(0.6 * np.array(L.COLORS[colour_of(a)]) + 0.35) if _plays(t, a) else None
            t.add_marker(gs, sc, xy, (m, m), color=L.LOOK["slot"] or tint)
        for k in range(min(n_per_arm, len(sl)) if _plays(t, a) else 0):
            xy = sl[k]
            pid = f"{prefix_of(a)}{_count(t, prefix_of(a)) + 1}"
            t.add_piece(gs, sc, pid, "cube", colour_of(a), (L.CUBE, L.CUBE, L.CUBE), (xy[0], xy[1], L.CUBE / 2 + 2e-4),
                        owner=a, team=team_of(a) if team_of else None)


def _plays(t, seat):
    """On a three-arm table a player that no team has gets no pieces: the shape game is players 1 and 3 alone."""
    return not t.three or t.config.get("teams") is None or any(seat in v for v in t.teams.values())


def _count(t, prefix):
    return sum(1 for pid in t.pieces if pid.startswith(prefix) and pid[len(prefix):].isdigit())


def so101_place(pid, kind, xy, z=0.0, owner=None, blocked=False, extra=None):
    from edwin_sim.scene import Place

    return Place(pid, kind, xy, z=z, owner=owner, blocked=blocked, extra=extra)


def _block_spot(t, gs, sc, sid):
    pl = t.places[sid]
    pl.blocked = True
    tile = t.L.SIZES["tile"]
    t.add_piece(gs, sc, f"tile_{sid}", "tile", "black", tile, (pl.xy[0], pl.xy[1], tile[2] / 2),
                movable=False)


def build_shape(t, gs, sc, n=5, colors="per_arm", target="L", blocked=(), cubes_per_arm=6, **_):
    L, m = t.L, t.L.SIZES["spot_mark"]
    spots = L.grid(n)
    tgt = set(SHAPES.get(target, target) if isinstance(target, str) else (target or []))
    for sid, xy in spots.items():
        t.places[sid] = so101_place(sid, "spot", xy)
        t.add_marker(gs, sc, xy, (m, m), color=L.LOOK["target"] if sid in tgt else L.LOOK["spot"])
    t.config["target_shape"] = sorted(tgt)
    for sid in blocked:
        _block_spot(t, gs, sc, sid)
    if colors == "per_team":
        team = {a: k for k, v in t.teams.items() for a in v}
        _supply(t, gs, sc, cubes_per_arm, lambda a: L.TEAM_COLORS[team[a]], lambda a: "X" if team[a] == "A" else "O",
                lambda a: team[a])
    else:
        _supply(t, gs, sc, cubes_per_arm, lambda a: ARM_PIECE[a], lambda a: ARM_PIECE[a], None)


def build_tictactoe(t, gs, sc, n=None, blocked=(), pieces_per_arm=None, **_):
    if n is None:
        n = 4 if t.name == "tictactoe4" else 3
    L, S = t.L, t.L.SIZES
    pitch, m = S["ttt_pitch"][n], S["cell_mark"][n]
    cells = L.grid(n, pitch=pitch)
    # board: a light square with darker cells
    span = n * pitch + S["board_rim"]
    t.add_marker(gs, sc, (0, 0), (span, span), color=(0.25, 0.25, 0.27), z=0.0004, h=0.0008)
    for cid, xy in cells.items():
        t.places[cid] = so101_place(cid, "cell", xy)
        t.add_marker(gs, sc, xy, (m, m), color=(0.93, 0.93, 0.90), z=0.0009, h=0.0008)
    for cid in blocked:
        _block_spot(t, gs, sc, cid)
    team = {a: k for k, v in t.teams.items() for a in v}
    if pieces_per_arm is None:
        pieces_per_arm = 3 if n == 3 else 4   # a team needs 5 (3x3) or 8 (4x4) pieces at most
    _supply(t, gs, sc, pieces_per_arm, lambda a: L.TEAM_COLORS[team[a]], lambda a: "X" if team[a] == "A" else "O",
            lambda a: team[a])


# ---------------------------------------------------------------------- Connect Four
# A vertical rack, 7 columns x 6 rows, standing on the table's diagonal so all four arms see it alike.
# Discs are 'pucks' (22 mm across, 20 mm thick): the SO-101 holds pieces 20-35 mm wide (model_check), so a disc
# is gripped across its thickness, its lower half below the fingertips, and let go over a column's top.
C4 = {
    "cols": 7, "rows": 6,
    "disc_d": 0.022, "disc_t": 0.020,      # m
    "cell_w": 0.027,                       # column width inside (disc + 5 mm)
    "sep": 0.004,                          # separator thickness
    "gap": 0.024,                          # wall-to-wall (disc thickness + 4 mm)
    "wall_t": 0.004,
    "base_h": 0.008,
    "top_margin": 0.004,
    "angle_deg": 45.0,                     # the rack's long axis, from world +x
}


def c4_sizes(t=None) -> dict:
    """The rack's and the discs' sizes: the layout's own, or C4 above (the SO-101's)."""
    return getattr(t.L, "C4", C4) if t is not None else C4


def c4_frame(t=None):
    c = (t.config.get("c4") or c4_sizes(t)) if t is not None else C4
    a = math.radians(c["angle_deg"])
    u = np.array([math.cos(a), math.sin(a)])       # along the rack
    n = np.array([-math.sin(a), math.cos(a)])      # the rack's normal (a disc's axis when it drops)
    return u, n


def c4_geometry(c=None):
    c = c or C4
    pitch = c["cell_w"] + c["sep"]
    height = c["base_h"] + c["rows"] * c["disc_d"] + c["top_margin"]
    offs = [(i - (c["cols"] - 1) / 2.0) * pitch for i in range(c["cols"])]
    return pitch, height, offs


def build_connect4(t, gs, sc, discs_per_arm=6, **_):
    L, c = t.L, c4_sizes(t)
    pitch, height, offs = c4_geometry(c)
    u, n = c4_frame(t)
    width = c["cols"] * pitch + c["sep"]
    foot = c.get("foot", (0.024, 0.09, 0.006))
    ang = c["angle_deg"]
    col, wall = L.LOOK["rack"], L.LOOK["rack_wall"]
    for s in (-1, 1):   # the two walls, see-through
        p = n * s * (c["gap"] / 2 + c["wall_t"] / 2)
        t.solid(f"the rack's wall {s}", (width, c["wall_t"], height), (p[0], p[1], height / 2), ang)
        # alpha 0: not drawn. A see-through wall hides the see-through dividers behind it, not the same ones from each seat
        sc.add_entity(gs.morphs.Box(size=(width, c["wall_t"], height), pos=(p[0], p[1], height / 2), euler=(0, 0, ang),
                                    fixed=True, visualization=wall[3] > 0), surface=gs.surfaces.Default(color=wall))
    for i in range(c["cols"] + 1):
        p = u * ((i - c["cols"] / 2.0) * pitch)
        t.solid(f"the rack's divider {i}", (c["sep"], c["gap"], height), (p[0], p[1], height / 2), ang)
        sc.add_entity(gs.morphs.Box(size=(c["sep"], c["gap"], height), pos=(p[0], p[1], height / 2), euler=(0, 0, ang),
                                    fixed=True), surface=gs.surfaces.Default(color=col))
    sc.add_entity(gs.morphs.Box(size=(width, c["gap"] + 2 * c["wall_t"], c["base_h"]), pos=(0, 0, c["base_h"] / 2),
                                euler=(0, 0, ang), fixed=True), surface=gs.surfaces.Default(color=col))
    for s in (-1, 1):   # feet
        p = u * s * (width / 2 - foot[0] / 2)
        t.solid(f"the rack's foot {s}", foot, (p[0], p[1], foot[2] / 2), ang)
        sc.add_entity(gs.morphs.Box(size=foot, pos=(p[0], p[1], foot[2] / 2), euler=(0, 0, ang), fixed=True),
                      surface=gs.surfaces.Default(color=col))
    for i, o in enumerate(offs):
        cid = f"c{i + 1}"
        t.places[cid] = so101_place(cid, "column", u * o, z=height, extra={"rows": c["rows"], "index": i})
    t.config["c4"] = dict(c, pitch=pitch, height=height, offs=offs, width=width)
    # supply: discs standing on edge in chocked slots, axis across each arm's reach direction
    team = {a: k for k, v in t.teams.items() for a in v}
    slots = L.corner_slots()
    r = c["disc_d"] / 2
    # chocks: along the disc's axis, thick, high, their middle's distance from the disc's
    ch = c.get("chock", (0.016, 0.004, 0.006, r + 0.004))
    for a, sl in slots.items():
        axis_x = abs(L.ARM_DIRS[t.arm_of(a)][1]) > 0.5          # arms 1 and 3 reach along y: disc axis along x
        if getattr(L, "DISCS_FACE_ARM", False):       # a quarter turn: the disc's flat side to its arm
            axis_x = not axis_x
        for k, xy in enumerate(sl):
            sid = f"s{a}_{k + 1}"
            t.places[sid] = so101_place(sid, "slot", xy, owner=a, extra={"disc": True, "axis_x": axis_x})
            for s in (-1, 1):   # chocks in the disc's plane, 2 mm off its rim, shorter than the disc is thick
                d = np.array([0.0, 1.0]) if axis_x else np.array([1.0, 0.0])
                p = np.asarray(xy) + d * s * ch[3]
                size = ch[:3] if axis_x else (ch[1], ch[0], ch[2])
                t.solid(f"a chock of {sid} {s}", size, (p[0], p[1], ch[2] / 2))
                sc.add_entity(gs.morphs.Box(size=size, pos=(p[0], p[1], ch[2] / 2), fixed=True),
                              surface=gs.surfaces.Default(color=(0.4, 0.4, 0.4)))
        fill = (c.get("supply_slots") or {}).get(str(a), range(len(sl)))
        if t.three and a != t.arm_of(a) or len(sl) < len(fill):       # the shared arm's places are listed in their order
            fill = range(len(sl))
        for k in list(fill)[:min(discs_per_arm, len(sl)) if _plays(t, a) else 0]:
            xy = sl[k]
            pref = "X" if team[a] == "A" else "O"
            pid = f"{pref}{_count(t, pref) + 1}"
            euler = (0.0, 90.0, 0.0) if axis_x else (90.0, 0.0, 0.0)
            t.add_piece(gs, sc, pid, "disc", L.TEAM_COLORS[team[a]], (c["disc_d"], c["disc_t"]),
                        (xy[0], xy[1], r + 3e-4), euler=euler, owner=a, team=team[a], rho=700.0, friction=0.6)


def _rack_coords(t, pos):
    u, n = c4_frame(t)
    return float(np.dot(pos[:2], u)), float(np.dot(pos[:2], n))


def column_count(t, cid):
    g = t.config["c4"]
    o = g["offs"][t.places[cid].extra["index"]]
    k = 0
    for p in t.pieces.values():
        if p.kind != "disc":
            continue
        pos, _ = p.pose()
        a, b = _rack_coords(t, pos)
        if abs(a - o) < g["pitch"] / 2 and abs(b) < g["gap"] and pos[2] < g["height"] + 0.005:
            k += 1
    return k


def disc_in_rack(t, pid):
    g = t.config["c4"]
    pos, _ = t.pieces[pid].pose()
    a, b = _rack_coords(t, pos)
    return abs(b) < g["gap"] and abs(a) < g["width"] / 2 and pos[2] < g["height"] + 0.005


# ---------------------------------------------------------------------- Jenga
# The SO-101 takes a block with its moving jaw opened flat (a 13-17 mm thick 'hook' that slides into a 20 mm slot,
# edwin_sim/jenga.py): blocks 76 x 25 x 20 mm, 6 layers on a 65 mm stand (the hooked gripper's fixed jaw hangs about
# 70 mm below the slot), the tower turned 45 deg so the blocks point at the table's corners (the hooked gripper's body
# sits 0.10-0.17 m behind the block's end, where no riser is). Top layer at 0.19 m: still in top-down reach.
# The middle block of each layer is 0.4 mm thinner than its neighbours (real Jenga blocks differ by about that): it
# carries none of the layer above, so it slides out; the side blocks carry it and are tight (pushing one drags the
# tower: the push feels that and stops). With every block the same height, the sim's pull dragged the layer above
# 13-73 mm (measured, S1b).
JENGA = {"l": 0.076, "w": 0.025, "h": 0.020, "layers": 6, "gap": 0.0005, "yaw_deg": 45.0, "stand": 0.065,
         "lean": 0.004, "lean_dir_deg": 0.0, "loose": 0.0004}


# The Gen3 lite's tower: the game's real blocks, straight on the table (edwin_sim/jenga_gen3.py). ``loose``: the
# share of the layers with one block a little shorter than its two neighbours, ``short`` m less high: the weight above
# doesn't rest on it. Which layers, which of the three blocks and how much shorter come from the seed. The two others keep
# the full height, so that every layer is level: with heights that all differ, each layer tilts a little and the sim's
# soft friction lets the weight creep down the tilts (a leaning tower slid 1 to 13 mm in 30 s by itself).
# ``friction``: wood on wood; ``settle``: s, the blocks find their seats before anything is played.
JENGA_GEN3 = {"l": 0.075, "w": 0.025, "h": 0.015, "layers": 18, "gap": 0.0004, "yaw_deg": 45.0, "stand": 0.0,
              "lean": 0.003, "lean_dir_deg": 0.0, "loose": 0.75, "short": (0.00005, 0.0002),
              "friction": 0.35, "settle": 2.0}
# A tall tower of loose blocks needs finer contacts than the other scenes, or it creeps and falls by itself.
JENGA_GEN3_WORLD = {"precision": "64", "box_box_detection": True, "iterations": 50}
JENGA_GEN3_IMPEDANCE = 0.999


def jenga_gen3_config(config, leaning=False):
    j = dict(JENGA_GEN3, **{k: v for k, v in config.items() if k in JENGA_GEN3 and v is not None})
    leaning = config.get("leaning", leaning)
    ld = math.radians(j["lean_dir_deg"])
    j.update(leaning=leaning, yaw=math.radians(j["yaw_deg"]), center=tuple(config.get("center", (0.0, 0.0))),
             lean_xy=(j["lean"] * math.cos(ld), j["lean"] * math.sin(ld)) if leaning else (0.0, 0.0),
             who=config.get("who", "alone"), block_seed=config.get("block_seed"))
    return j


def world_options(name, config):
    """What the scene asks of the simulation, beyond the usual settings."""
    if BUILDERS[name] != "jenga" or config.get("robot") != "gen3_lite":
        return {}
    return {**JENGA_GEN3_WORLD, **config.get("world", {})}


def _build_jenga_gen3(t, gs, sc, config):
    from edwin_sim.jenga_gen3 import layout_blocks

    j = t.config["jenga"] = jenga_gen3_config(config, t.name == "jenga_leaning")
    if j["block_seed"] is None:
        j["block_seed"] = t.seed
    c = j["center"]
    if j["stand"] > 0:
        s = j["l"] + 0.004
        sc.add_entity(gs.morphs.Box(size=(s, s, j["stand"]), pos=(c[0], c[1], j["stand"] / 2),
                                    euler=(0.0, 0.0, j["yaw_deg"]), fixed=True),
                      surface=gs.surfaces.Default(color=(0.45, 0.33, 0.22)))
        t.solid("the stand", (s, s, j["stand"]), (c[0], c[1], j["stand"] / 2), j["yaw_deg"])
    for pid, b in layout_blocks(j, j["block_seed"]).items():
        p = t.add_piece(gs, sc, pid, "block", "wood", b["size"], b["pos"], euler=(0.0, 0.0, math.degrees(b["yaw"])),
                        rho=600.0, friction=j["friction"])
        p.layer, p.slot = b["layer"], b["slot"]
    for s in range(3):
        t.places[f"top:{s}"] = so101_place(f"top:{s}", "top", c, extra={"slot": s})
    t.places["out"] = so101_place("out", "out", c)


def build_jenga(t, gs, sc, layers=None, leaning=None, center=(0.0, 0.0), lean=None, lean_dir_deg=None,
                loose_slots=None, gap=None, **rest):
    if t.robot == "gen3_lite":
        return _build_jenga_gen3(t, gs, sc, dict(t.config))
    j = JENGA if gap is None else dict(JENGA, gap=gap)
    n = layers or j["layers"]
    leaning = (t.name == "jenga_leaning") if leaning is None else leaning
    yaw0 = math.radians(j["yaw_deg"])
    # the leaning variant: each layer shifted 4 mm toward +x (the right of the scene camera): the top layer stands
    # 20 mm off the bottom one, a 9 deg lean that reads in a picture; it stands on its own (measured in sim)
    lean = j["lean"] if lean is None else lean
    ld = math.radians(j["lean_dir_deg"] if lean_dir_deg is None else lean_dir_deg)
    lean_xy = (lean * math.cos(ld), lean * math.sin(ld)) if leaning else (0.0, 0.0)
    stand_size = j["l"] + 0.004
    t.config["jenga"] = dict(j, layers=n, center=tuple(center), leaning=leaning, yaw=yaw0, lean_xy=lean_xy,
                             stand_size=stand_size, loose_slots=loose_slots or "b" * n)
    w, h, l = j["w"], j["h"], j["l"]
    base_z = j["stand"]
    if base_z > 0:
        sc.add_entity(gs.morphs.Box(size=(stand_size, stand_size, base_z), pos=(center[0], center[1], base_z / 2),
                                    euler=(0.0, 0.0, j["yaw_deg"]), fixed=True),
                      surface=gs.surfaces.Default(color=(0.45, 0.33, 0.22)))
    for k in range(n):
        psi = yaw0 + (k % 2) * math.pi / 2
        ax = np.array([math.cos(psi), math.sin(psi)])
        perp = np.array([-ax[1], ax[0]])
        for s in range(3):
            off = (s - 1) * (w + j["gap"])
            xy = np.asarray(center) + perp * off + np.asarray(lean_xy) * k
            z = base_z + h / 2 + k * (h + 2e-4)
            pid = f"L{k + 1}{'abc'[s]}"
            ls = (loose_slots or "b" * n)[k % len(loose_slots or "b")]   # the loose block of this layer
            hh = h - (j["loose"] if "abc"[s] == ls else 0.0)
            t.add_piece(gs, sc, pid, "block", "wood", (l, w, hh), (xy[0], xy[1], z - (h - hh) / 2), euler=(0.0, 0.0, math.degrees(psi)),
                        rho=600.0, friction=0.45)
            t.pieces[pid].layer, t.pieces[pid].slot = k, s
    # top slots of the top layer (for "top:<slot>"), and the 'out' place
    for s in range(3):
        t.places[f"top:{s}"] = so101_place(f"top:{s}", "top", center, extra={"slot": s})
    t.places["out"] = so101_place("out", "out", center)


def after_build(t):
    if t.robot == "gen3_lite" and "jenga" in t.config:
        d = JENGA_GEN3_IMPEDANCE
        t.world.scene.rigid_solver.set_global_sol_params(np.array([t.world.timeconst, 1.0, d, d, 0.001, 0.5, 2.0]))
        t.world.step(int(round(t.config["jenga"]["settle"] / t.world.dt)))


# ====================================================================== the move call's checks
def target_kind(t, pid, target):
    if target in t.places:
        return t.places[target].kind
    return None


def piece_free(t, pid):
    """Why the piece can't be picked, or ''."""
    p = t.pieces[pid]
    pos, _ = p.pose()
    if p.kind == "disc" and disc_in_rack(t, pid):
        return f"{pid} is in the rack: discs in the rack stay"
    if p.kind == "block":
        return ""   # Jenga's own checks
    for q in t.pieces.values():
        if q.id == pid or not q.movable:
            continue
        qp, _ = q.pose()
        if np.linalg.norm(qp[:2] - pos[:2]) < 0.02 and qp[2] > pos[2] + 0.01:
            return f"{pid} has {q.id} on top of it"
    if pos[2] > 0.10:
        return f"{pid} is not resting on the table"
    return ""


def refuse(t, arm, pid, target):
    p = t.pieces[pid]
    pl = t.places[target]
    why = not_yours(t, arm, pid)
    if why:
        return why
    if p.kind == "block":
        return jenga_refuse(t, arm, pid, target)
    if pl.kind == "column" and p.kind != "disc":
        return f"only discs go in a column; {pid} is a {p.kind}"
    if p.kind == "disc" and pl.kind not in ("column", "slot"):
        return f"a disc goes in a column or a slot, not {target}"
    if pl.kind in ("top", "out"):
        return f"{target} is a Jenga place"
    if pl.blocked:
        return f"{target} is blocked"
    why = piece_free(t, pid)
    if why:
        return why
    if pl.kind == "column":
        n = column_count(t, target)
        if n >= pl.extra.get("rows", 6):
            return f"column {target} is full"
    else:
        occ = t.occupant(target)
        if occ is not None:
            return f"{target} is occupied by {occ}"
    src = t.piece_place(pid)
    if src is None:
        return f"{pid} is not on a known place"
    if not t.can_take(arm, src):
        return f"{t.who(arm)} can't reach {pid} at {src}"
    if not t.can_reach(arm, target):
        return f"{t.who(arm)} can't reach {target}"
    return ""


def not_yours(t, player, pid):
    """On a three-arm table, why this player may not move that piece, or ''. Two players share an arm there, so what the
    arm reaches doesn't say whose piece it is. ``pieces: team`` in the scene's config: a teammate's piece may be moved too."""
    owner = t.pieces[pid].owner
    if not t.three or owner is None or owner == player:
        return ""
    if t.config.get("pieces") == "team" and any(player in v and owner in v for v in t.teams.values()):
        return ""
    return f"{pid} is not {t.who(player)}'s piece"


# ====================================================================== scripted motions
def _yaw_options(base, step=math.pi / 2):
    return [so101.wrap(base + k * step) for k in range(int(round(2 * math.pi / step)))]


def plan_grasp(arm, center, yaws, lp, approach=None, extra_up=0.0, all_=False):
    """First yaw (in order) whose safe-height and grasp poses both solve, the line between them clear of the fixed
    scene.

    Returns (yaw, q_above, q_grasp, z_above) or None; with ``all_``, the list of every such candidate in order.
    ``approach``: height above ``center`` (default: up to SAFE_Z).
    """
    heights = [approach] if approach is not None else [SAFE_Z - center[2], SAFE_Z_LOW - center[2]]
    out = []
    for dz in heights:
        for yaw in yaws:
            above = center + np.array([0, 0, dz + extra_up])
            qa, oka, _, _ = arm.ik(above, yaw, lp, init_q=arm.ready_q(0.0))
            if not oka or arm.hits(qa):
                continue
            qs, why = arm.plan_line(above, center, yaw, lp, step=0.02, q_start=qa)
            if qs is not None:
                if not all_:
                    return yaw, qa, qs[-1], float(above[2])
                out.append((yaw, qa, qs[-1], float(above[2])))
    return out if all_ else None


def go_to_first(arm, picks, xy, lp):
    """go_to the approach point of the first pick candidate whose way there plans; (candidate or None, why).

    First the straight line from the ready pose (``Arm.go_to``) for every candidate; if none plans, the arm goes to
    ready and the carry planner (other paths, other turns of the gripper, all checked against the scene) takes the
    empty gripper from there to the approach point."""
    why = "no candidate"
    for c in picks:
        ok, why = arm.go_to(np.r_[xy[:2], c[3]], c[0], lp)
        if ok:
            return c, ""
    for c in picks:
        point = np.r_[xy[:2], c[3]]
        q_t, ok, _, _ = arm.ik(point, c[0], lp, init_q=arm.ready_q(0.0))
        if not ok:
            continue
        arm.to_ready(q_t[0])
        p0, R0 = arm.fk_world(arm.target, lp)
        y0 = math.atan2(R0[1, 0], R0[0, 0])
        ok, w = carry(arm, p0, point, y0, c[0], lp, speed=0.15, arcs=True)
        if ok:
            return c, ""
        why = why + "; through the carry planner: " + w
        if w.startswith("blocked"):
            break
    return None, why


# The gripper seen from above, in its own frame (x: closing axis, moving jaw at +x; y across): the two finger tips.
# Used to keep it clear of the other arms when choosing a yaw.
FOOTPRINT = np.array([[-0.0195, -0.009], [-0.0195, 0.009], [0.030, -0.009], [0.030, 0.009]])


def footprint(arm):
    """What an arm's gripper takes seen from above, its two fingers and its camera; None if it carries no camera."""
    if not arm.camera:
        return None
    from edwin_sim.so101_camera import FOOTPRINT as with_camera

    return with_camera


def clearance(arm_id, center, yaw, high=False, foot=None):
    """Smallest distance from the gripper's footprint (at ``center``, closing axis at ``yaw``) to the other arms:
    their risers (always) and, when ``high`` (the gripper body up among their shoulders), their shoulders."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    pts = np.asarray(center)[:2] + (FOOTPRINT if foot is None else foot) @ R.T
    best = 1e9
    for rc, rh in L.riser_rects():          # the arm's own riser too: a near place can put a finger at it
        if foot is None:
            best = min(best, min(L.rect_dist(p, rc, rh) for p in pts))
        else:                               # the same distances, all the points at once
            d = np.abs(pts - rc) - rh
            best = min(best, float((np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(d.max(axis=1), 0.0)).min()))
    if high:
        for ax in L.other_axes(arm_id):
            best = min(best, float(np.linalg.norm(pts - ax, axis=1).min() - L.KEEP_R))
    return best


def _prefer(arm_obj, yaws, center):
    """Order yaws: most clearance from the other arms first, then the closing axis across the arm's reach
    direction (the natural top-down grasp)."""
    pax = arm_obj.pan_axis()
    rad = math.atan2(center[1] - pax[1], center[0] - pax[0])
    high = float(np.asarray(center)[2]) > 0.06
    cl = {y: clearance(arm_obj.id, center, y, high, footprint(arm_obj)) for y in yaws}
    # a ranking only: the planned lines are checked against the scene in MuJoCo (so101.Arm.hits)
    return sorted(yaws, key=lambda y: (-min(round(cl[y], 3), 0.03), abs(abs(so101.wrap(y - rad)) - math.pi / 2)))


CARRY_CLEAR = 0.105   # m: a carried gripper's centre keeps this far from every other arm's pan axis


def _clear_waypoints(arm_id, a0, a1, keep=CARRY_CLEAR):
    """Waypoints from a0 to a1 at the carrying height that keep ``keep`` from the other arms' pan axes."""
    pts = [np.asarray(a0, float), np.asarray(a1, float)]
    for _ in range(3):
        out = [pts[0]]
        changed = False
        for p, q in zip(pts[:-1], pts[1:]):
            worst = None
            for ax in L.other_axes(arm_id):
                d = q[:2] - p[:2]
                L2 = float(d @ d)
                s = 0.0 if L2 < 1e-12 else float(np.clip((ax - p[:2]) @ d / L2, 0.0, 1.0))
                c = p[:2] + s * d
                dist = float(np.linalg.norm(c - ax))
                if dist < keep - 1e-4 and 0.02 < s < 0.98 and (worst is None or dist < worst[0]):
                    worst = (dist, c, ax, s)
            if worst is not None:
                _, c, ax, s = worst
                v = c - ax
                n = np.linalg.norm(v)
                v = v / n if n > 1e-9 else np.array([1.0, 0.0])
                m = np.r_[ax + v * (keep + 0.01), p[2] + s * (q[2] - p[2])]
                out += [m, q]
                changed = True
            else:
                out.append(q)
        pts = out
        if not changed:
            break
    return pts


def _cum(pts):
    c = [0.0]
    for p, q in zip(pts[:-1], pts[1:]):
        c.append(c[-1] + float(np.linalg.norm(q - p)))
    return np.array(c)


def _point_at(pts, cum, s):
    """Point at fraction ``s`` of the path's length."""
    d = s * cum[-1]
    i = int(np.clip(np.searchsorted(cum, d, side="right") - 1, 0, len(pts) - 2))
    seg = max(cum[i + 1] - cum[i], 1e-12)
    return pts[i] + (pts[i + 1] - pts[i]) * ((d - cum[i]) / seg)


def _yaw_at(prof, s):
    ss = [k[0] for k in prof]
    return float(np.interp(s, ss, [k[1] for k in prof]))


def _profiles(pts, y0, y1, camera=False):
    """Ways to turn the gripper from y0 to y1 along a carry (keyframes (fraction of the path, unwrapped yaw)): the
    short way, the long way, and through the closing axis pointing outward at mid-path (the fixed jaw, the
    gripper's narrower side, then faces the table's centre). With a ``camera``, the camera faces the centre there."""
    d = so101.wrap(y1 - y0)
    out = [[(0.0, y0), (1.0, y0 + d)]]
    if abs(d) > 0.3:
        out.append([(0.0, y0), (1.0, y0 + d - math.copysign(2 * math.pi, d))])
    mid = _point_at(pts, _cum(pts), 0.5)
    yc = math.atan2(mid[1], mid[0])          # closing axis pointing outward
    if camera:
        from edwin_sim.so101_camera import SIDE

        yc += math.pi - SIDE
    yc = y0 + so101.wrap(yc - y0)
    out.append([(0.0, y0), (0.5, yc), (1.0, yc + so101.wrap(y1 - yc))])
    return out


def _path_clearance(arm_id, pts, prof, step=0.01, foot=None):
    """Smallest footprint clearance to the risers (and, high up, the other shoulders) along a carry path, the yaw
    following ``prof``."""
    cum = _cum(pts)
    n = max(2, int(math.ceil(cum[-1] / step)) + 1)
    best = 1e9
    for s in np.linspace(0.0, 1.0, n):
        x = _point_at(pts, cum, s)
        best = min(best, clearance(arm_id, x, _yaw_at(prof, s), high=float(x[2]) > 0.06, foot=foot))
    return best


def _plan_path(arm, pts, prof, off):
    """IK legs along the path (sub-legs of at most 3 cm and 0.4 rad of turn). Returns (legs or None, why)."""
    cum = _cum(pts)
    legs, q_start = [], None
    for i, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
        s0, s1 = cum[i] / cum[-1], cum[i + 1] / cum[-1]
        L_ = cum[i + 1] - cum[i]
        n = max(1, int(math.ceil(max(L_ / 0.03, abs(_yaw_at(prof, s1) - _yaw_at(prof, s0)) / 0.4))))
        for k in range(n):
            fa, fb = k / n, (k + 1) / n
            pa, pb = p + (q - p) * fa, p + (q - p) * fb
            ya, yb = _yaw_at(prof, s0 + (s1 - s0) * fa), _yaw_at(prof, s0 + (s1 - s0) * fb)
            qs, why = arm.plan_line(pa, pb, ya, off, step=0.015, yaw_to=yb, q_start=q_start)
            if qs is None:
                return None, why
            legs.append((qs, L_ / n))
            q_start = qs[-1]
    return legs, ""


def _follow_legs(arm, legs, speed, max_qd=None):
    """Drive the legs [(qs, length)] at ``speed`` m/s along the path; with ``max_qd`` (rad/s), slower if a joint
    would go faster than that at its peak (S1c: a 4 cm carry turning the gripper by pi asked the wrist roll for
    about 6 rad/s; it lagged 0.18 rad behind and the move was called blocked)."""
    total = sum(L_ for _, L_ in legs)
    qs_all = [q for qs, _ in legs for q in qs]
    if max_qd and qs_all:
        path = np.vstack([arm.target] + [np.asarray(q, float) for q in qs_all])[:, :5]
        joint_len = float(np.max(np.sum(np.abs(np.diff(path, axis=0)), axis=0)))
        total = max(total, joint_len / max_qd * speed)
    arm.follow(qs_all, total, speed)
    err = float(np.max(np.abs(arm.q()[:5] - arm.target[:5])))
    if err > 0.08:
        hit = arm.touching()
        return False, (f"blocked on the way ({err:.2f} rad off the commanded joints"
                       + (f"; touching {', '.join(hit)}" if hit else "") + ")")
    return True, ""


def carry(arm, a0, a1, y0, y1, off, speed=0.15, arcs=False):
    """Carry the held piece from a0 to a1 (fingers down, yaw y0 -> y1): plan it (``plan_carry``), then drive it.
    ``arcs``: also try the arcs about the pan axis after the straight paths (off by default: Jenga's carries over
    the tower keep the straight paths only). Returns (ok, why)."""
    legs, why = plan_carry(arm, a0, a1, y0, y1, off, arcs=arcs)
    if legs is None:
        return False, why
    return _follow_legs(arm, legs, speed)


def plan_carry(arm, a0, a1, y0, y1, off, zreq=None, straight=True, arcs=True, accept=None):
    """Plan a carry of the held piece from a0 to a1 (fingers down, yaw y0 -> y1), keeping clear of the other arms
    and the risers, from the arm's current target pose. Candidate paths, in this order:

    - ``straight``: waypoints keeping a distance from the other pan axes, or through a waypoint pushed away from
      the arm's own pan axis, at the given height, then rising to 0.10 or 0.15 m on the way; candidate turns of the
      gripper on the way (``_profiles``); tried in order of the gripper footprint's clearance.
    - ``arcs`` (S1c): around the arm's own pan axis (``_arc_points``): the angle about the axis and the distance
      from it go linearly from one end to the other, so the carry stays in the ring the arm reaches pointing down
      (a straight carry between two places on either side of the arm passes next to its own axis, where a
      pointing-down gripper has no IK, or past a neighbour's riser). The gripper turns with the swing, as the
      joints would (``_arc_profiles``).

    ``zreq``: a function (x, y) -> lowest height for the grasp point there (Connect Four: over the rack); a
    straight candidate that goes lower is skipped, an arc candidate is lifted (ramped 45 deg) to it.
    ``accept``: a function (legs) -> '' if the carry may end there (e.g. the descent from its last pose plans), or
    why not; a candidate it refuses is skipped (the carry's end pose can be another IK branch than the release's).
    The first candidate whose every point solves IK without the arm touching the fixed scene (MuJoCo check,
    ``so101.Arm.hits``) is returned. Returns (legs or None, why); ``why`` gives the most natural path's failure.
    """
    a0, a1 = np.asarray(a0, float), np.asarray(a1, float)
    pax = arm.pan_axis()
    mid = (a0 + a1) / 2
    d = mid[:2] - pax
    r = float(np.linalg.norm(d))
    cands = []
    if straight:
        base = [_clear_waypoints(arm.id, a0, a1, keep) for keep in (CARRY_CLEAR, 0.125, 0.145)]
        base += [[a0, np.r_[pax + d / max(r, 1e-6) * rr, mid[2]], a1] for rr in (0.15, 0.18, 0.12, 0.21)]
        # at the given height first; then rising to 0.10 or 0.15 m on the way (over a riser beside a slot)
        for h, zc in enumerate((None, 0.10, 0.15)):
            for k, pts in enumerate(base):
                if zc is not None:
                    if zc <= max(a0[2], a1[2]) + 0.01:
                        continue
                    pts = [a0] + [np.r_[p[:2], zc] for p in pts] + [a1]
                if zreq is not None and not _above(pts, zreq):
                    continue
                for j, prof in enumerate(_profiles(pts, y0, y1, arm.camera)):
                    cands.append((h, -min(_path_clearance(arm.id, pts, prof, foot=footprint(arm)), 0.02), k, j, pts, prof))
        cands.sort(key=lambda c: c[:4])
    if arcs:
        arc = []
        # at the given height first; then rising to 0.10 or 0.15 m on the way (over the risers' 0.13 m tops: from a
        # corner slot between two risers)
        for h, zc in enumerate((None, 0.10, 0.15)):
            if zc is not None and zc <= max(a0[2], a1[2]) + 0.01:
                continue
            for k, (bump, keep, r_in) in enumerate(ARC_VARIANTS):
                pts = _arc_points(arm, a0, a1, bump, keep, r_in)
                if zc is not None:
                    pts = _lift_to(pts, lambda x, y, zc=zc: zc)
                if zreq is not None:
                    pts = _lift_to(pts, zreq)
                for j, prof in enumerate(_arc_profiles(arm, pts, y0, y1)):
                    arc.append((3 + h, -min(_path_clearance(arm.id, pts, prof, foot=footprint(arm)), 0.02), k, j, pts, prof))
        arc.sort(key=lambda c: c[:4])
        cands += arc
    why = None
    for _, _, _, _, pts, prof in cands:
        legs, w = _plan_path(arm, pts, prof, off)
        if legs is None:
            why = why or w
            continue
        if accept is not None:
            w = accept(legs)
            if w:
                why = why or w
                continue
        return legs, ""
    if why is None:
        return None, "no carry path"
    return None, f"{why} (and {len(cands) - 1} other paths failed)"


# ---------------------------------------------------------------------- carries around the arm's own pan axis
# (bump, keep, r_in) of the arcs tried: the distance from the pan axis bulged out (or in) at mid-carry by ``bump``,
# kept ``keep`` from the other arms' pan axes (None: not kept); ``r_in``: retract to this distance from the axis
# first, swing there, then reach out (None: radius and angle change together)
ARC_VARIANTS = ((0.0, CARRY_CLEAR, None), (0.0, 0.115, None), (0.0, 0.125, None), (-0.03, CARRY_CLEAR, None),
                (0.03, CARRY_CLEAR, None), (0.0, None, None), (0.03, None, None), (-0.03, None, None),
                (0.0, CARRY_CLEAR, 0.15), (0.0, CARRY_CLEAR, 0.12), (0.0, CARRY_CLEAR, 0.18))
ARC_STEP = 0.02                         # m between the arc's waypoints


def _polar(arm, p):
    """(distance from the arm's pan axis, angle from the arm's forward direction) of a point."""
    f = -np.asarray(L.ARM_DIRS[arm.id], float)
    v = np.asarray(p[:2], float) - arm.pan_axis()
    return float(np.linalg.norm(v)), math.atan2(f[0] * v[1] - f[1] * v[0], float(f @ v))


def _arc_points(arm, a0, a1, bump=0.0, keep=None, r_in=None):
    """Waypoints from a0 to a1 swinging about the arm's own pan axis: the angle (measured from the arm's forward
    direction, so the swing never goes behind the arm) and the distance from the axis (plus ``bump`` sin(pi s))
    go linearly, the height too; with ``r_in``, the distance goes to ``r_in`` first (angle held), the swing
    happens there, then it goes to the end's; with ``keep``, pulled in toward the axis where they would come
    nearer than ``keep`` to another arm's pan axis."""
    pax = arm.pan_axis()
    f = -np.asarray(L.ARM_DIRS[arm.id], float)
    fa = math.atan2(f[1], f[0])
    r0, t0 = _polar(arm, a0)
    r1, t1 = _polar(arm, a1)
    if r_in is None:
        length = abs(t1 - t0) * max(r0, r1) + abs(r1 - r0) + abs(a1[2] - a0[2]) + abs(bump)
        e1 = e2 = None
    else:
        l1, l2, l3 = abs(r0 - r_in), abs(t1 - t0) * r_in, abs(r1 - r_in)
        length = l1 + l2 + l3 + abs(a1[2] - a0[2])
        tot = max(l1 + l2 + l3, 1e-9)
        e1, e2 = l1 / tot, (l1 + l2) / tot
    n = max(2, int(math.ceil(length / ARC_STEP)))
    axes = L.other_axes(arm.id)
    pts = []
    for s in np.linspace(0.0, 1.0, n + 1):
        if r_in is None:
            rr = r0 + s * (r1 - r0) + bump * math.sin(math.pi * s)
            th = fa + t0 + s * (t1 - t0)
        elif s <= e1:
            rr, th = r0 + (r_in - r0) * (s / max(e1, 1e-9)), fa + t0
        elif s <= e2:
            rr, th = r_in, fa + t0 + (t1 - t0) * ((s - e1) / max(e2 - e1, 1e-9))
        else:
            rr, th = r_in + (r1 - r_in) * ((s - e2) / max(1.0 - e2, 1e-9)), fa + t1
        u = np.array([math.cos(th), math.sin(th)])
        if keep:
            # inside a neighbour's keep-out circle: come in along the radius to its edge (the neighbours stand
            # 0.233 m from this arm's axis, 45 deg off its forward line: an arc between the corner slots and the
            # board passes between the two axes)
            for ax in axes:
                w = ax - pax
                along = float(u @ w)
                perp2 = float(w @ w) - along * along
                if perp2 < keep * keep and abs(rr - along) < math.sqrt(keep * keep - perp2):
                    rr = min(rr, along - math.sqrt(keep * keep - perp2))
        pts.append(np.r_[pax + rr * u, a0[2] + s * (a1[2] - a0[2])])
    pts[0], pts[-1] = np.asarray(a0, float).copy(), np.asarray(a1, float).copy()
    return pts


def _arc_profiles(arm, pts, y0, y1):
    """Turns of the gripper along an arc: with the swing (the yaw relative to the radial direction going linearly
    from one end to the other, as the wrist roll would; both ways round), then the plain ones (``_profiles``)."""
    pax = arm.pan_axis()
    cum = _cum(pts)
    th = np.unwrap([math.atan2(p[1] - pax[1], p[0] - pax[0]) for p in pts])
    ss = cum / max(cum[-1], 1e-9)
    # a straight rise at the start (or descent at the end) keeps the yaw: the turn happens on the way
    i0, i1 = 0, len(pts) - 1
    while i0 < i1 and np.linalg.norm(pts[i0 + 1][:2] - pts[i0][:2]) < 1e-6:
        i0 += 1
    while i1 > i0 and np.linalg.norm(pts[i1][:2] - pts[i1 - 1][:2]) < 1e-6:
        i1 -= 1
    sa, sb = ss[i0], ss[i1]
    d = so101.wrap((y1 - th[-1]) - (y0 - th[0]))
    out = []
    for dd in ([d, d - math.copysign(2 * math.pi, d)] if abs(d) > 0.3 else [d]):
        prof = []
        for s, t in zip(ss, th):
            f = float(np.clip((s - sa) / max(sb - sa, 1e-9), 0.0, 1.0))
            prof.append((float(s), float(y0 + (t - th[0]) + f * dd)))
        out.append(prof)
    # the whole turn early (in the first 30 % of the way) or late (in the last 30 %), both ways round: the gripper
    # turned away from a riser before going past it
    dw = so101.wrap(y1 - y0)
    for dd in ([dw, dw - math.copysign(2 * math.pi, dw)] if abs(dw) > 0.3 else [dw]):
        for lo in (0.0, 0.7):
            prof = []
            for s in ss:
                f = float(np.clip(((s - sa) / max(sb - sa, 1e-9) - lo) / 0.3, 0.0, 1.0))
                prof.append((float(s), float(y0 + f * dd)))
            out.append(prof)
    plain = _profiles(pts, y0, y1, arm.camera)
    if i0 > 0 or i1 < len(pts) - 1:
        plain = [[(sa + (sb - sa) * s, y) for s, y in pr] for pr in plain]
        plain = [([(0.0, pr[0][1])] if sa > 0 else []) + pr + ([(1.0, pr[-1][1])] if sb < 1 else []) for pr in plain]
    return out + plain


def _above(pts, zreq, step=0.01):
    """Every point of the path (every ``step`` m) at or over the height ``zreq`` asks there."""
    cum = _cum(pts)
    for s in np.linspace(0.0, 1.0, max(2, int(math.ceil(cum[-1] / step)) + 1)):
        p = _point_at(pts, cum, s)
        if p[2] < zreq(p[0], p[1]) - 1e-4:
            return False
    return True


def _lift_to(pts, zreq, slope=1.0):
    """The path's heights raised to what ``zreq`` asks along it, ramped at ``slope`` (rise per metre along the
    path) on either side."""
    cum = _cum([np.r_[p[:2], 0.0] for p in pts])
    req = np.array([zreq(p[0], p[1]) for p in pts])
    out = []
    for i, p in enumerate(pts):
        z = max(p[2], float(np.max(req - slope * np.abs(cum - cum[i]))))
        out.append(np.r_[p[:2], z])
    # the ends stay where they are (the carry starts where the gripper is): straight up or down there
    if out[0][2] > pts[0][2] + 1e-6:
        out = [np.asarray(pts[0], float).copy()] + out
    if out[-1][2] > pts[-1][2] + 1e-6:
        out = out + [np.asarray(pts[-1], float).copy()]
    return out


def run_move(t, arm_id, pid, target):
    """``arm_id``: who asked for the move (a player, where players share an arm)."""
    if t.robot == "gen3_lite":
        from edwin_sim import moves_gen3

        return moves_gen3.run_move(t, t.arm_of(arm_id), pid, target, t.who(arm_id))
    p = t.pieces[pid]
    if p.kind == "cube":
        return move_cube(t, arm_id, pid, target)
    if p.kind == "disc":
        return move_disc(t, arm_id, pid, target)
    if p.kind == "block":
        return move_block(t, arm_id, pid, target)
    return {"ok": False, "reason": f"no move for a {p.kind}", "moved": False}


def _finish(t, arm, before, others0, pid):
    """Go home and collect what went wrong on the way. Returns a list of problems."""
    arm.go_home()
    t.world.step(30)
    probs = []
    kn = t.knocked(others0)
    if kn:
        probs.append("knocked " + ", ".join(f"{k} ({d*1000:.0f} mm)" for k, d in kn))
    hit = t.arms_still(arm.id, before)
    if hit:
        probs.append("bumped arm " + ", ".join(str(h) for h in hit))
    return probs


# ---------------------------------------------------------------------- the grasp, then a weld while carrying
# The grasp itself is physical: the jaws close on the piece and must both touch it, the gripper stopped at the
# piece's width. Then a weld holds the piece to the gripper until release: in Genesis' soft contacts a held
# 10 g cube creeps down the angled jaws about 1 mm every 0.1 s (measured) and drops out after about 1.3 s of
# carrying, which a real servo grip does not do. The weld is a sim assist; it is said in the report.
def grasp_ok(t, arm, p):
    ct = p.ent.get_contacts(with_entity=arm.ent)
    sc = t.world.scene
    names = set()
    for a, b in zip(ct["link_a"].cpu().numpy(), ct["link_b"].cpu().numpy()):
        for li in (int(a), int(b)):
            lk = sc.rigid_solver.links[li]
            if lk.entity.idx == arm.ent.idx:
                names.add(lk.name)
    g = float(arm.q()[so101.GRIP_DOF])
    if g < so101.GRIP_Q_LO + 0.03:
        return False, f"the jaws closed on nothing (gripper at {g:.2f} rad)"
    if "moving_jaw_so101_v1" not in names or "gripper" not in names:
        return False, f"only {sorted(names) or 'no part'} of the gripper touches the piece"
    return True, ""


def weld(t, arm, p):
    # hold the gripper where it stopped on the piece: squeezing on under the weld stores a soft-contact push
    # that shoved the piece 3.3 mm toward the moving jaw when it was let go (measured)
    g = float(arm.q()[so101.GRIP_DOF])
    arm.target[so101.GRIP_DOF] = g
    arm.ent.control_dofs_position(arm.target)
    t.world.step(10)
    rs = t.world.scene.sim.rigid_solver
    a = int(p.ent.links[0].idx)
    b = int(arm.grip_link.idx)
    rs.add_weld_constraint(a, b)
    t._weld = (a, b)


def unweld(t):
    w = getattr(t, "_weld", None)
    if w is not None:
        t.world.scene.sim.rigid_solver.delete_weld_constraint(*w)
        t._weld = None


def _abort(t, arm, why, before, others0, pid):
    unweld(t)
    arm.set_gripper(arm.target[so101.GRIP_DOF] + 0.2, 0.2, 0.1)
    try:
        arm.come_back(np.array([0.0, 0.0, -0.09]))
    except Exception:
        pass
    # back up before going home
    probs = _finish(t, arm, before, others0, pid)
    return {"ok": False, "reason": why + ("; " + "; ".join(probs) if probs else ""), "moved": True}


OFF_CENTRE = (0.003, 0.005)   # m: how far off its centre a cube may be gripped, along the jaws


def _off_centre_grasp(arm, center, cube_yaw, lp):
    """Grasp candidates for a cube a few mm too near the arm's own pan axis (a spot next to the arm's riser, the
    cube left there by another arm with its 1-2 mm placement error): the gripper's centre goes up to 5 mm further
    out than the cube's, along the jaws (closing axis across the reach direction); the jaws still close over 17 mm
    of the cube's faces. Without it, near spots (shape A3 / C1 / E3 / C5) refused cubes 2 mm closer than the spot.
    Returns (picks, the gripper's grasp centre) or ([], center)."""
    rad = np.asarray(center[:2], float) - arm.pan_axis()
    rad = rad / max(float(np.linalg.norm(rad)), 1e-9)
    for y in _prefer(arm, _yaw_options(cube_yaw), center):
        gy = np.array([-math.sin(y), math.cos(y)])      # the gripper's y axis (along the jaws) in the world
        c = float(gy @ rad)
        if abs(c) < 0.9:
            continue
        for sh in OFF_CENTRE:
            c2 = np.asarray(center, float).copy()
            c2[:2] += gy * math.copysign(sh, c)
            pk = plan_grasp(arm, c2, [y], lp, approach=LOW_CARRY_Z - c2[2], all_=True)
            if pk:
                return pk, c2
    return [], center


def _carry_first(arm, picks, pre):
    """Pick candidates from the first one whose lift and carry plan (``pre(c)`` -> (ok, why), from that
    candidate's grasp pose), before the arm moves; (that list, or [] and the first candidate's why)."""
    q0 = arm.target.copy()
    why = None
    try:
        for i, c in enumerate(picks):
            arm.target = q0.copy()
            ok, w = pre(c)
            if ok:
                return picks[i:], ""
            why = why or w
    finally:
        arm.target = q0
    return [], why or "no candidate"


def _descent_ok(arm, a1, down, yaw, off, step=0.02):
    """accept() for plan_carry: '' if the straight descent from the carry's last pose to ``down`` plans, and with a camera
    on the gripper the way back to ready from there too (``Arm.way_back``)."""
    if down is None:
        return lambda legs: ""

    def accept(legs):
        qs, w = arm.plan_line(a1, down, yaw, off, step=step, q_start=legs[-1][0][-1])
        if qs is not None and arm.camera and arm.way_back(off, legs[-1][0][-1]) is None:
            return "no way back from there without the camera touching something"
        return "" if qs is not None else "the descent from that carry's end: " + w

    return accept


def plan_cube_carry(arm, a0, a1, y0, places, off, down=None, down_off=None):
    """Plan a held cube's carry from a0 to a1 for the first release yaw in ``places`` that works: the straight
    candidates for every yaw first (as before S1c), then the arcs about the pan axis, then up through the ready
    pose (``plan_via_ready``); with ``down`` (the release point under a1), only carries whose last pose can go
    straight down there (``down_off``: the piece's point in the hand for that descent, default ``off``).
    Returns (legs, yaw_t, why)."""
    q0 = arm.target.copy()
    doff = off if down_off is None else down_off
    why = None
    for straight, arcs in ((True, False), (False, True)):
        for pl_ in places:
            arm.target = q0.copy()
            legs, w = plan_carry(arm, a0, a1, y0, pl_[0], off, straight=straight, arcs=arcs,
                                 accept=_descent_ok(arm, a1, down, pl_[0], doff))
            arm.target = q0.copy()
            if legs is not None:
                return legs, pl_[0], ""
            why = why or w
    for pl_ in places:
        arm.target = q0.copy()
        legs, w = plan_via_ready(arm, a0, a1, y0, pl_[0], off)
        if legs is not None and _descent_ok(arm, a1, down, pl_[0], doff)(legs):
            legs = None
        arm.target = q0.copy()
        if legs is not None:
            return legs, pl_[0], ""
    return None, None, why or "no carry path"


def plan_via_ready(arm, a0, a1, y0, y1, off, zreq=None):
    """The last way (S1c): from a0 straight up and back to the ready pose (gripper down 8 cm in front of the pan
    axis, 0.18 m up: the whole arm within 0.14 m of its axis, over its own riser), turn the pan there, then the
    straight line out to a1, as ``Arm.go_to`` reaches every approach point. Every point checked against the fixed
    scene (``Arm.hits``) and, with ``zreq``, held over the heights it asks. Returns (legs or None, why)."""
    q_start = arm.target.copy()
    q_t, ok, pe, _ = arm.ik(a1, y1, off, init_q=arm.ready_q(0.0))
    if not ok:
        return None, f"via ready: no IK at the end ({pe*1000:.1f} mm)"
    qr0, qr1 = arm.ready_q(q_start[0]), arm.ready_q(q_t[0])
    p_r0, R0 = arm.fk_world(qr0, off)
    p_r1, R1 = arm.fk_world(qr1, off)
    yr0, yr1 = math.atan2(R0[1, 0], R0[0, 0]), math.atan2(R1[1, 0], R1[0, 0])
    def joint_leg(qa, qb, z_lo):
        # a joint move: the fingers stay down (the pitch is linear in the lift, elbow and wrist joints), the held
        # piece never lower than z_lo
        n = max(2, int(math.ceil(float(np.max(np.abs(qb[:5] - qa[:5]))) / 0.05)))
        out = []
        for k in range(1, n + 1):
            q = qa + (qb - qa) * (k / n)
            hit = arm.hits(q)
            if hit:
                return None, f"the arm would hit {', '.join(hit)}"
            if arm.fk_world(q, off)[0][2] < z_lo - 0.002:
                return None, "the piece would dip"
            out.append(q)
        return out, ""

    qs1, w = arm.plan_line(a0, p_r0, y0, off, step=0.012, yaw_to=yr0, q_start=q_start)
    if qs1 is None:
        qs1, w = joint_leg(q_start, qr0, a0[2])
        if qs1 is None:
            return None, "via ready, going back: " + w
    sweep, w = joint_leg(qs1[-1], qr1, min(a0[2], a1[2]))
    if sweep is None:
        return None, "via ready, turning: " + w
    qs3, w = arm.plan_line(p_r1, a1, yr1, off, step=0.012, yaw_to=y1, q_start=qr1)
    if qs3 is None:
        qs3, w = joint_leg(qr1, q_t, a1[2])
        if qs3 is None:
            return None, "via ready, going out: " + w
    if zreq is not None:
        for q in qs1 + sweep + qs3:
            p = arm.fk_world(q, off)[0]
            if p[2] < zreq(p[0], p[1]) - 1e-3:
                return None, "via ready: too low near the rack"
    d1 = float(np.linalg.norm(p_r0 - a0))
    d2 = max(0.05, 0.10 * abs(float(qr1[0] - qs1[-1][0])))
    d3 = float(np.linalg.norm(a1 - p_r1))
    return [(qs1, d1), (sweep, d2), (qs3, d3)], ""


def move_cube(t, arm_id, pid, target, verbose=False):
    arm = t.arms[arm_id]
    p = t.pieces[pid]
    w, _, h = p.size
    pos0, q0 = p.pose()
    cube_yaw = so101.yaw_of_quat(q0)
    tgt = t.places[target]
    center_pick = pos0.copy()
    center_place = np.array([tgt.xy[0], tgt.xy[1], tgt.z + h / 2 + DROP_Z])
    lp = so101.grasp_local_point(w, h)
    gopen = so101.q_for_gap(w + so101.FIXED_SIDE_GAP + 0.004)
    before = {a: x.q() for a, x in t.arms.items()}
    others0 = t.others_snapshot(pid)
    # plan both ends before moving
    picks = plan_grasp(arm, center_pick, _prefer(arm, _yaw_options(cube_yaw), center_pick), lp,
                       approach=LOW_CARRY_Z - center_pick[2], all_=True)
    if not picks:
        picks, center_pick = _off_centre_grasp(arm, center_pick, cube_yaw, lp)
    if not picks:
        return {"ok": False, "reason": f"arm {arm_id}: no top-down grasp of {pid} solves (IK)", "moved": False}
    yaw_p, qa, qg, za_p = picks[0]
    rel = so101.wrap(cube_yaw - yaw_p)            # cube yaw in the gripper's frame
    place_yaws = [so101.wrap(k * math.pi / 2 - rel) for k in range(4)]   # cube ends grid-aligned
    # the release planned with the cube where it will sit in the hand (S1c: ``held_point``)
    places = [plan_grasp(arm, center_place, [y], held_point(lp), approach=LOW_CARRY_Z - center_place[2])
              for y in _prefer(arm, place_yaws, center_place)]
    places = [x for x in places if x is not None]
    if not places:
        return {"ok": False, "reason": f"arm {arm_id}: no top-down release over {target} solves (IK)", "moved": False}
    place = places[0]
    yaw_t, za_t = place[0], place[3]
    za = min(za_p, za_t)

    # the carry too, before moving (S1c): a move with no carry path is refused here, not after the pick. Planned
    # with the piece where it will sit in the hand (``held_point``), as the carry after the pick will be.
    lp_h = held_point(lp)

    def pre(c):
        top = np.r_[center_pick[:2], min(c[3], za_t)]
        qs, w = arm.plan_line(center_pick, top, c[0], lp, step=0.02, q_start=c[2])
        if qs is None:
            return False, "lifting: " + w
        arm.target = qs[-1].copy()
        a0p = arm.fk_world(arm.target, lp_h)[0]
        legs, _, w = plan_cube_carry(arm, a0p, np.r_[center_place[:2], top[2]], c[0], places, lp_h,
                                     down=center_place)
        return legs is not None, "carrying: " + w

    picks, why = _carry_first(arm, picks, pre)
    if not picks:
        return {"ok": False, "reason": f"arm {arm_id}: no carry of {pid} to {target} plans ({why}); refused before "
                                       "moving", "moved": False}
    # ---- pick
    arm.set_gripper(gopen, 0.3, 0.05)
    pick, why = go_to_first(arm, picks, center_pick, lp)
    if pick is None:
        return _abort(t, arm, "going to the piece: " + why, before, others0, pid)
    yaw_p, qa, qg, za_p = pick
    za = min(za_p, za_t)
    ok, why = arm.move_line(np.r_[center_pick[:2], za_p], center_pick, yaw_p, lp, step=0.01)
    if not ok:
        return _abort(t, arm, "descending to the piece: " + why, before, others0, pid)
    arm.set_gripper(so101.GRIP_Q_LO, 0.45, 0.25)
    ok, why = grasp_ok(t, arm, p)
    if not ok:
        return _abort(t, arm, f"grasp of {pid} missed: " + why, before, others0, pid)
    weld(t, arm, p)
    ok, why = arm.move_line(center_pick, np.r_[center_pick[:2], za], yaw_p, lp, step=0.02)
    if not ok:
        return _abort(t, arm, "lifting: " + why, before, others0, pid)
    # where the piece sits in the hand
    gp, gq = arm.grip_pose()
    pp, _ = p.pose()
    if pp[2] < center_pick[2] + (za - center_pick[2]) * 0.6:
        return _abort(t, arm, f"{pid} not held after the grasp (it stayed {pp[2]*1000:.0f} mm high)", before, others0, pid)
    off = so101.quat_to_mat(gq).T @ (pp - gp)     # piece centre in the gripper frame
    # ---- carry at the safe height, turning to the release yaw
    a0 = arm.local_to_world(off)
    a1 = np.r_[center_place[:2], za]
    legs, yaw_t, why = plan_cube_carry(arm, a0, a1, yaw_p, places, off, down=center_place)
    if legs is None:
        # as it was planned before moving: the piece at its expected place in the hand, from the commanded lift
        # pose (the piece's mm in the hand, and the arm's sag, can tip a marginal path)
        legs, yaw_t, _ = plan_cube_carry(arm, arm.fk_world(arm.target, lp_h)[0], a1, yaw_p, places, lp_h,
                                         down=center_place, down_off=off)
    d_off = off
    if legs is None and float(np.linalg.norm(off - lp_h)) < HAND_SLACK:
        # and the release too, as planned: the piece lands its mm off (within the placing tolerance)
        legs, yaw_t, _ = plan_cube_carry(arm, arm.fk_world(arm.target, lp_h)[0], a1, yaw_p, places, lp_h,
                                         down=center_place)
        d_off = lp_h
    if legs is None:
        dv = np.round(1000 * (off - lp_h), 1).tolist()
        return _abort(t, arm, f"carrying: {why} (the piece {dv} mm off its expected place in the hand; the plan "
                      "before moving had a path)", before, others0, pid)
    ok, why = _follow_legs(arm, legs, 0.15, max_qd=CARRY_QD)
    if not ok:
        return _abort(t, arm, "carrying: " + why, before, others0, pid)
    pp, _ = p.pose()
    if np.linalg.norm(pp - arm.local_to_world(off)) > 0.01:
        return _abort(t, arm, f"{pid} slipped in the jaws while carrying", before, others0, pid)
    ok, why = arm.move_line(a1, center_place, yaw_t, d_off, step=0.02)
    if not ok:
        return _abort(t, arm, "descending to the target: " + why, before, others0, pid)
    unweld(t)
    arm.set_gripper(gopen, 0.35, 0.2)
    ok, why = arm.move_line(center_place, np.r_[center_place[:2], za], yaw_t, d_off, step=0.01)
    if not ok:
        return _abort(t, arm, "leaving the target: " + why, before, others0, pid)
    arm.come_back(off)
    probs = _finish(t, arm, before, others0, pid)
    pf, qf = p.pose()
    err = float(np.linalg.norm(pf[:2] - tgt.xy))
    tilt = math.degrees(math.acos(np.clip(so101.quat_to_mat(qf)[2, 2], -1, 1)))
    reasons = []
    if err > PLACE_TOL_M:
        reasons.append(f"{pid} ended {err*1000:.1f} mm off {target}")
    if tilt > 10:
        reasons.append(f"{pid} tipped ({tilt:.0f} deg)")
    if abs(pf[2] - (tgt.z + h / 2)) > 0.006:
        reasons.append(f"{pid} not resting on {target} (z {pf[2]*1000:.0f} mm)")
    reasons += probs
    return {"ok": not reasons, "reason": "; ".join(reasons) if reasons else "done", "moved": True,
            "error_m": round(err, 4), "yaw_pick": round(yaw_p, 3), "yaw_place": round(yaw_t, 3)}


APPROACH_Z = 0.045
DROP_Z = 0.0015
PLACE_TOL_M = 0.005
CARRY_QD = 1.3       # rad/s: peak joint speed of a carry (as Arm.move_q's default; S1c)
HAND_SLACK = 0.003    # m: a cube this near its expected place in the hand may be released as planned (S1c)
# Where a gripped piece sits in the hand, from the grasp point: the moving jaw pushes it onto the fixed jaw (the
# grasp point leaves FIXED_SIDE_GAP there) and a little up (measured on a cube: [-4.2, 0.1, 1.0] mm).
HELD_SHIFT = np.array([-0.0042, 0.0, 0.001])


def held_point(lp):
    """Expected place of a gripped piece's centre in the gripper frame, for a grasp aimed at ``lp``."""
    return np.asarray(lp, float) + HELD_SHIFT
# Cubes travel low: the grasp point this high keeps a held 22 mm cube's bottom 5 mm over the other cubes, and the
# gripper stays low beside the neighbours' shoulders (on their 0.13 m risers).
LOW_CARRY_Z = 0.038
SAFE_Z = 0.165        # discs (Connect Four) travel over the 0.144 m rack
SAFE_Z_LOW = 0.11


# ---------------------------------------------------------------------- discs (Connect Four)
def disc_grasp_lp(t):
    """Grasp point for a disc held across its thickness: the disc's centre 2 mm above the jaws' lowest point, so
    the disc's lower half (9 mm) hangs below the fingertips and can go into a column while the jaws stay above."""
    g = t.config["c4"]
    x = so101.FIXED_TIP_FACE_X + so101.FIXED_SIDE_GAP + g["disc_t"] / 2.0
    z = so101.LOW_Z + 0.002
    return np.array([x, 0.0, z])


RACK_KEEP = 0.035     # m: a held disc's centre this near the rack (seen from above) travels at SAFE_Z or higher


def rack_zreq(t):
    """(x, y) -> lowest height of a held disc's centre there: SAFE_Z near the rack (its 0.144 m top, the disc's
    lower half and a margin), nothing elsewhere (the slots' discs and chocks are far lower than any carry)."""
    g = t.config["c4"]
    ha, hb = g["width"] / 2, g["gap"] / 2 + g["wall_t"]

    def zreq(x, y):
        a, b = _rack_coords(t, np.array([x, y]))
        d = math.hypot(max(abs(a) - ha, 0.0), max(abs(b) - hb, 0.0))
        return SAFE_Z if d < RACK_KEEP else 0.0

    return zreq


def plan_disc_carry(t, arm, a0, rel, yaw_p, places, off, down_off=None):
    """Plan a held disc's carry from a0 (over its slot, at the pick's safe height) to over ``rel`` (the release
    point), for the first release yaw in ``places`` that works, from the arm's current target pose.

    First as before S1c: rise to the higher of the two safe heights, carry there (``plan_carry``, straight paths
    then arcs), settle at the release. Then (S1c) an arc about the pan axis from each end's own safe height to the
    other's, lifted to SAFE_Z near the rack: a far slot has its safe height at SAFE_Z_LOW (no IK at SAFE_Z there),
    and the old way carried at SAFE_Z right over it.

    Returns (legs, a1, yaw_t, pre) with ``pre`` the legs [(qs, length)] to drive before ``legs`` (the rise), and
    a1 the point the carry ends at; or (None, why, None, None)."""
    zreq = arm.over = rack_zreq(t)
    doff = off if down_off is None else down_off   # the disc's point in the hand for the lowering
    q0 = arm.target.copy()
    a0 = np.asarray(a0, float)
    za_t = places[0][3]
    why = None
    pre = []
    a0h = a0
    hi = max(za_t, a0[2])
    ok = True
    if hi > a0[2] + 1e-3:
        qs, w = arm.plan_line(a0, np.r_[a0[:2], hi], yaw_p, off, step=0.02)
        if qs is None:
            why, ok = "rising to carry: " + w, False
        else:
            pre = [(qs, hi - a0[2])]
            arm.target = qs[-1].copy()
            a0h = np.r_[a0[:2], hi]
    if ok:
        q1 = arm.target.copy()
        a1 = np.r_[rel[:2], hi if abs(za_t - a0[2]) > 1e-3 else za_t]
        for straight, arcs in ((True, False), (False, True)):
            for pl_ in places:
                arm.target = q1.copy()
                legs, w = plan_carry(arm, a0h, a1, yaw_p, pl_[0], off, zreq=zreq, straight=straight, arcs=arcs,
                                     accept=_descent_ok(arm, a1, rel, pl_[0], doff, step=0.01))
                if legs is not None:
                    arm.target = q0
                    return legs, a1, pl_[0], pre
                why = why or w
    for pl_ in places:
        arm.target = q0.copy()
        a1 = np.r_[rel[:2], pl_[3]]
        legs, w = plan_carry(arm, a0, a1, yaw_p, pl_[0], off, zreq=zreq, straight=False,
                             accept=_descent_ok(arm, a1, rel, pl_[0], doff, step=0.01))
        if legs is not None:
            arm.target = q0
            return legs, a1, pl_[0], []
    for pl_ in places:
        arm.target = q0.copy()
        a1 = np.r_[rel[:2], pl_[3]]
        legs, w = plan_via_ready(arm, a0, a1, yaw_p, pl_[0], off, zreq=zreq)
        if legs is not None and _descent_ok(arm, a1, rel, pl_[0], doff, step=0.01)(legs):
            legs = None
        if legs is not None:
            arm.target = q0
            return legs, a1, pl_[0], []
    arm.target = q0
    return None, why or "no carry path", None, None


def move_disc(t, arm_id, pid, target):
    arm = t.arms[arm_id]
    p = t.pieces[pid]
    g = t.config["c4"]
    pos0, q0 = p.pose()
    axis = so101.quat_to_mat(q0)[:, 2]                # a Genesis cylinder's axis is its local z
    axis_yaw = math.atan2(axis[1], axis[0])
    lp = disc_grasp_lp(t)
    gopen = so101.q_for_gap(g["disc_t"] + so101.FIXED_SIDE_GAP + 0.005)
    before = {a: x.q() for a, x in t.arms.items()}
    others0 = t.others_snapshot(pid)
    picks = plan_grasp(arm, pos0, _prefer(arm, [axis_yaw, so101.wrap(axis_yaw + math.pi)], pos0), lp, all_=True)
    if not picks:
        return {"ok": False, "reason": f"arm {arm_id}: no grasp of {pid} solves (IK)", "moved": False}
    yaw_p, qa, qg, za_p = picks[0]
    tgt = t.places[target]
    if tgt.kind == "column":
        u, n = c4_frame(t)
        rel = np.r_[tgt.xy, g["height"] - so101.LOW_Z + lp[2] + 0.003]   # jaws' lowest point 3 mm over the walls
        ny = math.atan2(n[1], n[0])
        yaws_t = [ny, so101.wrap(ny + math.pi)]
        approach = 0.025
    else:
        rel = np.array([tgt.xy[0], tgt.xy[1], g["disc_d"] / 2 + DROP_Z])
        ay = 0.0 if tgt.extra.get("axis_x") else math.pi / 2
        yaws_t = [ay, so101.wrap(ay + math.pi)]
        approach = None
    places = [plan_grasp(arm, rel, [y], lp, approach=approach) for y in _prefer(arm, yaws_t, rel)]
    places = [x for x in places if x is not None]
    if not places:
        return {"ok": False, "reason": f"arm {arm_id}: no release over {target} solves (IK)", "moved": False}
    place = places[0]
    yaw_t, za_t = place[0], place[3]
    za = max(za_t, min(za_p, SAFE_Z))

    # the carry too, before moving (S1c): a move with no carry path is refused here, not after the pick
    lp_h = held_point(lp)

    def pre(c):
        top = np.r_[pos0[:2], c[3]]
        qs, w = arm.plan_line(pos0, top, c[0], lp, step=0.02, q_start=c[2])
        if qs is None:
            return False, "lifting: " + w
        arm.target = qs[-1].copy()
        r = plan_disc_carry(t, arm, arm.fk_world(arm.target, lp_h)[0], rel, c[0], places, lp_h)
        return r[0] is not None, "carrying: " + str(r[1])

    picks, why = _carry_first(arm, picks, pre)
    if not picks:
        return {"ok": False, "reason": f"arm {arm_id}: no carry of {pid} to {target} plans ({why}); refused before "
                                       "moving", "moved": False}
    # ---- pick
    arm.set_gripper(gopen, 0.3, 0.05)
    pick, why = go_to_first(arm, picks, pos0, lp)
    if pick is None:
        return _abort(t, arm, "going to the disc: " + why, before, others0, pid)
    yaw_p, qa, qg, za_p = pick
    za = max(za_t, min(za_p, SAFE_Z))
    ok, why = arm.move_line(np.r_[pos0[:2], za_p], pos0, yaw_p, lp, step=0.02)
    if not ok:
        return _abort(t, arm, "descending to the disc: " + why, before, others0, pid)
    arm.set_gripper(so101.GRIP_Q_LO, 0.45, 0.25)
    ok, why = grasp_ok(t, arm, p)
    if not ok:
        return _abort(t, arm, f"grasp of {pid} missed: " + why, before, others0, pid)
    weld(t, arm, p)
    ok, why = arm.move_line(pos0, np.r_[pos0[:2], za_p], yaw_p, lp, step=0.02)
    if not ok:
        return _abort(t, arm, "lifting: " + why, before, others0, pid)
    gp, gq = arm.grip_pose()
    pp, _ = p.pose()
    off = so101.quat_to_mat(gq).T @ (pp - gp)
    a0 = arm.local_to_world(off)
    legs, a1, yaw_t, pre = plan_disc_carry(t, arm, a0, rel, yaw_p, places, off)
    if legs is None:
        # as it was planned before moving (the disc at its expected place in the hand, from the commanded lift pose)
        r = plan_disc_carry(t, arm, arm.fk_world(arm.target, lp_h)[0], rel, yaw_p, places, lp_h, down_off=off)
        if r[0] is not None:
            legs, a1, yaw_t, pre = r
    if legs is None:
        return _abort(t, arm, "carrying: " + a1, before, others0, pid)
    for qs, dist in pre:
        ok, why = _follow_legs(arm, [(qs, dist)], 0.10, max_qd=CARRY_QD)
        if not ok:
            return _abort(t, arm, "rising to carry: " + why, before, others0, pid)
    ok, why = _follow_legs(arm, legs, 0.15, max_qd=CARRY_QD)
    if not ok:
        return _abort(t, arm, "carrying: " + why, before, others0, pid)
    ok, why = arm.move_line(a1, rel, yaw_t, off, step=0.01, speed=0.05)
    if not ok:
        return _abort(t, arm, "lowering: " + why, before, others0, pid)
    unweld(t)
    arm.set_gripper(gopen, 0.3, 0.2)
    t.world.step(60)
    arm.move_line(rel, np.r_[rel[:2], a1[2]], yaw_t, off, step=0.02)
    arm.come_back(off)
    probs = _finish(t, arm, before, others0, pid)
    pf, qf = p.pose()
    reasons = []
    if tgt.kind == "column":
        o = g["offs"][tgt.extra["index"]]
        a, b = _rack_coords(t, pf)
        n_after = column_count(t, target)
        expect_z = g["base_h"] + (n_after - 0.5) * g["disc_d"]
        err = abs(a - o)
        if not disc_in_rack(t, pid) or err > g["pitch"] / 2:
            reasons.append(f"{pid} did not go down {target} (z {pf[2]*1000:.0f} mm, {err*1000:.0f} mm along the rack)")
        elif abs(pf[2] - expect_z) > 0.006:
            reasons.append(f"{pid} stuck in {target} at z {pf[2]*1000:.0f} mm (lowest free slot {expect_z*1000:.0f} mm)")
    else:
        err = float(np.linalg.norm(pf[:2] - tgt.xy))
        if err > PLACE_TOL_M:
            reasons.append(f"{pid} ended {err*1000:.1f} mm off {target}")
        if abs(pf[2] - g["disc_d"] / 2) > 0.006:
            reasons.append(f"{pid} fell over (z {pf[2]*1000:.0f} mm)")
    reasons += probs
    return {"ok": not reasons, "reason": "; ".join(reasons) if reasons else "done", "moved": True,
            "error_m": round(float(err), 4)}


# ---------------------------------------------------------------------- Jenga
def jenga_refuse(t, arm, pid, target):
    if target == "out":
        p = t.pieces[pid]
        if getattr(p, "out", False):
            return f"{pid} is already out of the tower"
        top = max(getattr(q, "layer", -1) for q in t.pieces.values() if q.kind == "block" and not getattr(q, "out", False))
        if p.layer >= top:
            return f"{pid} is in the top layer: take blocks from below it"
        return ""
    if target.startswith("top:"):
        p = t.pieces[pid]
        if not getattr(p, "out", False):
            return f"{pid} has not been taken out yet"
        return ""
    return f"{target} is not a Jenga place (use 'out' or 'top:0..2')"


def move_block(t, arm_id, pid, target):
    if t.robot == "gen3_lite":
        from edwin_sim import jenga_gen3 as jenga
    else:
        from edwin_sim import jenga

    if target == "out":
        return jenga.take_out(t, arm_id, pid)
    return jenga.put_on_top(t, arm_id, pid, int(target.split(":")[1]))
