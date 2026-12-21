"""One table, four SO-101, one game scene: build it, read its state, run one scripted move.

    from edwin_sim.scene import Table
    t = Table.build("shape")            # or "tictactoe", "tictactoe4", "connect4", "jenga", "jenga_leaning"
    t.get_state()                       # dict, JSON-ready
    t.do_move(2, "R1", "C3")            # {"ok", "reason", "state_after"}

Pieces are known by id and their poses come from the sim (state-based, no vision). Places are the spots, cells,
columns or slots a move can involve. Moves run one at a time: the other three arms wait at home.
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from edwin_sim import layout as L
from edwin_sim import so101
from edwin_sim.world import World

PLACE_TOL = 0.005     # m: a placed piece more than this off its target (in the table plane) makes ok false
KNOCK_TOL = 0.006     # m: another piece moved more than this during a move = it was knocked


def riser_color(name: str, config: dict, teams: dict, arm: int):
    """Each riser takes its arm's piece colour, muted (its team's in the team games), so a picture shows who is who."""
    team = next((k for k, v in teams.items() if arm in v), None)
    per_team = name.startswith(("tictactoe", "connect4")) or config.get("colors") == "per_team"
    c = np.array(L.COLORS[L.TEAM_COLORS[team] if per_team and team else L.ARM_COLORS[arm]])
    return tuple(0.55 * c + 0.12)
APPROACH = 0.045      # m: the approach point above a grasp or a release
CARRY = 0.060         # m: carrying height of the grasp point above the boards
DROP = 0.0015         # m: a piece is let go this high above its resting height


class Piece:
    def __init__(self, pid, kind, color, size, ent=None, owner=None, team=None, movable=True):
        self.id, self.kind, self.color, self.size = pid, kind, color, tuple(size)
        self.ent, self.owner, self.team, self.movable = ent, owner, team, movable

    def pose(self):
        p = self.ent.get_pos().cpu().numpy().reshape(-1).astype(float)
        q = self.ent.get_quat().cpu().numpy().reshape(-1).astype(float)
        return p, q


class Place:
    def __init__(self, pid, kind, xy, z=0.0, owner=None, blocked=False, yaw=0.0, extra=None):
        self.id, self.kind, self.xy, self.z = pid, kind, np.asarray(xy, float), float(z)
        self.owner, self.blocked, self.yaw = owner, blocked, yaw
        self.extra = extra or {}


class Table:
    """The built scene. Use ``Table.build(name, **config)``."""

    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config
        self.world: World | None = None
        self.arms: dict[int, so101.Arm] = {}
        self.pieces: dict[str, Piece] = {}
        self.places: dict[str, Place] = {}
        self.teams = config.get("teams", L.TEAMS_DEFAULT)
        self.cams = {}
        self.log: list[dict] = []
        self.reach: dict | None = None   # (arm, place) -> bool, loaded from the reach check if present

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, name: str, seed: int = 0, cameras: bool = True, wrist_res=(640, 480), scene_res=(1280, 960),
              **config):
        from edwin_sim import scenes

        t = cls(name, config)
        t.world = World(seed=seed)
        gs = t.world.gs
        sc = t.world.scene
        # table and risers
        names = t.world.names
        e = sc.add_entity(gs.morphs.Plane(pos=(0.0, 0.0, -0.75)), surface=gs.surfaces.Default(color=(0.32, 0.33, 0.35)))
        names[e.idx] = "floor"
        e = sc.add_entity(gs.morphs.Box(size=(L.TABLE_SIZE, L.TABLE_SIZE, L.TABLE_THICK), pos=(0, 0, -L.TABLE_THICK / 2),
                                        fixed=True), surface=gs.surfaces.Default(color=(0.86, 0.84, 0.80)))
        names[e.idx] = "table"
        # the floor plane sits under the table's underside
        for a in L.ARM_DIRS:
            rp, rs = L.riser_pose(a)
            e = sc.add_entity(gs.morphs.Box(size=rs, pos=tuple(rp), fixed=True),
                              surface=gs.surfaces.Default(color=riser_color(name, config, t.teams, a)))
            names[e.idx] = f"riser {a}"
        ents = {}
        for a in L.ARM_DIRS:
            bp, by = L.arm_base_pose(a)
            ents[a] = sc.add_entity(gs.morphs.MJCF(file=so101.model_path(), pos=tuple(bp),
                                                   euler=(0.0, 0.0, math.degrees(by))))
            names[ents[a].idx] = f"arm {a}"
        n_before = len(sc.entities)
        # the game: places and pieces
        builder = getattr(scenes, "build_" + scenes.BUILDERS[name])
        builder(t, gs, sc, **config)
        for e in sc.entities[n_before:]:     # the game's fixed parts (rack, chocks, tiles' markers): one name
            names.setdefault(e.idx, "the " + t.name + " fixture")
        # cameras
        if cameras:
            # high and steep so arm 1's upright home body doesn't hide the board; arm 1 at the image's bottom edge
            t.cams["scene"] = sc.add_camera(res=scene_res, pos=(0.0, -0.36, 1.18), lookat=(0.0, -0.01, 0.0),
                                            fov=40, GUI=False)
            t.cams["top"] = sc.add_camera(res=(960, 960), pos=(0.0, 0.0, 1.30), lookat=(0.0, 0.0, 0.0),
                                          up=(0.0, 1.0, 0.0), fov=28, GUI=False)
            for a in L.ARM_DIRS:
                # D435i colour: 640 x 480 at the datasheet's 42 deg vertical field of view (the 69 x 42 deg of
                # the datasheet is its 16:9 mode; 4:3 at the same height gives 54 deg across).
                t.cams[f"wrist{a}"] = sc.add_camera(res=wrist_res, pos=(0, 0, 1), lookat=(0, 0, 0), fov=42,
                                                    GUI=False, near=0.01, far=3.0)
        sc.build()
        for a, e in ents.items():
            bp, by = L.arm_base_pose(a)
            t.arms[a] = so101.Arm(t.world, e, a, bp, by, home=L.HOME_Q)
            e.set_dofs_position(L.HOME_Q)
            e.control_dofs_position(L.HOME_Q)
        if cameras:
            th = math.radians(-20.0)   # lens tilted 20 deg toward the jaw tips
            fwd = np.array([-math.sin(th), 0.0, -math.cos(th)])
            zc = -fwd
            xc = np.array([0.0, 1.0, 0.0])
            yc = np.cross(zc, xc)
            T = np.eye(4)
            T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = xc, yc, zc, (0.0, 0.0, -0.013)
            for a, e in ents.items():
                t.cams[f"wrist{a}"].attach(e.get_link("wrist_d435i"), T)
        scenes.after_build(t)
        t.world.step(60)
        t._initial = {pid: p.pose() for pid, p in t.pieces.items()}
        t._load_reach()
        return t

    def reset(self, settle: int = 40):
        """Every piece back where the build left it and every arm at home, velocities zero: the scene as built,
        without rebuilding it (used between reach tests, check rounds and Jenga takes)."""
        from edwin_sim import scenes

        scenes.unweld(self)
        for a, arm in self.arms.items():
            arm.ent.set_dofs_position(arm.home)
            arm.ent.zero_all_dofs_velocity()
            arm.ent.control_dofs_position(arm.home)
            arm.target = arm.home.copy()
        for pid, (pos, quat) in self._initial.items():
            p = self.pieces[pid]
            if not p.movable:
                continue
            p.ent.set_pos(np.asarray(pos))
            p.ent.set_quat(np.asarray(quat))
            p.ent.zero_all_dofs_velocity()
            p.out = False
        self.world.step(settle)

    def _load_reach(self):
        path = os.path.join(os.path.dirname(__file__), "reach", f"{self.name}.json")
        if os.path.exists(path):
            d = json.load(open(path))
            self.reach = {(int(r["arm"]), r["place"]): bool(r["reachable"]) for r in d["rows"]}

    # ------------------------------------------------------------------ helpers
    def add_piece(self, gs, sc, pid, kind, color, size, pos, euler=(0, 0, 0), owner=None, team=None, rho=650.0,
                  friction=0.9, movable=True):
        col = L.COLORS.get(color, (0.5, 0.5, 0.5))
        if kind == "disc":
            morph = gs.morphs.Cylinder(radius=size[0] / 2.0, height=size[1], pos=tuple(pos), euler=tuple(euler),
                                       fixed=not movable)
        else:
            morph = gs.morphs.Box(size=tuple(size), pos=tuple(pos), euler=tuple(euler), fixed=not movable)
        ent = sc.add_entity(morph, material=gs.materials.Rigid(rho=rho, friction=friction),
                            surface=gs.surfaces.Default(color=col))
        p = Piece(pid, kind, color, size, ent, owner, team, movable)
        self.world.names[ent.idx] = pid
        self.pieces[pid] = p
        return p

    def add_marker(self, gs, sc, xy, size, color=(0.55, 0.55, 0.55), z=0.0005, h=0.001):
        sc.add_entity(gs.morphs.Box(size=(size[0], size[1], h), pos=(xy[0], xy[1], z), fixed=True, collision=False),
                      surface=gs.surfaces.Default(color=color))

    def piece_place(self, pid):
        """Id of the place a piece rests on, or None."""
        p = self.pieces[pid]
        pos, _ = p.pose()
        best, bd = None, 1e9
        for pl in self.places.values():
            if pl.kind in ("column", "top", "out"):
                continue
            d = float(np.linalg.norm(pos[:2] - pl.xy))
            rest_z = pl.z + p.size[-1] / 2.0 if p.kind != "disc" else pl.z + p.size[0] / 2.0
            if d < 0.015 and abs(pos[2] - rest_z) < 0.012 and d < bd:
                best, bd = pl.id, d
        return best

    def occupant(self, place_id):
        pl = self.places[place_id]
        if pl.kind == "column":
            from edwin_sim import scenes
            return scenes.column_count(self, place_id)
        for pid in self.pieces:
            if self.pieces[pid].movable and self.piece_place(pid) == place_id:
                return pid
        return None

    # ------------------------------------------------------------------ state
    def get_state(self) -> dict:
        arms = []
        for a, arm in self.arms.items():
            team = next((k for k, v in self.teams.items() if a in v), None)
            arms.append({"id": a, "team": team, "home": [round(float(x), 3) for x in arm.home[:5]],
                         "at_home": bool(np.max(np.abs(arm.q()[:5] - arm.home[:5])) < 0.05)})
        on = {pid: self.piece_place(pid) for pid in self.pieces}
        pieces = []
        for pid, p in self.pieces.items():
            pos, q = p.pose()
            pieces.append({"id": pid, "kind": p.kind, "color": p.color, "team": p.team, "owner": p.owner,
                           "pos": [round(float(x), 4) for x in pos], "quat": [round(float(x), 4) for x in q],
                           "on": on[pid], "movable": p.movable})
        places = []
        for plid, pl in self.places.items():
            if pl.kind == "column":
                from edwin_sim import scenes
                n = scenes.column_count(self, plid)
                occ = {"count": n, "full": n >= pl.extra.get("rows", 6)}
            else:
                occ = next((pid for pid, o in on.items() if o == plid and self.pieces[pid].movable), None)
            places.append({"id": plid, "kind": pl.kind, "pos": [round(float(pl.xy[0]), 4), round(float(pl.xy[1]), 4),
                                                                round(pl.z, 4)],
                           "owner": pl.owner, "blocked": pl.blocked, "occupied_by": occ})
        return {"scene": self.name, "t_sim_s": round(self.world.t * self.world.dt, 2), "arms": arms,
                "pieces": pieces, "places": places}

    # ------------------------------------------------------------------ the move call
    def can_reach(self, arm: int, place_id: str) -> bool:
        if self.reach is not None and (arm, place_id) in self.reach:
            return self.reach[(arm, place_id)]
        return L.place_reach_ok(arm, self.places[place_id].xy)

    def do_move(self, arm: int, piece: str, target: str) -> dict:
        from edwin_sim import scenes

        t0 = self.world.t
        res = self._do_move(arm, piece, target)
        res["sim_s"] = round((self.world.t - t0) * self.world.dt, 2)
        res["state_after"] = self.get_state()
        self.log.append({"arm": arm, "piece": piece, "to": target, "ok": res["ok"], "reason": res["reason"],
                         "error_m": res.get("error_m"), "sim_s": res["sim_s"]})
        return res

    def _do_move(self, arm, piece, target):
        from edwin_sim import scenes

        if arm not in self.arms:
            return {"ok": False, "reason": f"no arm {arm}: arms are 1 to 4", "moved": False}
        if piece not in self.pieces:
            return {"ok": False, "reason": f"no piece {piece}", "moved": False}
        p = self.pieces[piece]
        if not p.movable:
            return {"ok": False, "reason": f"{piece} is fixed (a blocking tile)", "moved": False}
        kind = scenes.target_kind(self, piece, target)
        if kind is None:
            return {"ok": False, "reason": f"no place {target}", "moved": False}
        # refusals before moving
        why = scenes.refuse(self, arm, piece, target)
        if why:
            return {"ok": False, "reason": why, "moved": False}
        return scenes.run_move(self, arm, piece, target)

    # ------------------------------------------------------------------ motion pieces shared by the scenes
    def others_snapshot(self, exclude: str):
        return {pid: p.pose()[0] for pid, p in self.pieces.items() if pid != exclude and p.movable}

    def knocked(self, before: dict, tol=KNOCK_TOL):
        out = []
        for pid, p0 in before.items():
            p1 = self.pieces[pid].pose()[0]
            if float(np.linalg.norm(p1 - p0)) > tol:
                out.append((pid, float(np.linalg.norm(p1 - p0))))
        return out

    def arms_still(self, moving: int, before: dict, tol=0.03):
        bad = []
        for a, q0 in before.items():
            if a == moving:
                continue
            dq = np.abs(self.arms[a].q()[:5] - q0[:5])
            if float(np.max(dq)) > tol:
                bad.append(f"{a} ({float(np.max(dq)):.2f} rad at joint {int(np.argmax(dq))})")
        return bad

    # ------------------------------------------------------------------ pictures
    def render(self, cam: str):
        return self.cams[cam].render(rgb=True)[0]

    def save(self, cam: str, path: str):
        import imageio

        os.makedirs(os.path.dirname(path), exist_ok=True)
        imageio.imwrite(path, self.render(cam))
        return path
