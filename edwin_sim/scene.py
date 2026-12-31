"""One table, four arms, one game scene: build it, read its state, run one scripted move.

    from edwin_sim.scene import Table
    t = Table.build("shape")            # or "tictactoe", "tictactoe4", "connect4", "jenga", "jenga_leaning"
    t.get_state()                       # dict, JSON-ready
    t.do_move(2, "R1", "C3")            # {"ok", "reason", "state_after"}
    t = Table.build("shape", robot="gen3_lite")     # the same on 4 Kinova Gen3 lite instead of 4 SO-101
    t = Table.build("shape", arm_camera=False)      # the SO-101 without the camera on its gripper (so101_camera.py)
    t = Table.build("tictactoe", robot="gen3_lite", arms=3)     # three arms, four players: 2 and 4 share arm 2 (three_arms.py)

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
from edwin_sim import so101, so101_camera, three_arms
from edwin_sim.robots import layout_of, reach_path, robot_of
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
        self.robot = robot_of(config)    # "so_101" (default) or "gen3_lite"
        self.L = layout_of(self.robot)
        self.three = three_arms.is_on(config)    # three arms for four players: 2 and 4 share arm 2
        if self.three:
            if self.robot != "gen3_lite":
                raise ValueError(f"arms: 3 is for the gen3_lite, not the {self.robot}")
            self.L = three_arms.Layout(self.L, name, three_arms.table_of(config))
        self.players = list(three_arms.PLAYERS) if self.three else list(self.L.ARM_DIRS)
        self.arm_camera = so101_camera.on(config)    # the SO-101's gripper carries its D435i
        self.solids: dict = {}           # name -> the scene's fixed parts, for the Gen3 lite's planner
        self.path: dict | None = None    # the last move's joint path (Gen3 lite), as written to ``paths``
        self.paths: str | None = os.environ.get("EDWIN_JOINT_PATHS")    # a folder: each move's joint path is written there
        self.world: World | None = None
        self.arms: dict[int, so101.Arm] = {}
        self.still: dict = {}            # {name: entity}: arms that stand there and never move (three_arms.still)
        self.pieces: dict[str, Piece] = {}
        self.places: dict[str, Place] = {}
        self.teams = config.get("teams", L.TEAMS_DEFAULT)
        self.cams = {}
        self.log: list[dict] = []
        self.reach: dict | None = None   # (arm, place) -> bool, loaded from the reach check if present
        self.no_take: set = set()        # (arm, place) where it can put a piece down but not pick it up again

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, name: str, seed: int = 0, cameras: bool = True, scene_res=(1280, 960), cam_res=(1280, 720),
              before_build=None, **config):
        """``before_build``: a function f(table, gs, scene) called just before the scene is built, to add cameras or
        anything else to it. ``config``: the scene's own settings, ``robot`` among them."""
        from edwin_sim import scenes

        t = cls(name, config)
        L, so = t.L, t.robot == "so_101"
        t.seed = seed
        t.world = World(seed=seed, **scenes.world_options(name, config))
        gs = t.world.gs
        sc = t.world.scene
        # table and risers
        names = t.world.names
        e = sc.add_entity(gs.morphs.Plane(pos=(0.0, 0.0, -0.75)), surface=gs.surfaces.Default(color=L.LOOK["floor"]))
        names[e.idx] = "floor"
        size, at, turned = getattr(L, "TABLE_BOX", None) or ((L.TABLE_SIZE, L.TABLE_SIZE), (0, 0), {})
        e = sc.add_entity(gs.morphs.Box(size=(*size, L.TABLE_THICK), pos=(*at, -L.TABLE_THICK / 2),
                                        fixed=True, **turned), surface=gs.surfaces.Default(color=(0.86, 0.84, 0.80)))
        names[e.idx] = "table"
        # the floor plane sits under the table's underside
        for a in L.ARM_DIRS if so else ():
            rp, rs = L.riser_pose(a)
            e = sc.add_entity(gs.morphs.Box(size=rs, pos=tuple(rp), fixed=True),
                              surface=gs.surfaces.Default(color=riser_color(name, config, t.teams, a)))
            names[e.idx] = f"riser {a}"
        ents = {}
        for a in L.ARM_DIRS:
            bp, by = L.arm_base_pose(a)
            if so:
                file = (so101_camera.model_path(riser_color(name, config, t.teams, a)) if t.arm_camera
                        else so101.model_path())
                ents[a] = sc.add_entity(gs.morphs.MJCF(file=file, pos=tuple(bp),
                                                       euler=(0.0, 0.0, math.degrees(by))))
            else:       # the camera's collar carries the colour the SO-101's risers have
                from edwin_sim.gen3lite_arm import add_arm

                ents[a] = add_arm(gs, sc, bp, by, riser_color(name, config, t.teams, a))
            names[ents[a].idx] = f"arm {a}"
        table = three_arms.table_of(config) if t.three else None
        for k, (bp, by, _, _) in three_arms.still(table).items():        # the arm that is broken, on the table as it was built
            from edwin_sim.gen3lite_arm import add_arm

            looks = [p for p in t.players if three_arms.eye_of(p, table) == k]          # its camera's collar has its player's colour
            t.still[k] = add_arm(gs, sc, bp, by, riser_color(name, config, t.teams, looks[0]) if looks else (0.45, 0.45, 0.45))
            names[t.still[k].idx] = k
        if table:                                            # the plates they stand on
            for bp in [L.arm_base_pose(a)[0] for a in L.ARM_DIRS] + [v[0] for v in three_arms.still(table).values()]:
                e = sc.add_entity(gs.morphs.Cylinder(radius=0.05, height=float(bp[2]) - 0.001, pos=(bp[0], bp[1], bp[2] / 2), fixed=True,
                                                     collision=False), surface=gs.surfaces.Default(color=(0.08, 0.08, 0.09)))
                names[e.idx] = "a plate"
        n_before = len(sc.entities)
        # the game: places and pieces
        builder = getattr(scenes, "build_" + scenes.BUILDERS[name])
        builder(t, gs, sc, **config)
        for e in sc.entities[n_before:]:     # the game's fixed parts (rack, chocks, tiles' markers): one name
            names.setdefault(e.idx, "the " + t.name + " fixture")
        # cameras
        if cameras:
            # high and steep so arm 1's upright home body doesn't hide the board; arm 1 at the image's bottom edge
            t.cams["scene"] = sc.add_camera(res=scene_res, GUI=False, **L.VIEWS["scene"])
            t.cams["top"] = sc.add_camera(res=(960, 960), GUI=False, **L.VIEWS["top"])
            # the two fixed cameras of the real setup (D435i colour; poses in layout.py)
            for cn, c in L.SCENE_CAMERAS.items():
                t.cams[cn] = sc.add_camera(res=cam_res, pos=c["pos"], lookat=c["lookat"], fov=L.CAM_FOV_V, GUI=False,
                                           near=0.05, far=4.0)
        if before_build is not None:
            before_build(t, gs, sc)
        sc.build()
        for a, e in ents.items():
            bp, by = L.arm_base_pose(a)
            if not so:
                from edwin_sim.gen3lite_arm import Arm

                t.arms[a] = Arm(t, e, a)
                continue
            t.arms[a] = so101.Arm(t.world, e, a, bp, by, home=L.HOME_Q, camera=t.arm_camera)
            e.set_dofs_position(L.HOME_Q)
            e.control_dofs_position(L.HOME_Q)
        for k, e in t.still.items():
            from edwin_sim.gen3lite_arm import stand_still

            stand_still(e, three_arms.still(table)[k][2], three_arms.fingers(k, table))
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
            if self.robot != "so_101":
                arm.snap_home()
                continue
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
        if self.three and three_arms.table_of(self.config):       # the arms stand elsewhere: the layout says what they reach
            return
        path = so101_camera.reach_path(self.name) if self.arm_camera else reach_path(self.robot, self.name)
        if os.path.exists(path):
            d = json.load(open(path))
            self.reach = {(int(r["arm"]), r["place"]): bool(r["reachable"]) for r in d["rows"]}
            self.no_take = {(int(r["arm"]), r["place"]) for r in d["rows"] if r.get("take_back") is False}
            if self.three:
                self._reach_here(d["rows"])

    def _reach_here(self, rows):
        """The four-arm table's reach, for the places of this one: the same spot on the table is the same answer, whatever
        its name here. A spot that table doesn't have is left to the layout's radius."""
        at = {r["place"]: (r["x"], r["y"]) for r in rows}
        was = {k: three_arms.same_place(p.xy, at) for k, p in self.places.items()}
        arms = list(self.L.ARM_DIRS)
        self.reach, self.no_take = (
            {(a, k): self.reach[(a, w)] for k, w in was.items() for a in arms if (a, w) in self.reach},
            {(a, k) for k, w in was.items() for a in arms if (a, w) in self.no_take})

    # ------------------------------------------------------------------ players and arms
    def arm_of(self, player: int) -> int:
        """The arm that plays for ``player``: the same number, but for player 4 of a three-arm table (arm 2)."""
        return three_arms.arm_of(player) if self.three else player

    def eye_of(self, player: int) -> str | None:
        """The arm that never moves and takes this player's pictures, if there's one (``three_arms.eye_of``)."""
        return three_arms.eye_of(player, three_arms.table_of(self.config)) if self.three else None

    def who(self, player: int) -> str:
        """How a refusal names who asked: "arm 2", or "player 4" where players share an arm."""
        return f"{'player' if self.three else 'arm'} {player}"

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

    def solid(self, name, size, pos, yaw_deg=0.0):
        """Note a fixed box of the scene (the rack, a chock) for the planner; the builder adds it to Genesis itself."""
        if self.robot != "so_101":
            from edwin_sim.gen3lite import rotz
            from edwin_sim.gen3lite_plan import Solid

            self.solids[name] = Solid("box", tuple(size), np.asarray(pos, float), rotz(math.radians(yaw_deg)))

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
            arms.append({"id": a, "team": team, "home": [round(float(x), 3) for x in arm.home[:arm.n]],
                         "at_home": bool(np.max(np.abs(arm.q()[:arm.n] - arm.home[:arm.n])) < 0.05)})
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
        out = {"scene": self.name, "t_sim_s": round(self.world.t * self.world.dt, 2), "arms": arms,
               "pieces": pieces, "places": places}
        if self.three:       # who plays with which arm: for the script, never for an LLM
            out["players"] = [{"id": p, "arm": self.arm_of(p), "look": three_arms.look_of(p, three_arms.table_of(self.config)),
                               "team": next((k for k, v in self.teams.items() if p in v), None)} for p in self.players]
        return out

    # ------------------------------------------------------------------ the move call
    def can_reach(self, arm: int, place_id: str) -> bool:
        """Can this player's arm put a piece there? (``arm``: a player where players share an arm.)"""
        arm = self.arm_of(arm)
        if self.reach is not None and (arm, place_id) in self.reach:
            return self.reach[(arm, place_id)]
        return self.L.place_reach_ok(arm, self.places[place_id].xy)

    def can_take(self, arm: int, place_id: str) -> bool:
        """Can the arm pick a piece up there? As ``can_reach``, but for the few places it can only put one down (the SO-101
        with its camera, near a neighbour)."""
        return self.can_reach(arm, place_id) and (self.arm_of(arm), place_id) not in self.no_take

    def do_move(self, arm: int, piece: str, target: str) -> dict:
        """``arm``: who moves. On a three-arm table that is a player, 1 to 4, and what comes back and is logged has both:
        ``player``, and ``arm``, the one that moved."""
        if self.three:
            return self._player_moves(arm, piece, target)
        t0 = self.world.t
        gen3 = self.robot != "so_101" and arm in self.arms
        if gen3:
            self.arms[arm].start_path()
        res = self._do_move(arm, piece, target)
        res["sim_s"] = round((self.world.t - t0) * self.world.dt, 2)
        if gen3:
            self._keep_path(arm, piece, target, res)
        res["state_after"] = self.get_state()
        self.log.append({"arm": arm, "piece": piece, "to": target, "ok": res["ok"], "reason": res["reason"],
                         "error_m": res.get("error_m"), "sim_s": res["sim_s"]})
        return res

    def _player_moves(self, player: int, piece: str, target: str) -> dict:
        t0 = self.world.t
        arm = self.arm_of(player) if player in self.players else None
        if arm is not None:
            self.arms[arm].start_path()
        res = self._do_move(player, piece, target)
        res["sim_s"] = round((self.world.t - t0) * self.world.dt, 2)
        res.update(player=player, arm=arm)
        if arm is not None:
            self._keep_path(arm, piece, target, res, player)
        res["state_after"] = self.get_state()
        self.log.append({"player": player, "arm": arm, "piece": piece, "to": target, "ok": res["ok"],
                         "reason": res["reason"], "error_m": res.get("error_m"), "sim_s": res["sim_s"]})
        return res

    def _keep_path(self, arm, piece, target, res, player=None):
        """The move's joint path, for the real arm: ``self.path``, and a file in ``self.paths`` if that is set."""
        from edwin_sim import gen3lite as G

        a = self.arms[arm]
        if not a.path:
            self.path = None
            return
        t0 = a.path[0][0]
        span = G.GRIP_OPEN - G.GRIP_CLOSED
        self.path = {"robot": self.robot, "arm": arm, "piece": piece, "to": target, "joints": G.JOINTS,
                     "t_s": [round(t - t0, 3) for t, _, _ in a.path],
                     "q_rad": [[round(float(x), 5) for x in q] for _, q, _ in a.path],
                     "grip": [round((G.GRIP_OPEN - g) / span, 4) for _, _, g in a.path]}
        if player is not None:
            self.path["player"] = player
        q = np.array([q for _, q, _ in a.path])
        res["qd_max"] = np.round(np.max(np.abs(np.diff(q, axis=0)), axis=0) / self.world.dt, 3).tolist() if len(q) > 1 else []
        # what the joints did in the sim: the fastest each went, the farthest from 0, and how far off the path
        res["qd_seen"], res["reach_deg"] = np.round(a.qd_seen, 3).tolist(), np.round(a.reach_deg, 1).tolist()
        res["lag_rad"] = round(a.lag, 4)
        if self.paths:
            os.makedirs(self.paths, exist_ok=True)
            k = len(self.log) + 1
            with open(os.path.join(self.paths, f"{k:03d}_arm{arm}_{piece}_{target}.json"), "w") as f:
                json.dump(self.path, f)

    def _do_move(self, arm, piece, target):
        from edwin_sim import scenes

        if arm not in self.players:
            return {"ok": False, "reason": f"no {self.who(arm)}: {'players' if self.three else 'arms'} are 1 to 4",
                    "moved": False}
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
        return scenes.run_move(self, arm, piece, target)     # the scene asks which arm that is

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
            n = self.arms[a].n
            dq = np.abs(self.arms[a].q()[:n] - q0[:n])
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
