"""What each arm's own camera sees, as a picture and as text, and the view from straight above.

    from edwin_sim.armview import Views
    v = Views()
    t = Table.build("tictactoe", before_build=v.before_build)      # or api.load(...): the cameras go in with the scene
    v.look(2)                          # arm 2 goes to its look pose, takes its picture and comes back
    v.get_view(2, "own_text")          # own_picture | own_text | world_picture | world_text

An arm's camera is an Intel RealSense D435i's colour camera (69 x 42 deg, 1920 x 1080) held by the collar on its
gripper: ``gen3lite_camera.json`` says where. The look pose is the same joint angles for the four arms: it changes from
game to game, never from arm to arm. An arm looks with its fingers wide open: the camera is right beside them, and
closed they would hide about a third of a board. The world camera hangs straight above the table, arm 1 at the
picture's bottom.

What a picture shows is read from the picture, never from the known positions (rules fixed before the first run):
- **a piece is seen** when at least 30 % of its outline shows in the segmentation picture, and at least 200 pixels
  (its outline: the piece alone, as if nothing hid it and the picture had no edge);
- **an empty place is seen** when at least half of the patch a piece would stand on shows (25 points: in the picture,
  with nothing nearer to the camera in the depth picture). A place with a piece on it is seen when that piece is;
- **a Connect Four column is seen** when every one of its cells is, on the side of the rack the camera is on, and with
  them every disc in it. See-through walls count as see-through.

**Three arms, four players** (``arms: 3``, ``three_arms.py``): every ``arm`` below is then a player, 1 to 4. ``look(2)`` turns
arm 2 to its right and ``look(4)`` turns the same arm to its left; each picture is its player's own. Where the broken arm looks for player 4
(``table: square_eye``), nobody moves for ``look(4)``: its camera takes the picture, which is then cut around the board (``eyecut.py``).

Nothing here goes to an LLM by itself.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from edwin_sim import three_arms
from edwin_sim.gen3lite_camera import camera_on_gripper

FOV_H, FOV_V, RES = 69.0, 42.0, (1920, 1080)
WORLD_UP, WORLD_RES = 1.80, (1600, 1600)         # m above the table, px
KINDS = ("own_picture", "own_text", "world_picture", "world_text")
PIECE_SHARE, PIECE_PX, PLACE_SHARE = 0.30, 200, 0.50
FACE_SHARE = 0.50                                # a Jenga block is seen when at least this much of one of its faces shows
DEPTH_TOL = 0.004                                # m
CLEAR = 0.99                                     # alpha under this: see-through
EYE_STEPS = 120                                  # steps of 10 ms: how long the picture of an arm that only looks is given
OPEN_EVERY, CLOSE_STEPS = 5, 60                  # steps of 10 ms: how often the way is tested, how long closing may take

# Where the camera sits on each robot: the gripper's link, and the turn from the camera file's axes (z toward the
# fingertips, y along the fingers' opening, x out of a broad side) to that link's own.
# The SO-101's real camera and bracket are in so101_camera.py (S14). Its mount and look pose HERE are still MADE UP.
MOUNTS = {
    "gen3_lite": ("gripper_base_link", np.eye(3)),
    "so_101": ("gripper", np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])),
}
# {robot: {scene or "*": [joint angles]}}; LOOK_POSES in the environment: another such file, to try poses out
LOOK_FILE = os.environ.get("LOOK_POSES") or os.path.join(os.path.dirname(__file__), "look_poses.json")


# ====================================================================== geometry
def rigid(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def quat_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def to_pixels(T, pts, res=RES, fov_v=FOV_V):
    """(column, row) and depth of world points for a camera at ``T`` (x right, y up, looking along -z)."""
    c = (np.asarray(pts, float) - T[:3, 3]) @ T[:3, :3]
    z = -c[..., 2]
    f = res[1] / 2 / math.tan(math.radians(fov_v / 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([res[0] / 2 + f * c[..., 0] / z, res[1] / 2 - f * c[..., 1] / z], -1), z


def hull_area(p):
    """The area inside the outline of 2D points."""
    p = sorted(map(tuple, np.asarray(p, float)))

    def half(points):
        out = []
        for q in points:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (q[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(q)
        return out[:-1]

    h = np.array(half(p) + half(p[::-1]))
    x, y = h[:, 0], h[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def body_points(piece):
    """Points whose outline is the piece's: a box's corners, a disc's two rims."""
    pos, q = piece.pose()
    if piece.kind == "disc":
        r, h = piece.size[0] / 2, piece.size[1] / 2
        a = np.linspace(0, 2 * math.pi, 32, endpoint=False)
        local = np.concatenate([np.c_[r * np.cos(a), r * np.sin(a), np.full(32, s * h)] for s in (-1, 1)])
    else:
        x, y, z = (s / 2 for s in piece.size)
        local = np.array([[a * x, b * y, c * z] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    return local @ quat_mat(q).T + pos


def block_faces(piece, n=9) -> dict:
    """{face of a Jenga block: points on it (n * n, 3)}: its two ends (along its own x), its two sides, its top."""
    pos, q = piece.pose()
    R, (x, y, z) = quat_mat(q), (v / 2 for v in piece.size)
    s = np.linspace(-0.95, 0.95, n)
    a, b = (v.ravel() for v in np.meshgrid(s, s, indexing="ij"))
    one = np.ones(n * n)
    local = {"end+": np.c_[one * x, a * y, b * z], "end-": np.c_[-one * x, a * y, b * z],
             "side+": np.c_[a * x, one * y, b * z], "side-": np.c_[a * x, -one * y, b * z], "top": np.c_[a * x, b * y, one * z]}
    return {k: v @ R.T + pos for k, v in local.items()}


# ====================================================================== Jenga's blocks, drawn apart
TONES, SIDE, EDGE, EDGE_W = (0.86, 0.93, 1.0, 1.07), 0.72, 0.55, 0.0007


def paint_blocks(t):
    """Before the build: each Jenga block gets its own tone of wood, darker long sides and a thin dark edge. In one flat
    colour the tower's side was a single slab: no block, no hole to tell apart. Only the drawing changes (the visual
    meshes), no size, no contact."""
    import random

    for pid, p in t.pieces.items():
        if p.kind == "block":
            wood = np.array(t.L.COLORS[p.color]) * random.Random(f"wood {pid}").choice(TONES)
            for g in p.ent.vgeoms:
                g.vmesh._mesh = drawn_block(p.size, wood)


def drawn_block(size, rgb):
    """A box's six faces as a mesh with a colour per corner: the face, and a dark line along its border."""
    import trimesh

    pts, tri, col = [], [], []

    def quad(c, shade):
        k = len(pts)
        pts.extend(c)
        tri.extend([(k, k + 1, k + 2), (k, k + 2, k + 3)])
        col.extend([[*np.clip(rgb * shade, 0, 1), 1.0]] * 4)

    h = np.asarray(size, float) / 2
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        for s in (-1, 1):
            def at(a, b):
                p = np.zeros(3)
                p[ax], p[u], p[v] = s * h[ax], a, b
                return p

            turn = [(-1, -1), (1, -1), (1, 1), (-1, 1)][::s]                      # so that every face looks outward
            out = [at(a * h[u], b * h[v]) for a, b in turn]
            inn = [at(a * (h[u] - EDGE_W), b * (h[v] - EDGE_W)) for a, b in turn]
            quad(inn, SIDE if ax == 1 else 1.0)
            for i in range(4):
                j = (i + 1) % 4
                quad([out[i], out[j], inn[j], inn[i]], EDGE)
    m = trimesh.Trimesh(np.array(pts), np.array(tri), process=False)
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=(255 * np.array(col)).astype(np.uint8))
    return m


# ====================================================================== the table's places
def where(t) -> dict:
    """{movable piece: its place, or None}, a column's discs from the bottom up. (``get_state`` gives no place for a
    disc in the rack.)"""
    from edwin_sim import scenes

    out, racked = {}, []
    for pid, p in t.pieces.items():
        if not p.movable:
            continue
        if p.kind == "disc" and scenes.disc_in_rack(t, pid):
            pos = p.pose()[0]
            cols = [pl for pl in t.places.values() if pl.kind == "column"]
            racked.append((float(pos[2]), pid, min(cols, key=lambda c: float(np.linalg.norm(c.xy - pos[:2]))).id))
        else:
            out[pid] = t.piece_place(pid)
    for _, pid, col in sorted(racked):
        out[pid] = col
    return out


def footprint(t, place, n=5):
    """Points of the patch a piece would stand on (n * n, 3)."""
    size = next((p.size for p in t.pieces.values() if p.movable), (0.02, 0.02, 0.02))
    disc = place.extra.get("disc")
    a, b = ((size[1], size[0]) if place.extra.get("axis_x") else (size[0], size[1])) if disc else (size[0], size[1])
    s = np.linspace(-0.45, 0.45, n)
    x, y = np.meshgrid(s * (a if not disc else min(a, b)), s * (b if not disc else min(a, b)), indexing="ij")
    return np.c_[x.ravel() + place.xy[0], y.ravel() + place.xy[1], np.full(n * n, place.z)]


def rack_cells(t, eye, n=5):
    """{column: points (rows, n * n, 3)} on the face of the rack turned to ``eye``."""
    g = t.config["c4"]
    a = math.radians(g["angle_deg"])
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    side = 1.0 if float(np.dot(np.asarray(eye)[:2], v)) > 0 else -1.0
    out = {}
    s = np.linspace(-0.45, 0.45, n)
    for pl in t.places.values():
        if pl.kind != "column":
            continue
        rows = []
        for r in range(g["rows"]):
            x, z = np.meshgrid(s * g["cell_w"], g["base_h"] + (r + 0.5 + s) * g["disc_d"], indexing="ij")
            xy = pl.xy + v * side * (g["gap"] / 2 + g["wall_t"])
            rows.append(np.c_[xy[0] + x.ravel() * u[0], xy[1] + x.ravel() * u[1], z.ravel()])
        out[pl.id] = np.array(rows)
    return out


def disc_in_cell(t, place, k):
    """The outline points of a disc in row ``k`` (0 = bottom) of a column of the rack."""
    g = t.config["c4"]
    a = math.radians(g["angle_deg"])
    u, v = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
    w = np.linspace(0, 2 * math.pi, 32, endpoint=False)[:, None]
    mid, r = np.r_[t.places[place].xy, g["base_h"] + (k + 0.5) * g["disc_d"]], g["disc_d"] / 2
    ring = mid + r * (np.cos(w) * u + np.sin(w) * np.array([0.0, 0.0, 1.0]))
    return np.concatenate([ring + s * g["disc_t"] / 2 * v for s in (-1, 1)])


# ====================================================================== the cameras
class Look:
    """One picture and what it shows. ``T``, ``fov``: where the camera was and its field of view (deg), for the picture as it is here."""

    def __init__(self, arm, rgb, T, pieces, places, seconds, fov=FOV_V):
        self.arm, self.rgb, self.T, self.seconds, self.fov = arm, rgb, T, seconds, fov
        self.whole = None                                # an arm that only looks: its camera's whole picture, before it's cut
        self.pieces, self.places = pieces, places        # {id: the share of it that shows}
        self.seen = {k for k, v in {**pieces, **places}.items() if v[1]}
        self.faces = {}                                  # Jenga: {block: {face: the share of it that shows}}

    def report(self) -> dict:
        """What isn't seen, and how much of it shows."""
        return {"arm": self.arm, "seconds": self.seconds, "seen": sorted(self.seen),
                "not_seen": {k: round(v[0], 2) for k, v in {**self.pieces, **self.places}.items() if not v[1]}}


class Views:
    def __init__(self, res=RES, world_res=WORLD_RES, look_file: str = LOOK_FILE):
        self.res, self.world_res = tuple(res), tuple(world_res)
        with open(look_file) as f:
            self.poses = json.load(f)
        self.t = None
        self._last: dict = {}                            # arm -> (the table's step count, its Look)

    def before_build(self, t, gs, scene):
        """Adds the two cameras: one that goes from gripper to gripper, one straight above."""
        self.t = t
        t.cams["own"] = scene.add_camera(res=self.res, pos=(0, 0, 1), lookat=(0, 0, 0), up=(0, 1, 0), fov=FOV_V,
                                         GUI=False, near=0.02, far=6.0)
        half = 1.12 * table_size(t) / 2
        t.cams["world"] = scene.add_camera(res=self.world_res, pos=(0.0, 0.0, WORLD_UP), lookat=(0.0, 0.0, 0.0),
                                           up=(0.0, 1.0, 0.0), fov=2 * math.degrees(math.atan(half / WORLD_UP)),
                                           GUI=False, near=0.1, far=6.0)
        t.views = self
        paint_blocks(t)

    @property
    def robot(self):
        return getattr(self.t, "robot", "so_101")

    # ------------------------------------------------------------------ where the camera is
    def camera_pose(self, arm: int):
        """(4, 4): the arm's camera now, from its gripper's pose in the sim."""
        link, turn = MOUNTS[self.robot]
        eye = self.t.eye_of(arm)
        ln = (self.t.still[eye] if eye else self._arm(arm).ent).get_link(link)
        num = lambda v: v.cpu().numpy().reshape(-1).astype(float)
        return rigid(quat_mat(num(ln.get_quat())), num(ln.get_pos())) @ rigid(turn, np.zeros(3)) @ camera_on_gripper()["T"]

    def _arm(self, arm: int):
        """The sim's arm that looks for ``arm`` (a player, where players share one)."""
        return self.t.arms[self.t.arm_of(arm)]

    def look_q(self, arm: int) -> np.ndarray:
        """The look pose's joints, the gripper as it is now."""
        if self.t.eye_of(arm):
            raise KeyError(f"nobody goes to look for player {arm}: the camera of {self.t.eye_of(arm)} does")
        p = self.poses.get(self.robot, {})
        q = p.get(self.t.name, p.get("*"))
        if isinstance(q, dict):
            q = q.get(str(arm), q.get("*"))
        table = three_arms.table_of(self.t.config) if self.t.three else None
        side = three_arms.look_name(arm, table) if self.t.three else None
        if side:
            q = three_arms.look_q(self.t.name, side, table)
        if q is None:
            raise KeyError(f"no look pose for {self.robot} in {self.t.name} arm {arm} ({LOOK_FILE})")
        out = np.asarray(self._arm(arm).target, float).copy()
        out[: len(q)] = q
        return out

    def _ways(self, arm: int, q):
        """The Gen3 lite's way to its look pose and back, timed inside Kinova's limits, around the pieces and the other
        arms: (there, back, the step at which the fingers open)."""
        from edwin_sim.moves_gen3 import around

        a, pl = self._arm(arm), self._arm(arm).planner
        pl.hold(None)
        pl.set_pieces(around(self.t, None))
        trip, why = look_trip(pl, a.home, q)
        if trip is None:
            raise RuntimeError(f"{self.t.who(arm)} can't get to its look pose and back: {why}")
        return trip

    # ------------------------------------------------------------------ the picture
    def look(self, arm: int, drive: bool = True, on_shot=None) -> Look:
        """The arm goes to its look pose, takes its picture and comes back home. ``drive=False``: the picture only, the
        arm put there and back without moving (for checks: no time passes on the table). ``on_shot(look)``: called at
        the moment of the picture."""
        from edwin_sim.gen3lite import GRIP_CLOSED, GRIP_OPEN, tip_angle

        if self.t.eye_of(arm):                           # nobody moves
            t0 = self.t.world.t
            if drive:
                self.t.world.step(EYE_STEPS)
            shot = self._shoot(arm)
            if on_shot:
                on_shot(shot)
            shot.seconds = round((self.t.world.t - t0) * self.t.world.dt, 2)
            self._last[arm] = (self._stamp(), shot)
            return shot
        a = self._arm(arm)
        q, t0 = self.look_q(arm), self.t.world.t
        if drive and self.robot != "so_101":
            there, back, open_at = self._ways(arm, q)
            for tr, shoot in ((there, True), (back, False)):
                if shoot:
                    ok, why = self._run_opening(a, tr, open_at)
                else:
                    a.grip(GRIP_CLOSED, wait=False)
                    ok, why = a.run(tr)
                if not ok:
                    raise RuntimeError(f"{self.t.who(arm)} on its way {'to' if shoot else 'back from'} its look pose: {why}")
                if shoot:
                    shot = self._shoot(arm)
                    if on_shot:
                        on_shot(shot)
        elif drive:
            hit = a.hits(q)
            if hit:
                raise RuntimeError(f"arm {arm}'s look pose touches {', '.join(hit)}")
            a.leave_home(q)
            shot = self._shoot(arm)
            if on_shot:
                on_shot(shot)
            a.go_home()
        else:
            was = a.ent.get_dofs_position().cpu().numpy().copy()
            put = was.copy()
            put[a.ja if self.robot != "so_101" else slice(len(q))] = q
            if self.robot != "so_101":
                put[a.jf] = [GRIP_OPEN, -GRIP_OPEN, tip_angle(GRIP_OPEN), tip_angle(GRIP_OPEN)]
            a.ent.set_dofs_position(put)
            shot = self._shoot(arm)
            a.ent.set_dofs_position(was)
        shot.seconds = round((self.t.world.t - t0) * self.t.world.dt, 2)
        self._last[arm] = (self._stamp(), shot)
        return shot

    def _run_opening(self, a, tr, open_at: int):
        """The arm plays ``tr`` and opens its fingers from step ``open_at`` on, while it moves. They are wide open when
        this returns: (ok, why)."""
        from edwin_sim.gen3lite import GRIP_OPEN

        rec, n = self.t.world.recorders, [0]

        def fingers(_):
            n[0] += 1
            if n[0] == max(1, open_at):
                a.grip(GRIP_OPEN, wait=False)

        rec.append(fingers)
        try:
            ok, why = a.run(tr)
        finally:
            rec.remove(fingers)
        for _ in range(100):
            if not ok or a.grip_angle() > GRIP_OPEN - 0.03:
                return ok, why
            self.t.world.step()
        return False, f"its fingers stopped at {a.grip_angle():.2f} of {GRIP_OPEN}"

    def _stamp(self):
        return self.t.world.t, tuple(np.round(np.concatenate([p.pose()[0] for p in self.t.pieces.values()]), 4))

    def _shoot(self, arm: int) -> Look:
        T = self.camera_pose(arm)
        if T[2, 1] < 0:                                  # held upside down: the picture is turned the right way up
            T = T @ np.diag([-1.0, -1.0, 1.0, 1.0])
        cam = self.t.cams["own"]
        cam.set_pose(transform=T)
        rgb, depth, ids = self._render(cam)
        pieces, places = self.shows(T, depth, ids)
        look = Look(arm, rgb, T, pieces, places, 0.0)
        if self.t.eye_of(arm):                           # what it shows was read off the whole picture: the cut keeps the board and its own pieces
            from edwin_sim.eyecut import cut

            look.whole = rgb
            look.rgb, look.T, look.fov = cut(rgb, T, FOV_V, self.t, arm)
        look.faces = {pid: self.faces_shown(p, T, depth, ids) for pid, p in self.t.pieces.items() if p.kind == "block"}
        return look

    def _render(self, cam):
        """(picture, depth, entity ids) with the see-through things left out of the ids."""
        ctx = self.t.world.scene.visualizer._context
        rgb, depth, _, _ = cam.render(rgb=True, depth=True, force_render=True)
        glass = {n: ctx.seg_node_map.pop(n) for n in self._glass(ctx) if n in ctx.seg_node_map}
        try:
            _, _, seg, _ = cam.render(rgb=False, segmentation=True, force_render=True)
        finally:
            ctx.seg_node_map.update(glass)
        seg = _np(seg)
        ent = np.full(int(seg.max()) + 1, -1)
        for k, key in ctx.seg_idxc_map.items():
            if 0 < k < len(ent):
                ent[k] = key[0] if isinstance(key, tuple) else key
        return np.ascontiguousarray(_np(rgb)[..., :3]).astype(np.uint8), _np(depth), ent[seg]

    def _glass(self, ctx):
        """The drawing nodes of see-through things."""
        if getattr(self, "_glass_nodes", None) is None:
            self._glass_nodes = [n for n in ctx.seg_node_map
                                 if n.mesh is not None and any(_alpha(p) < CLEAR for p in n.mesh.primitives)]
        return self._glass_nodes

    # ------------------------------------------------------------------ what it shows
    def faces_shown(self, piece, T, depth, ids, fov_v=FOV_V) -> dict:
        """{face of a block: the share of its points that are this block in the picture}."""
        res, out = (ids.shape[1], ids.shape[0]), {}
        for face, pts in block_faces(piece).items():
            uv, z = to_pixels(T, pts, res, fov_v)
            c, r = np.floor(uv[:, 0]), np.floor(uv[:, 1])
            ok = (z > 0.03) & (c >= 0) & (c < res[0]) & (r >= 0) & (r < res[1])
            ci, ri = c[ok].astype(int), r[ok].astype(int)
            ok[ok] = (ids[ri, ci] == piece.ent.idx) & (np.abs(depth[ri, ci] - z[ok]) < DEPTH_TOL)
            out[face] = float(ok.mean())
        return out

    def shows(self, T, depth, ids, fov_v=FOV_V):
        """({piece: (share, seen)}, {place: (share, seen)}) for one camera's depth and entity pictures."""
        t, res = self.t, (ids.shape[1], ids.shape[0])
        px = np.bincount(ids[ids >= 0].ravel(), minlength=1)
        min_px = PIECE_PX * (res[1] / RES[1]) ** 2
        pieces = {}
        for pid, p in t.pieces.items():
            uv, z = to_pixels(T, body_points(p), res, fov_v)
            whole = hull_area(uv) if np.all(z > 0.03) else math.inf
            n = int(px[p.ent.idx]) if p.ent.idx < len(px) else 0
            if p.kind == "block":                         # in a tower it only ever shows one end
                best = max(self.faces_shown(p, T, depth, ids, fov_v).values())
                pieces[pid] = (best, n >= min_px and best >= FACE_SHARE)
                continue
            pieces[pid] = (n / max(whole, 1.0), n >= min_px and n >= PIECE_SHARE * whole)

        def free(pts):
            """The share of points with nothing in front of them, inside the picture."""
            uv, z = to_pixels(T, pts, res, fov_v)
            c, r = np.floor(uv[:, 0]), np.floor(uv[:, 1])
            ok = (z > 0.03) & (c >= 0) & (c < res[0]) & (r >= 0) & (r < res[1])
            ok[ok] = depth[r[ok].astype(int), c[ok].astype(int)] > z[ok] - DEPTH_TOL
            return float(ok.mean())

        on = {pl: pid for pid, pl in where(t).items() if pl is not None}
        on.update({p.id[len("tile_"):]: p.id for p in t.pieces.values() if not p.movable and p.id.startswith("tile_")})
        places = {}
        cells = rack_cells(t, T[:3, 3]) if any(pl.kind == "column" for pl in t.places.values()) else {}
        discs: dict = {}
        for pid, pl in where(t).items():
            if pl in cells:
                discs.setdefault(pl, []).append(pid)
        for i, pl in t.places.items():
            if pl.kind == "column":
                s = min(free(c) for c in cells[i])
                places[i] = (s, s >= PLACE_SHARE and all(pieces[d][1] for d in discs.get(i, [])))
            elif pl.kind in ("top", "out"):
                continue
            elif i in on:
                places[i] = pieces[on[i]]
            else:
                s = free(footprint(t, pl))
                places[i] = (s, s >= PLACE_SHARE)
        return pieces, places

    # ------------------------------------------------------------------ the four views
    def world_picture(self) -> np.ndarray:
        return self._render(self.t.cams["world"])[0]

    def world_look(self) -> Look:
        """The view from above with what it shows, by the same rules."""
        T = np.eye(4)
        T[2, 3] = WORLD_UP
        rgb, depth, ids = self._render(self.t.cams["world"])
        pieces, places = self.shows(T, depth, ids, fov_v=float(self.t.cams["world"].fov))
        return Look(None, rgb, T, pieces, places, 0.0, float(self.t.cams["world"].fov))

    def get_view(self, arm: int, kind: str, drive: bool = True) -> dict:
        """One arm's view: {"arm", "kind", and "picture" (rows, columns, 3) or "text"}. An own view makes the arm look,
        unless its last picture is of the table as it stands now."""
        if kind not in KINDS:
            raise ValueError(f"no view {kind}: {', '.join(KINDS)}")
        out = {"arm": arm, "kind": kind}
        if kind == "world_picture":
            return dict(out, picture=self.world_picture())
        if kind == "world_text":
            state, at = self.t.get_state(), where(self.t)
            for p in state["pieces"]:                       # get_state gives no place for a disc in the rack
                p["on"] = p["on"] or at.get(p["id"])
            if getattr(self.t, "three", False):              # who shares an arm stays out of what an LLM reads
                state["players"] = [{"id": p["id"], "team": p["team"]} for p in state["players"]]
                del state["arms"]
            return dict(out, text=json.dumps(state))
        stamp, last = self._last.get(arm, (None, None))
        if stamp != self._stamp():
            last = self.look(arm, drive)
        if kind == "own_picture":
            return dict(out, picture=last.rgb)
        return dict(out, text=self.own_text(last))

    def own_text(self, look: Look) -> str:
        """What the picture shows, in the arm's own words (``edwin_game.seats``), and which supply slots it doesn't show."""
        from edwin_game.seats import describe

        text = describe(self.t.name, look.arm, where(self.t), self.t.config, visible=look.seen,
                        words={"supply_none": "no piece in view"})
        return "\n".join([text] + unseen_slots(self.t, look.arm, look.seen))


def look_trip(pl, home, q):
    """((there, back, open_at), why not): from home to a look pose and back, timed, and the step of ``there`` at which the
    fingers open. An arm leaves home with them closed (open, one would touch its own upper arm), opens them on the way,
    as soon as nothing is near any more, and closes them as it leaves. ``pl``: the arm's planner, its pieces set."""
    from edwin_sim.gen3lite import GRIP_CLOSED, GRIP_OPEN

    opening = np.linspace(GRIP_CLOSED, GRIP_OPEN, 5)[1:]
    tight = lambda v: next((h for h in (pl.hits(v, g) for g in opening) if h), None)
    hit = tight(q)
    if hit:
        return None, "the fingers can't open there: " + "; ".join(hit)
    path, why = pl.connect(home, q, GRIP_CLOSED)
    if path is None:
        return None, why
    out = []
    for p in (path, path[::-1]):
        tr, why = pl.timed([p], GRIP_CLOSED)
        if tr is None:
            return None, why
        out.append(tr)
    there, back = out
    k = len(there.q) - 1
    while k >= OPEN_EVERY and not tight(there.q[k - OPEN_EVERY]):
        k -= OPEN_EVERY
    hit = next((h for h in map(tight, back.q[:CLOSE_STEPS:OPEN_EVERY]) if h), None)
    if hit:
        return None, "no room to close the fingers: " + "; ".join(hit)
    return (there, back, k), ""


def slots_of(t, arm: int) -> dict:
    """{arm: its supply slots}, counted as ``arm`` counts them (``edwin_game.seats``)."""
    from edwin_game.seats import book

    return book(t.name, arm, t.config, {}).slots


def unseen_slots(t, arm: int, seen) -> list:
    """The line of ``own_text`` on the supply slots out of view: without it, a piece out of view reads as no piece."""
    from edwin_game.seats import who

    out = []
    for a, slots in slots_of(t, arm).items():
        k = [i + 1 for i, s in enumerate(slots) if s not in seen]
        if k:
            whose = "your own supply" if a == arm else f"the supply of {who(arm, a)}"
            out.append(f"all of {whose}" if len(k) == len(slots) else
                       f"slot{'s' if len(k) > 1 else ''} {', '.join(map(str, k))} of {whose}")
    return ["Not in your view: " + "; ".join(out) + "."] if out else []


def table_size(t) -> float:
    return float(t.L.TABLE_SIZE)


def _np(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def _alpha(primitive) -> float:
    """How solid a drawn thing is: 1 solid, 0 invisible."""
    c = getattr(primitive.material, "baseColorFactor", None)
    a = 1.0 if c is None or len(c) < 4 else float(c[3])
    v = getattr(primitive, "color_0", None)
    if v is not None and np.ndim(v) == 2 and np.shape(v)[1] == 4:
        v = np.asarray(v, float)
        a = min(a, float(v[:, 3].mean()) / (255.0 if v.max() > 1.0 else 1.0))
    return a
