"""The board read back from a picture's colours alone, from where one arm sits. No LLM, and nothing from the simulator:
the picture, the game's sizes, and where that arm's camera has to be when it looks.

    read(path, scene, config, arm, kind) -> {place: [colours, a column's from the bottom up]}

Two uses: the check that every picture shows its own game, turn and seat (``picturecheck.py``), and a free agent that
decides from its picture (``agents/seer.py``). The camera's place is worked out from the look pose's joint angles, the
collar's file and the arm's own base, so a picture taken from another seat is read as a wrong board.

How a place is read: the outline, in the picture, of the top of the cube that would stand there (it leans over no
neighbour); in the rack, of the upper part of the disc's face turned to the camera (through the lower part of an empty
cell the rim of the disc below shows). ``FULL`` of it in one colour is a piece.
From straight above, a column of the rack only shows its top disc: ``read`` gives that one alone.
"""

from __future__ import annotations

import functools
import json
import math

import numpy as np

from edwin_game import players

# The share of the outline in one colour that makes a piece. Set on practice boards (seeds 5000+, never used by the
# checks): a piece always covered 100 % of it; an empty place 0 % on the grids, 63 % at most in the rack (20 boards,
# seeds 5000-5019, after S5c's Connect Four fix).
FULL = {"grid": 0.6, "rack": 0.85}
CUBE_IN, DISC_IN = 0.8, 0.7     # the outline's own size against the piece's: its edges are left out
NEAR = 0.12, 12.0           # m, degrees: a real arm's camera this near its place in the sim is that seat's
FACE_FROM = 0.45            # a disc's face is looked at from this share of its radius above its middle


@functools.lru_cache(maxsize=None)
def _look_in_base(robot: str, scene: str, arm: int = 1) -> tuple:
    """The camera's pose in the base frame of an arm that looks."""
    from edwin_sim.armview import LOOK_FILE
    from edwin_sim.gen3lite import IK
    from edwin_sim.gen3lite_camera import camera_on_gripper

    if robot != "gen3_lite":
        raise ValueError(f"{robot} has no camera on its hand")
    with open(LOOK_FILE) as f:
        poses = json.load(f)[robot]
    q = poses.get(scene) or poses["*"]
    if isinstance(q, dict):
        q = q.get(str(arm)) or q["*"]
    p, R = IK().fk(np.asarray(q, float))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return tuple(map(tuple, T @ camera_on_gripper()["T"]))


@functools.lru_cache(maxsize=None)
def _shared_look_in_base(scene: str, side: str, table: str | None = None) -> tuple:
    from edwin_sim import three_arms
    from edwin_sim.gen3lite import IK
    from edwin_sim.gen3lite_camera import camera_on_gripper

    p, R = IK().fk(three_arms.look_q(scene, side, table))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return tuple(map(tuple, T @ camera_on_gripper()["T"]))


def camera(t, scene: str, arm: int, kind: str) -> tuple:
    """(pose (4, 4), vertical field of view in degrees) of the camera behind a picture."""
    from edwin_sim import armview as V

    if kind == "world_picture":
        T = np.eye(4)
        T[2, 3] = V.WORLD_UP
        return T, 2 * math.degrees(math.atan(1.12 * V.table_size(t) / 2 / V.WORLD_UP))
    from edwin_sim import three_arms

    table = three_arms.table_of(t.config)
    side = three_arms.look_name(arm, table) if players.shared(t.config) and not players.eye_of(arm, t.config) else None        # arms: 3: the shared arm, turned for this player
    if players.eye_of(arm, t.config):                # an arm that stands there and only looks: its picture is cut around the board
        from edwin_sim import eyecut

        return eyecut.view(eyecut.standing(t, arm), eyecut.must_see(t, arm), eyecut.corners(t), eyecut.share_wanted(t))
    pos, yaw = t.L.arm_base_pose(players.arm_of(arm, t.config))
    B = np.eye(4)
    B[:2, :2], B[:3, 3] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]], pos
    try:
        base_T = _shared_look_in_base(scene, side, table) if side else _look_in_base(t.robot, scene, arm)
    except TypeError:
        base_T = _look_in_base(t.robot, scene)
    T = B @ np.array(base_T)
    if T[2, 1] < 0:                                  # held upside down: armview._shoot turns the picture right way up
        T = T @ np.diag([-1.0, -1.0, 1.0, 1.0])
    return T, V.FOV_V


def _where_it_was(path: str, T: np.ndarray, fov: float) -> tuple[np.ndarray, float]:
    """A real arm doesn't stand quite where the sim has it: its picture comes with where its camera was, by its joints and its marks
    (``<picture>.json``), and with its field of view if it was cut. Taken only near the place this seat looks from: another seat's picture still reads as a wrong board."""
    try:
        with open(path + ".json") as f:
            d = json.load(f)
        at = np.array(d["camera_at"], float)
    except (OSError, ValueError, KeyError):
        return T, fov
    if at[2, 1] < 0:
        at = at @ np.diag([-1.0, -1.0, 1.0, 1.0])
    turn = math.degrees(math.acos(float(np.clip((np.trace(at[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1))))
    return (at, float(d.get("fov_deg", fov))) if np.linalg.norm(at[:3, 3] - T[:3, 3]) < NEAR[0] and turn < NEAR[1] else (T, fov)


def outlines(t, eye, above: bool) -> dict:
    """{(place, level): the points (n, 3) whose outline is looked at}."""
    out = {}
    cube = next((p.size for p in t.pieces.values() if p.movable and p.kind == "cube"), None)
    for i, pl in t.places.items():
        if pl.kind in ("spot", "cell"):
            a, b, z = CUBE_IN * cube[0] / 2, CUBE_IN * cube[1] / 2, pl.z + cube[2]
            out[i, 0] = np.array([[pl.xy[0] + x * a, pl.xy[1] + y * b, z] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        elif pl.kind == "column":
            g = t.config["c4"]
            a = math.radians(g["angle_deg"])
            u, v = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
            side = 1.0 if float(np.dot(eye, v)) > 0 else -1.0
            for k in range(g["rows"]):
                if above:                                   # the disc's rim, a strip across its thickness
                    top = np.r_[pl.xy, g["base_h"] + (k + 1) * g["disc_d"]]
                    out[i, k] = np.array([top + x * 0.3 * g["disc_d"] * u + y * 0.35 * g["disc_t"] * v
                                          for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                    continue
                low = math.asin(FACE_FROM / DISC_IN)
                w = np.linspace(low, math.pi - low, 16)[:, None]
                mid = np.r_[pl.xy, g["base_h"] + (k + 0.5) * g["disc_d"]] + side * g["disc_t"] / 2 * v
                out[i, k] = mid + DISC_IN * g["disc_d"] / 2 * (np.cos(w) * u + np.sin(w) * np.array([0.0, 0.0, 1.0]))
    return out


def shares(rgb, uv, colours) -> dict:
    """{colour: the share of the outline ``uv`` (n, 2) it covers}; what falls off the picture counts as nothing."""
    from PIL import Image, ImageDraw

    from edwin_sim.viewcheck import hue_masks

    lo, hi = np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int) + 1
    a, b = np.maximum(lo, 0), np.minimum(hi, (rgb.shape[1], rgb.shape[0]))
    im = Image.new("L", tuple(int(x) for x in hi - lo))
    ImageDraw.Draw(im).polygon([tuple(p) for p in (uv - lo).tolist()], fill=1)
    inside = np.asarray(im)
    whole = max(1, int(inside.sum()))
    if (b <= a).any():
        return dict.fromkeys(colours, 0.0)
    inside = inside[a[1] - lo[1]:b[1] - lo[1], a[0] - lo[0]:b[0] - lo[0]] > 0
    hue = hue_masks(rgb[a[1]:b[1], a[0]:b[0]])
    return {c: float((hue[c] & inside).sum()) / whole for c in colours}


def read(picture, scene: str, config: dict, arm: int, kind: str, detail: dict | None = None) -> dict:
    """``picture``: a file or its pixels. ``detail``: filled with each outline's shares."""
    from edwin_game.board import stand_in
    from edwin_sim.armview import to_pixels

    t = stand_in(scene, config)
    T, fov = camera(t, scene, arm, kind)
    if isinstance(picture, str):
        from PIL import Image

        T, fov = _where_it_was(picture, T, fov)
        with Image.open(picture) as im:
            picture = np.asarray(im.convert("RGB"))
    colours = sorted({p.color for p in t.pieces.values() if p.movable})
    got: dict = {}
    for (place, k), pts in outlines(t, T[:3, 3], kind == "world_picture").items():
        uv, _ = to_pixels(T, pts, (picture.shape[1], picture.shape[0]), fov)
        s = shares(picture, uv, colours)
        if detail is not None:
            detail[place, k] = s
        best = max(s, key=s.get)
        got.setdefault(place, []).append(best if s[best] >= FULL["rack" if t.places[place].kind == "column" and kind == "own_picture" else "grid"] else None)
    if kind == "world_picture":
        return {p: [next((c for c in reversed(v) if c), None)] if any(v) else [] for p, v in got.items()}
    out = {}
    for p, v in got.items():                                # a column is full up to its first empty cell
        out[p] = v[: v.index(None)] if None in v else v
    return out


def colours_of(board, kind: str) -> dict:
    """What ``read`` has to find for a game's board: {place: [colours]}, of a column from above only the top disc's."""
    out = {}
    for i, pl in board.places.items():
        if pl.kind == "column":
            v = [board.pieces[p].color for p in board.cols[i]]
            out[i] = v[-1:] if kind == "world_picture" else v
        elif pl.kind in ("spot", "cell"):
            out[i] = [board.pieces[board.at[i]].color] if i in board.at else []
    return out
