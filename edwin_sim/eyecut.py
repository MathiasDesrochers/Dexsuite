"""The picture of the arm that only looks (``table: square_eye``), cut around the board: straight, and the board as big as in the others'.

The broken arm stands far back and its hand is turned, so in its own picture the board is small and lies crooked. ``view`` says how the
same camera, from the same spot, would have to be turned and zoomed for the board and its player's own pieces to fill the picture as they
do in the picture of an arm that goes and looks. ``cut`` makes that picture out of the one that was taken: turning and zooming a camera on
the spot only stretches its picture, so nothing is made up and nothing is moved; it's sharp as long as the camera's own picture is.

The board, the pieces and where they wait come from the scene (``places``), never typed in here.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from edwin_sim import three_arms

EDGE = 0.94                       # what has to be seen stays inside this share of each half side of the picture


def corners(t) -> np.ndarray:
    """The board's four corners on the table (m), in order around it: from its cells."""
    cells = [p for p in t.places.values() if p.kind == "cell"]
    xy = np.array([p.xy for p in cells])
    x, y = (np.unique(np.round(xy[:, i], 5)) for i in (0, 1))
    hx, hy = (float(np.diff(v).min()) / 2 for v in (x, y))
    x0, x1, y0, y1 = x.min() - hx, x.max() + hx, y.min() - hy, y.max() + hy
    return np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])


def must_see(t, player: int) -> np.ndarray:
    """The points this player has to see: the board, a piece on every cell of its border, a piece on each of its waiting places."""
    size = next(p.size for p in t.pieces.values() if p.movable)
    c = corners(t)
    cube = np.array([[i * size[0] / 2, j * size[1] / 2, k * size[2]] for i in (-1, 1) for j in (-1, 1) for k in (0, 1)])
    at = [p.xy for p in t.places.values() if p.kind == "slot" and p.owner == player]
    lo, hi = c[:, :2].min(0), c[:, :2].max(0)
    at += [p.xy for p in t.places.values() if p.kind == "cell" and (np.minimum(p.xy - lo, hi - p.xy) < size[0] * 2).any()]
    line = np.concatenate([a + np.linspace(0, 1, 9)[:, None] * (b - a) for a, b in zip(c, np.roll(c, -1, axis=0))])
    return np.concatenate([line, *[np.r_[p, 0.0] + cube for p in at]])


def share_wanted(t) -> float:
    """How much of the picture the board fills for the players whose arm goes and looks."""
    looks = three_arms.data(three_arms.table_of(t.config))["boards"][t.name]["looks"]
    return float(looks["1"]["board_share"])


def _axes(back) -> np.ndarray:
    """Level axes (right, up, back) of a camera that looks along ``-back``."""
    back = back / np.linalg.norm(back)
    right = np.cross([0.0, 0.0, 1.0], back)
    right = right / np.linalg.norm(right)
    return np.column_stack([right, np.cross(back, right), back])


def view(T, pts, board, share: float, aspect: float = 16 / 9) -> tuple[np.ndarray, float]:
    """(pose (4, 4), vertical field of view (deg)) of the same camera turned level and toward ``pts``, zoomed so that ``board`` (its corners)
    fills ``share`` of the picture, or less if ``pts`` wouldn't all fit. ``T``: where the camera is (x right, y up, looking along -z)."""
    from edwin_sim.armview import hull_area

    eye = np.asarray(T, float)[:3, 3]
    back = eye - np.asarray(board, float).mean(0)
    for _ in range(12):                                       # aimed at the middle of what has to be seen
        A = _axes(back)
        c = (np.asarray(pts, float) - eye) @ A
        x, y = c[:, 0] / -c[:, 2], c[:, 1] / -c[:, 2]
        back = -(A @ np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2, -1.0]))
    A = _axes(back)
    c = (np.asarray(pts, float) - eye) @ A
    x, y = np.abs(c[:, 0] / -c[:, 2]).max(), np.abs(c[:, 1] / -c[:, 2]).max()
    fits = max(y, x / aspect) / EDGE                          # the tangent of half the height
    b = (np.asarray(board, float) - eye) @ A
    area = hull_area(np.c_[b[:, 0] / -b[:, 2], b[:, 1] / -b[:, 2]])
    half = max(fits, math.sqrt(area / (4 * aspect * share)))
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = A, eye
    return out, 2 * math.degrees(math.atan(half))


def warp(rgb: np.ndarray, T, fov: float, T2, fov2: float, size: tuple, lens: tuple = (0.0, 0.0)) -> np.ndarray:
    """The picture taken at ``T`` as the same camera turned to ``T2`` would have taken it. ``size``: (columns, rows). ``lens``: how far
    (px) its lens is from the middle of the picture taken. What that one doesn't show is black."""
    from PIL import Image

    h, w = rgb.shape[:2]
    f, f2 = h / 2 / math.tan(math.radians(fov / 2)), size[1] / 2 / math.tan(math.radians(fov2 / 2))
    K = np.array([[f, 0, -w / 2 - lens[0]], [0, -f, -h / 2 - lens[1]], [0, 0, -1.0]])                 # camera's axes -> (column, row, 1), up to a scale
    K2 = np.array([[f2, 0, -size[0] / 2], [0, -f2, -size[1] / 2], [0, 0, -1.0]])
    H = K @ np.asarray(T, float)[:3, :3].T @ np.asarray(T2, float)[:3, :3] @ np.linalg.inv(K2)
    H = H / H[2, 2]
    im = Image.fromarray(np.ascontiguousarray(rgb)).transform(tuple(size), Image.Transform.PERSPECTIVE, H.ravel()[:8].tolist(), Image.Resampling.BICUBIC)
    return np.asarray(im)


def cut(rgb: np.ndarray, T, fov: float, t, player: int, size: tuple | None = None, lens: tuple = (0.0, 0.0)) -> tuple[np.ndarray, np.ndarray, float]:
    """(the picture this player gets, the pose and the field of view that go with it) out of the one taken at ``T``. ``size``: the others'
    (default: the same as it came)."""
    size = tuple(size or (rgb.shape[1], rgb.shape[0]))
    T2, fov2 = view(T, must_see(t, player), corners(t), share_wanted(t), size[0] / size[1])
    return warp(rgb, T, fov, T2, fov2, size, lens), T2, fov2


def standing(t, player: int, table: str | None = None) -> np.ndarray:
    """Where the camera of the arm that looks for this player is, as the table's file has it standing (4, 4)."""
    from types import SimpleNamespace

    from edwin_real import look, model

    table = table or three_arms.table_of(t.config)
    pos, yaw, q, _ = three_arms.still(table)[three_arms.eye_of(player, table)]
    return look.camera_on_table(q, SimpleNamespace(R=model.rz(yaw), pos=np.asarray(pos, float)))


# ---- the arm's own fingers -------------------------------------------------------------------------------------------
FINGERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eye_fingers.json")


def fingers_hide(which: str) -> np.ndarray:
    """What the fingers cover in the hand camera's own picture, "closed" or "open": (108, 192), True where they are. They're fixed to the
    camera, so it's the same in every picture. Kept in a file: worked out once from the arm's meshes."""
    with open(FINGERS) as f:
        rows = json.load(f)[which]
    out = np.zeros((108, 192), bool)
    for r, spans in enumerate(rows):
        for a, b in spans:
            out[r, a:b] = True
    return out


def covered(uv, size, which: str, room: float = 0.0) -> np.ndarray:
    """Which of these points (px in the camera's own picture) the fingers cover, or lie less than ``room`` (share of its height) from them."""
    m = fingers_hide(which)
    if room > 0:
        k = int(math.ceil(room * m.shape[0]))
        p = np.pad(m, k)
        m = np.any([np.roll(p, (i, j), (0, 1)) for i in range(-k, k + 1) for j in range(-k, k + 1) if i * i + j * j <= k * k], 0)[k:-k, k:-k]
    uv = np.asarray(uv, float)
    c, r = (np.floor(uv[..., i] / size[i] * m.shape[1 - i]).astype(int) for i in (0, 1))
    ok = (c >= 0) & (c < m.shape[1]) & (r >= 0) & (r < m.shape[0])
    return ok & m[np.clip(r, 0, m.shape[0] - 1), np.clip(c, 0, m.shape[1] - 1)]
