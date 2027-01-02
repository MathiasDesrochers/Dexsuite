"""The one camera the four players see through (``camera.py``): the same pixels for the same pocket, whoever looks, and nothing else in the picture."""

import numpy as np
import pytest

from fourarms import board as B
from fourarms import camera, scene, views
from fourarms.tables import Camera, Picture

OWN = np.array([(x + i * B.POCKET_MOUTH / 2, y + j * B.POCKET_MOUTH / 2) for x, y in B.POCKETS.values() for i in (-1, 1) for j in (-1, 1)])
TOPS = np.array([(x + i * B.CUBE / 2, y + j * B.CUBE / 2) for x, y in B.CELLS.values() for i in (-1, 1) for j in (-1, 1)])


def on_board(seat, own, z):
    """Points said from a seat's own side, in the board's axes."""
    return np.array([(*B.turned(seat, *p), z) for p in own])


def turn(w):
    a = np.linalg.norm(w)
    k = np.asarray(w) / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def askew(seat, rng, by=12.0, deg=2.0, wide=1280, high=720) -> Camera:
    """A real arm's camera: ``by`` mm and ``deg`` degrees from the common one's place, its zoom and its lens a little off the book's."""
    c, f = camera.common(seat), camera.ZOOM * high / 720 * rng.uniform(0.985, 1.015)
    R = turn(np.radians(rng.uniform(-deg, deg, 3))) @ c.R
    eye = c.eye + rng.uniform(-by, by, 3)
    return Camera(np.array([[f, 0, wide / 2 - 0.5 + rng.uniform(-5, 5)], [0, f, high / 2 - 0.5 + rng.uniform(-5, 5)], [0, 0, 1.0]]), R, -R @ eye)


def painted(cam: Camera, wide=1280, high=720, at=(), light=None, seat=2) -> np.ndarray:
    """A photo of the table by ``cam``, in flat colours: wood, paper, the grid, its pockets, cubes ``at`` {pocket: colour}. ``light``: f(x, y) -> (.., 3)."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (wide, high), (222, 146, 62))
    d = ImageDraw.Draw(im)
    flat = lambda pts, z, rgb: d.polygon([tuple(p) for p in cam.pixels([(x, y, z) for x, y in pts])], fill=rgb)
    square = lambda x, y, h: [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
    ex, ey, cut = scene.PAPER_EDGE
    flat([(cut - ey, -ey), (ex, ex - cut), (ex, cut - ex), (cut - ey, ey), (ey - cut, ey), (-ex, cut - ex), (-ex, ex - cut), (ey - cut, -ey)], 0, (226, 226, 226))
    o, a = B.GRID["outline"]["out"], B.GRID["outline"]["arm"]
    for w, h in ((a, o), (o, a)):
        flat([(-w, -h), (w, -h), (w, h), (-w, h)], B.GRID_HIGH, (205, 205, 205))
    for x, y in B.POCKETS.values():
        flat(square(x, y, B.POCKET_MOUTH / 2), B.GRID_HIGH, (110, 110, 110))
    far = lambda p: np.linalg.norm(np.array([*B.POCKETS[p], 17.5]) - cam.eye)
    for p in sorted(at, key=far, reverse=True):
        x, y = B.POCKETS[p]
        rgb = {"orange": (224, 110, 20), "blue": (36, 84, 184)}[at[p]]
        d.polygon(views.outline(cam, (x - 17.5, x + 17.5, y - 17.5, y + 17.5, B.CUBE), 0.0), fill=tuple(v // 2 for v in rgb))
        flat(square(x, y, 17.5), B.CUBE, rgb)
    a = np.asarray(im)
    if light is None:
        return a
    v, u = np.mgrid[0:high, 0:wide]
    M = np.linalg.inv(camera._plane(cam))
    p = np.stack([u, v, np.ones_like(u)], -1) @ M.T
    return np.clip(a * light(p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]), 0, 255).astype(np.uint8)


def test_where_it_is():
    """Straight over each seat's own side, 250 mm from the middle, 650 up, 72 degrees down; and the arms' own cameras are there, in the model."""
    for seat in B.SEATS:
        c = camera.common(seat)
        assert np.allclose(c.eye, (*B.turned(seat, 0, -250), 650)) and np.allclose(c.R @ c.R.T, np.eye(3)) and np.linalg.det(c.R) > 0
        assert c.R[2, 2] == pytest.approx(-np.sin(np.radians(72)))
        left, right, near, far = (c.pixels([(*B.turned(seat, *p), 0)])[0] for p in ((-100, 0), (100, 0), (0, -100), (0, 100)))
        assert left[0] < right[0] and near[1] > far[1] and abs(left[1] - right[1]) < 1e-9


def test_the_arms_cameras_are_at_that_place():
    mujoco = pytest.importorskip("mujoco")
    from fourarms import arm as A

    for helped in (False, True):
        m = scene.build("connect5", False, helped=helped).compile()
        d = mujoco.MjData(m)
        for s in B.SEATS:
            q, g = scene.waits(s, helped)
            d.qpos[[int(m.joint(f"{s} {n}").qposadr[0]) for n in A.JOINTS + A.FINGERS]] = [*q, *A.finger_angles(g)]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        for s in B.SEATS:
            k, c = m.camera(f"eye {s}").id, camera.common(s)
            assert np.linalg.norm(1000 * d.cam_xpos[k] - c.eye) < 1.5 and -d.cam_xmat[k].reshape(3, 3)[:, 2] @ c.R[2] > np.cos(np.radians(0.2))


def test_only_paper_grid_cubes_and_signs():
    """Every corner of the picture is paper, from every seat; the four waiting rows with their covers are in it."""
    ex, ey, cut = scene.PAPER_EDGE
    w, h = camera.SIZE
    for seat in B.SEATS:
        c = camera.common(seat)
        M = np.linalg.inv(camera._plane(c, 0.0))
        for u in np.linspace(-0.5, w - 0.5, 30):
            for v in np.linspace(-0.5, h - 0.5, 30):
                x, y, k = M @ (u, v, 1)
                x, y = abs(x / k), abs(y / k)
                assert x < ex - 5 and y < ey - 5 and x + y < cut - 5
        for x0, x1, y0, y1, z in views.covers(()):
            p = c.pixels([(x, y, k) for x in (x0, x1) for y in (y0, y1) for k in (0, z)])
            assert (p > 0).all() and (p < (w - 1, h - 1)).all()


@pytest.mark.parametrize("wide, high", [(1280, 720), (1920, 1080)])
def test_every_pocket_at_the_same_pixel(wide, high):
    """Cameras a little off their place: what each pocket's corners and each cube's top become in the four pictures."""
    rng = np.random.default_rng(3)
    want = {z: camera.common(2).pixels(on_board(2, q, z)) for q, z in ((OWN, B.GRID_HIGH), (TOPS, B.CUBE))}
    for _ in range(10):
        for seat in B.SEATS:
            cam = askew(seat, rng, wide=wide, high=high)
            there = np.linalg.inv(camera._plane(cam) @ np.linalg.inv(camera._plane(camera.common(seat))))
            for q, z in ((OWN, B.GRID_HIGH), (TOPS, B.CUBE)):
                p = np.column_stack([cam.pixels(on_board(seat, q, z)), np.ones(len(q))]) @ there.T
                assert np.linalg.norm(p[:, :2] / p[:, 2:] - want[z], axis=1).max() < 1.0


def test_the_four_get_one_picture():
    """The same cubes in front of each, photos by four cameras that are all a little off, one of them bigger: one picture, to the pixel's edge."""
    rng, mine, got = np.random.default_rng(5), {(1, 2): "orange", (2, 4): "blue", (4, 1): "orange", (5, 5): "blue", (3, 3): "orange"}, []
    for seat in B.SEATS:
        wide, high = (1920, 1080) if seat == 1 else (1280, 720)
        cam = askew(seat, rng, wide=wide, high=high)
        p = camera.same(Picture(painted(cam, wide, high, {B.cell(seat, *k): v for k, v in mine.items()}), cam), seat)
        assert p.image.shape == (*camera.SIZE[::-1], 3) and p.raw.shape == (high, wide, 3) and p.camera is camera.common(seat)
        got.append(p.image.astype(int))
    for g in got[1:]:
        d = np.abs(g - got[0]).max(-1)
        assert (d > 25).mean() < 0.03 and np.median(d) <= 1                              # the edges: these polygons have hard ones, and no two fall alike


def test_one_light():
    """A warm lamp on one side of the table, half as bright on the other: the grid is as white all over, and in the four."""
    lamp = lambda x, y: np.stack([1.0 + 0.0009 * x + 0.0005 * y, 0.9 + 0.0008 * x + 0.0006 * y, 0.7 + 0.0007 * x + 0.0005 * y], -1)
    rng = np.random.default_rng(6)
    for seat in B.SEATS:
        cam = askew(seat, rng)
        a = camera.same(Picture(painted(cam, light=lamp, at={B.cell(seat, 3, 3): "orange", B.cell(seat, 2, 5): "blue"}), cam), seat)
        for x, y in camera.RIBS:
            u, v = np.round(a.camera.pixels([(*B.turned(seat, x, y), B.GRID_HIGH)])[0]).astype(int)
            assert np.abs(a.image[v - 2:v + 3, u - 2:u + 3].mean((0, 1)) - camera.WHITE).max() < 6
        assert views.read_colours(a.image, a.camera, B.CELLS) == {k: {B.cell(seat, 3, 3): "orange", B.cell(seat, 2, 5): "blue"}.get(k) for k in B.CELLS}


def test_four_cameras_that_see_another_white():
    """Each held at some other lamp's white, one as red as the lab's were on 1 Jan 2027: the grid is as white in the four, on the lamp's far side too."""
    rng, whites = np.random.default_rng(7), {1: (1.0, 0.67, 0.62), 2: (1.0, 0.6, 0.38), 3: (0.5, 0.7, 1.0), 4: (0.6, 1.0, 0.6)}
    for seat, white in whites.items():
        cam, own = askew(seat, rng), {B.cell(seat, 3, 3): "orange", B.cell(seat, 2, 5): "blue"}
        lamp = lambda x, y: (1.0 - 0.0006 * x - 0.001 * y)[..., None] * white
        a = camera.same(Picture(painted(cam, light=lamp, at=own), cam), seat)
        for x, y in camera.RIBS:
            u, v = np.round(a.camera.pixels([(*B.turned(seat, x, y), B.GRID_HIGH)])[0]).astype(int)
            assert np.abs(a.image[v - 2:v + 3, u - 2:u + 3].mean((0, 1)) - camera.WHITE).max() < 8, (seat, x, y)
        assert views.read_colours(a.image, a.camera, B.CELLS) == {k: own.get(k) for k in B.CELLS}


def test_a_hard_shadow_spoils_only_itself():
    """Something between the lamp and a third of the table: it stays dark there, and the rest is as white as without it."""
    dark = lambda x, y: np.where((x > 40) & (y < 90), 0.55, 1.0)
    lamp = lambda x, y: np.repeat(((1.0 - 0.0006 * x + 0.0004 * y) * dark(x, y))[..., None], 3, -1)
    rng = np.random.default_rng(8)
    for seat in B.SEATS:
        a = camera.same(Picture(painted(cam := askew(seat, rng), light=lamp), cam), seat)
        for x, y in camera.RIBS:
            bx, by = B.turned(seat, x, y)
            u, v = np.round(a.camera.pixels([(bx, by, B.GRID_HIGH)])[0]).astype(int)
            got = a.image[v - 2:v + 3, u - 2:u + 3].mean()
            if abs(bx - 40) > 15 and abs(by - 90) > 15:
                assert abs(got - camera.WHITE) < 8 if dark(bx, by) == 1 else got < 0.7 * camera.WHITE, (seat, x, y, got)


def test_what_the_photo_doesnt_show():
    """Its own hand over the paper: paper. Over a cell, or the cell out of the photo: no picture."""
    c = camera.common(4)
    cam = Camera(np.array([[camera.ZOOM, 0, 639.5], [0, camera.ZOOM, 359.5], [0, 0, 1.0]]), c.R, c.t)
    photo = painted(cam)
    hand = np.zeros((72, 128), bool)
    hand[58:, 50:78] = True                                                              # from row 580: in front of its own waiting row
    a = np.where(np.kron(hand, np.ones((10, 10), bool))[..., None], 20, photo).astype(np.uint8)
    p = camera.same(Picture(a, cam), 4, hand)
    assert p.image[-20:, 200:440].min() > 200, "its own hand is in the picture"
    hand[45:, 50:78] = True
    with pytest.raises(camera.NotWhole):
        camera.same(Picture(a, cam), 4, hand)
    up = turn(np.radians([9.0, 0, 0])) @ c.R
    for R in (up, turn(np.radians([-14.0, 0, 0])) @ c.R):
        off = Camera(cam.K, R, -R @ c.eye)
        with pytest.raises(camera.NotWhole):
            camera.same(Picture(painted(off), off), 4)


def test_a_camera_on_a_stand():
    """Far from the place: turned to the board and zoomed, never moved. Every cell and every cover is in it, and the covers still hide what they cover."""
    for at in ((500, 60, 700), (420, -150, 480), (330, 0, 900)):                         # arm 1's side: its base is at x = 452
        z = -np.array(at, float) / np.linalg.norm(at)
        x = np.cross(z, [0.03, 0.02, 1.0])
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])
        cam = Camera(np.array([[1000.0, 0, 959.5], [0, 1000.0, 539.5], [0, 0, 1]]), R, -R @ np.array(at, float))
        at_ = {"C3": "orange", "1-2": "blue", "3-4": "orange"}
        p = camera.same(Picture(painted(cam, 1920, 1080, at_), cam), 1)
        assert np.allclose(p.camera.eye, at)
        for box in views.covers(()):
            o = np.array(views.outline(p.camera, box, 0.0))
            assert (o >= 0).all() and (o <= np.array(camera.SIZE) - 1).all()
        assert views.read_colours(p.image, p.camera, B.CELLS) == {k: "orange" if k == "C3" else None for k in B.CELLS}
        bare, hid = p.image.astype(int), views.dress(p, 1, frozenset(B.CELLS), "connect5", labels=False).astype(int)
        strong = lambda a: (np.ptp(a, axis=-1) > 90).sum()
        assert strong(bare) > 2.5 * strong(hid) > 0, "a waiting cube shows past its cover, or the wood beside the paper"
