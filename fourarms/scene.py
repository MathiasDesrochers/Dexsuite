"""The table in MuJoCo: the wood, the paper, the printed grid, the lids, the cubes, four arms. ``drawn.py`` takes pictures of it, ``moving.py``
lets physics run on it. Metres and radians here; the numbers come from ``board.py`` and ``grid.json``, in millimetres.
"""

from __future__ import annotations

import functools
import io
import json
import math
import os
import sys

import numpy as np

from fourarms import arm as A
from fourarms import board as B

MM = 0.001
WHITE, PAPER = (0.93, 0.93, 0.91), (247, 247, 245)
ORANGE, BLUE = (0.95, 0.47, 0.07), (0.13, 0.35, 0.78)
GREY = 128                                                   # the squares printed under the pockets
TINT = {2: (0.93, 0.93, 0.91), 4: (0.93, 0.93, 0.91), 3: (0.93, 0.93, 0.91), 1: (0.93, 0.93, 0.91)}
PAPER_EDGE = (340.0, 299.0, 520.0)                           # S25's sheet: x, y, and x + y
PLATE = (170.0, 170.0)                                       # the black plate an arm stands on
OUT, ARM = B.GRID["outline"]["out"], B.GRID["outline"]["arm"]
FRICTION = 0.4                                               # printed plastic on printed plastic
LIGHT = {"ambient": 0.48, "diffuse": 0.30, "specular": 0.02}


def gl() -> None:
    """On a Linux computer without a screen MuJoCo must be told to draw without one. Called before MuJoCo is first imported."""
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("MUJOCO_GL"):
        os.environ["MUJOCO_GL"] = "egl"


# ---------------------------------------------------------------------- pictures on the table
def wood(size=(1024, 1024), seed=3) -> np.ndarray:
    """Planks of orange pine with their grain, drawn by a few sums."""
    rng = np.random.default_rng(seed)
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    planks = 7
    k = (y * planks / h).astype(int)
    shade = rng.uniform(-0.07, 0.07, planks)[k]
    shift = rng.uniform(0, 900, planks)[k]
    long = lambda f, a: np.sin((x + shift) * f + a * np.sin((x + shift) * f * 0.37 + y * 0.05))
    v = y * planks / h % 1.0
    grain = 0.05 * np.sin(38 * v + 2.2 * long(0.006, 2.0) + 3.0 * shift) + 0.03 * np.sin(91 * v + 3.1 * long(0.011, 1.3)) + 0.012 * rng.standard_normal((h, 1))
    seam = np.where((v < 0.012) | (v > 0.988), -0.16, 0.0)
    light = 1.0 + shade + grain + seam
    return np.clip(np.stack([c * light for c in (222, 146, 62)], -1), 0, 255).astype(np.uint8)


def sign(name: str, size: float) -> list[tuple[float, float]]:
    """A sign's outline around 0, 0: the same shapes as on the printed ones."""
    r = 0.36 * size
    around = lambda n, rr: [(rr[k % len(rr)] * math.cos(math.pi / 2 + 2 * math.pi * k / n), rr[k % len(rr)] * math.sin(math.pi / 2 + 2 * math.pi * k / n)) for k in range(n)]
    if name == "circle":
        return around(120, [0.92 * r])
    if name == "triangle":
        return [(x, y - 0.22 * r) for x, y in around(3, [1.18 * r])]
    if name == "star":
        return [(x, y - 0.06 * r) for x, y in around(10, [1.15 * r, 0.47 * r])]
    t = [2 * math.pi * k / 160 for k in range(160)]
    return [(r / 16.5 * 16 * math.sin(a) ** 3, r / 16.5 * (13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)) + 0.10 * r) for a in t]


def paper(signs: bool, scale: float = 3.0) -> np.ndarray:
    """What lies under the grid, seen from above, x to the right: white, a grey square under each pocket, the four signs of Meeting point.
    Left out: the thin lines and the words that the grid covers."""
    from PIL import Image, ImageDraw

    ex, ey, _ = PAPER_EDGE
    im = Image.new("RGB", (round(2 * ex * scale), round(2 * ey * scale)), PAPER)
    d = ImageDraw.Draw(im)
    at = lambda x, y: ((x + ex) * scale, (ey - y) * scale)
    for x, y in B.POCKETS.values():
        d.rectangle([at(x - 20, y + 20), at(x + 20, y - 20)], fill=(GREY, GREY, GREY))
    for p, (x, y) in B.SIGN_AT.items():
        x, y = math.copysign(180.0, x), math.copysign(180.0, y)
        if signs:
            d.polygon([at(x + a, y + b) for a, b in sign(B.SIGNS[p], B.SIGN_SIZE)], fill=(38, 38, 38))
        else:                                                # the marks an arm's fingertips touch
            d.rectangle([at(x - 12, y + 6.5), at(x + 12, y - 6.5)], outline=(60, 60, 60), width=1)
            d.line([at(x - 17, y), at(x + 17, y)], fill=(60, 60, 60), width=1)
            d.line([at(x, y - 17), at(x, y + 17)], fill=(60, 60, 60), width=1)
    return np.asarray(im)


# ---------------------------------------------------------------------- shapes
class Shape:
    """Flat faces with sharp edges: every face has its own corners and its own direction."""

    def __init__(self):
        self.v, self.n, self.f = [], [], []

    def face(self, points, out) -> None:
        """A flat convex face, its corners in order. ``out``: a direction on its outer side."""
        p = np.asarray(points, float)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if n @ np.asarray(out, float) < 0:
            p, n = p[::-1], -n
        k = len(self.v)
        self.v += list(p)
        self.n += [n / np.linalg.norm(n)] * len(p)
        self.f += [(k, k + i, k + i + 1) for i in range(1, len(p) - 1)]

    def into(self, spec, name: str, scale: float = MM) -> None:
        import mujoco

        m = spec.add_mesh(name=name)
        m.uservert, m.usernormal = (np.array(self.v) * scale).ravel().tolist(), np.array(self.n).ravel().tolist()
        m.userface = m.userfacenormal = np.array(self.f).ravel().tolist()
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL


def grid_shape(filled=()) -> Shape:
    """The printed grid as it is: a cross, its pockets narrow at the bottom and sloped at the top. ``filled``: pockets under a lid."""
    low, mouth, wall, high = B.POCKET_LOW / 2, B.POCKET_MOUTH / 2, B.GRID["pocket"]["wall"], B.GRID_HIGH
    s = Shape()
    xs = sorted({-OUT, -ARM, ARM, OUT, *(x + d * mouth for x, _ in B.POCKETS.values() for d in (-1, 1))})
    ys = sorted({-OUT, -ARM, ARM, OUT, *(y + d * mouth for _, y in B.POCKETS.values() for d in (-1, 1))})
    holes = np.array(list(B.POCKETS.values()))
    for x0, x1 in zip(xs, xs[1:]):
        for y0, y1 in zip(ys, ys[1:]):
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if (abs(x) < ARM or abs(y) < ARM) and not (np.abs(holes - (x, y)) < mouth).all(1).any():
                s.face([(x0, y0, high), (x1, y0, high), (x1, y1, high), (x0, y1, high)], (0, 0, 1))
    for x, y in B.POCKETS.values():
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            at = lambda r, side, z: (x + dx * r - dy * side * r, y + dy * r + dx * side * r, z)
            s.face([at(mouth, -1, high), at(mouth, 1, high), at(low, 1, wall), at(low, -1, wall)], (-dx, -dy, 0.5))
            s.face([at(low, -1, wall), at(low, 1, wall), at(low, 1, 0), at(low, -1, 0)], (-dx, -dy, 0))
    edge = [(-ARM, -OUT), (ARM, -OUT), (ARM, -ARM), (OUT, -ARM), (OUT, ARM), (ARM, ARM), (ARM, OUT), (-ARM, OUT), (-ARM, ARM), (-OUT, ARM), (-OUT, -ARM), (-ARM, -ARM)]
    for (x0, y0), (x1, y1) in zip(edge, edge[1:] + edge[:1]):
        s.face([(x0, y0, 0), (x1, y1, 0), (x1, y1, high), (x0, y0, high)], (y1 - y0, x0 - x1, 0))
    return s


def cube_shape() -> Shape:
    """A cube with its edges cut, its middle at 0."""
    h, c = B.CUBE / 2, B.CUBE / 2 - B.CUBE_CUT
    s = Shape()
    for a in range(3):
        for d in (-1, 1):
            def p(u, v, w, a=a, d=d):
                q = [0.0, 0.0, 0.0]
                q[a], q[(a + 1) % 3], q[(a + 2) % 3] = d * u, v, w
                return q
            s.face([p(h, -c, -c), p(h, c, -c), p(h, c, c), p(h, -c, c)], p(1, 0, 0))
            for e in (-1, 1):                                # the edge between this side and the next axis' side
                s.face([p(h, e * c, -c), p(h, e * c, c), p(c, e * h, c), p(c, e * h, -c)], p(1, e, 0))
    for i in (-1, 1):
        for j in (-1, 1):
            for k in (-1, 1):
                s.face([(i * h, j * c, k * c), (i * c, j * h, k * c), (i * c, j * c, k * h)], (i, j, k))
    return s


def lid_shape() -> Shape:
    """A lid: a pocket's own inside, a little smaller, flat on top."""
    free, high = B.GRID["lid"]["free"] / 2, B.GRID["lid"]["height"]
    low, wall = B.POCKET_LOW / 2 - free, B.GRID["pocket"]["wall"]
    top = low + (high - wall) / math.tan(math.radians(B.GRID["pocket"]["slope_deg"]))
    s = Shape()
    ring = lambda r, z: [(-r, -r, z), (r, -r, z), (r, r, z), (-r, r, z)]
    s.face(ring(top, high), (0, 0, 1))
    for (r0, z0), (r1, z1) in (((low, 0), (low, wall)), ((low, wall), (top, high))):
        a, b = ring(r0, z0), ring(r1, z1)
        for i, out in enumerate(((0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0))):
            j = (i + 1) % 4
            s.face([a[i], a[j], b[j], b[i]], out)
    return s


# ---------------------------------------------------------------------- where the arms wait and look
@functools.lru_cache(maxsize=None)
def poses(what: str) -> dict[int, np.ndarray]:
    """{arm: its joint angles, radians} for "look" or "still", from ``poses.json``."""
    with open(os.path.join(B.HERE, "poses.json"), encoding="utf-8") as f:
        return {int(k): np.radians(np.array(v, float)) for k, v in json.load(f)[what].items()}


def waits(seat: int, helped: bool = False) -> tuple[np.ndarray, float]:
    """(its joint angles, its driven finger joint) where an arm waits: where it looks from, its fingers open. ``helped``: arm 1 only looks, from a pose
    of its own, its fingers closed."""
    return (poses("still")[seat], A.GRIP_CLOSED) if helped and seat == 1 else (poses("look")[seat], A.GRIP_OPEN)


def base(seat: int, up: float = B.BASE_UP) -> tuple[list, list]:
    """(place, quaternion) of an arm's base."""
    x, y, turn = B.BASES[seat]
    a = math.radians(turn) / 2
    return [x * MM, y * MM, up * MM], [math.cos(a), 0, 0, math.sin(a)]


def build(game: str, signs: bool, free: bool = False, arms: bool = True, helped: bool = False):
    """The table as an MjSpec. ``free``: cubes that fall and a grid they can hit, for physics; otherwise they're put where they are. ``helped``: arm 1
    only looks, and its camera doesn't lean. Each hand has two cameras: "eye 1" where its own is, "look 1" where the other arms have theirs."""
    import mujoco

    s = mujoco.MjSpec()
    s.modelname = "four arms"
    g = s.visual
    g.global_.offwidth, g.global_.offheight = A.PICTURE
    g.headlight.ambient, g.headlight.diffuse, g.headlight.specular = [LIGHT["ambient"]] * 3, [LIGHT["diffuse"]] * 3, [LIGHT["specular"]] * 3
    g.map.znear, g.map.zfar = 0.01, 12.0
    g.quality.offsamples = 4
    s.stat.extent, s.stat.center = 1.0, [0, 0, 0.1]
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[0.72, 0.73, 0.74], rgb2=[0.72, 0.73, 0.74], width=8, height=48)
    w = s.worldbody
    w.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, 0, 2.5], dir=[0.25, 0.15, -1], diffuse=[0.34] * 3, specular=[0.03] * 3, castshadow=False)
    for name, (x, y, z), (tx, ty, tz), fov in (("film", (1.05, -1.30, 1.20), (0.09, 0.07, 0.17), 38), ("film top", (0.0, -0.001, 2.1), (0.0, 0.0, 0.0), 13.5)):
        z_, up = np.array([x - tx, y - ty, z - tz]), np.array([0.0, 0.0, 1.0])              # a camera looks along its own -z
        z_ = z_ / np.linalg.norm(z_)
        x_ = np.cross(up, z_) / np.linalg.norm(np.cross(up, z_))
        w.add_camera(name=name, pos=[x, y, z], quat=A.quat(np.column_stack([x_, np.cross(z_, x_), z_])), fovy=fov)
    flat = mujoco.mjtGeom.mjGEOM_BOX
    plain = dict(contype=0, conaffinity=0)
    files: dict = {}

    def picture(name, image):
        from PIL import Image

        png = io.BytesIO()
        Image.fromarray(image).save(png, "PNG", compress_level=1)
        files[name + ".png"] = png.getvalue()
        s.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=name + ".png")
        m = s.add_material(name=name, specular=0.0, shininess=0.0)
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
        return m

    picture("wood", wood())
    picture("paper", paper(signs))
    table = w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.1, 1.1, 0.05], material="wood", friction=[FRICTION, 0.005, 0.0001])
    table.contype, table.conaffinity = (1, 1)
    ex, ey, cut = (v * MM for v in PAPER_EDGE)
    corner = [(cut - ey, -ey), (ex, -(cut - ex)), (ex, cut - ex), (cut - ey, ey), (-(cut - ey), ey), (-ex, cut - ex), (-ex, -(cut - ex)), (-(cut - ey), -ey)]
    sheet = s.add_mesh(name="paper")
    sheet.uservert = [v for x, y in corner for v in (x, y, 0.0003)]
    sheet.usernormal = [v for _ in corner for v in (0, 0, 1)]
    sheet.usertexcoord = [v for x, y in corner for v in ((x + ex) / (2 * ex), (ey - y) / (2 * ey))]
    sheet.userface = sheet.userfacenormal = sheet.userfacetexcoord = [v for i in range(1, 7) for v in (0, i, i + 1)]
    sheet.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    w.add_geom(name="paper", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="paper", material="paper", **plain)
    s.add_material(name="printed", rgba=[*WHITE, 1], specular=0.08, shininess=0.2)
    grid_shape().into(s, "grid")
    w.add_geom(name="grid", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="grid", material="printed", **plain)
    if game == "meeting":
        lid_shape().into(s, "lid")
        for p in B.LIDS:
            x, y = B.CELLS[p]
            w.add_geom(name=f"lid {p}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="lid", material="printed", pos=[x * MM, y * MM, 0.0], **plain)
    if free:
        solid_grid(s, game)
    cube_shape().into(s, "cube")
    for colour, rgb in (("orange", ORANGE), ("blue", BLUE)):
        s.add_material(name=colour, rgba=[*rgb, 1], specular=0.10, shininess=0.3)
    for cube, p in B.HOME.items():
        x, y = B.POCKETS[p]
        b = w.add_body(name=cube, mocap=not free, pos=[x * MM, y * MM, B.CUBE / 2 * MM])
        b.add_geom(name=cube + " drawn", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="cube", material=B.colour(cube), mass=0, group=2, **plain)
        if free:
            solid_cube(b, cube)
    for seat in B.SEATS if arms else ():
        pos, q = base(seat)
        h = B.BASE_UP * MM / 2
        w.add_geom(name=f"plate {seat}", type=flat, size=[PLATE[0] * MM / 2, PLATE[1] * MM / 2, h], pos=[pos[0], pos[1], h], quat=q, rgba=[0.06, 0.06, 0.065, 1], **plain)
        tilt = A.STRAIGHT if helped and seat == 1 else A.LEANING
        one = A.spec(TINT[seat], tilt=tilt)
        for x in one.geoms:                                  # the fingers' pads are navy, darker than the model has them
            if x.group == A.DRAWN and "finger" in (x.meshname or ""):
                x.rgba = [0.07, 0.12, 0.24, 1] if x.rgba[2] > 2 * x.rgba[0] + 0.1 else x.rgba
        for k in ("tolerance", "noslip_iterations", "impratio", "integrator", "cone"):       # its own solver settings aren't used here
            setattr(one.option, k, getattr(s.option, k))
        one.njmax, one.nconmax = s.njmax, s.nconmax
        s.attach(one, prefix=f"{seat} ", frame=w.add_frame(pos=pos, quat=q))
        hand = next(b for b in s.bodies if b.name == f"{seat} {A.HAND}")
        for name, T in (("look", A.LENS), ("eye", A.mount(tilt)["T"])):
            hand.add_camera(name=f"{name} {seat}", pos=list(T[:3, 3]), quat=A.quat(T[:3, :3]), fovy=A.FOV_V)
        if free:
            for cube in B.CUBES:                             # what holds a cube in a closed hand: off until then
                e = s.add_equality(name=f"{seat} holds {cube}", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1=f"{seat} {A.HAND}", name2=cube, active=False)
                e.solref, e.solimp = [0.004, 1], [0.98, 0.995, 0.0005, 0.5, 2]
    s.assets = {**dict(s.assets), **files}                   # last: an arm attached after them would be told off for having none
    if free:
        arm_bits(s)
        o = s.option
        o.timestep, o.integrator, o.cone, o.impratio = 0.002, mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    return s


# ---------------------------------------------------------------------- what collides, for physics
TABLE_BIT, CUBE_BIT, ARM_BITS = 1, 2, {s: 4 << i for i, s in enumerate(B.SEATS)}


def solid_grid(s, game: str) -> None:
    """Every pocket as four wedges, one a side: a wall up to where the slope starts, the slope, the top. Lids are solid."""
    import mujoco

    low, mouth, wall, high, far = B.POCKET_LOW / 2, B.POCKET_MOUTH / 2, B.GRID["pocket"]["wall"], B.GRID_HIGH, B.PITCH / 2
    for k in range(4):
        c, n = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
        m = s.add_mesh(name=f"wedge {k}")
        m.uservert = [v * MM for x, z in ((low, 0), (low, wall), (mouth, high), (far, high), (far, 0)) for y in (-far, far) for v in (x * c - y * n, x * n + y * c, z)]
    touch = dict(contype=TABLE_BIT, conaffinity=0, group=A.SOLID, friction=[FRICTION, 0.0005, 0.00001], condim=4, solref=[0.003, 1], solimp=[0.95, 0.99, 0.0002, 0.5, 2])
    for p, (x, y) in B.POCKETS.items():
        for k in range(4):
            s.worldbody.add_geom(name=f"{p} wedge {k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"wedge {k}", pos=[x * MM, y * MM, 0], **touch)
    strip = (B.WAITING_ROW - 2 * B.PITCH) / 2 - far                       # between the board and the waiting rows
    for x, y in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        at, wide = 2.5 * B.PITCH + strip, 2.5 * B.PITCH
        s.worldbody.add_geom(name=f"strip {x} {y}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x * at * MM, y * at * MM, high / 2 * MM],
                             size=[(strip if x else wide) * MM, (strip if y else wide) * MM, high / 2 * MM], **touch)
    if game == "meeting":
        for p in B.LIDS:
            x, y = B.CELLS[p]
            s.worldbody.add_geom(name=f"lid {p} solid", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="lid", pos=[x * MM, y * MM, 0.0], **touch)


def solid_cube(body, name: str) -> None:
    """15 grams of plastic. Two things that touch rub as the rougher one does, so the cube carries the smaller number."""
    import mujoco

    body.add_freejoint(name=name)
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname="cube", mass=0.015, friction=[0.05, 0.0005, 0.00001], condim=4, group=A.SOLID, rgba=[0, 0, 0, 0],
                  contype=CUBE_BIT, conaffinity=CUBE_BIT | TABLE_BIT, solref=[0.003, 1], solimp=[0.95, 0.99, 0.0002, 0.5, 2])


def arm_bits(s) -> None:
    """An arm can touch the table, the cubes and the other arms. Itself it can't: its plan has checked that."""
    joints = {j.name: j for j in s.joints}
    for m in s.actuators:                                    # the public model's motors stop short of what the joints can do: joint 2 at -1.13 rad
        if m.target in joints and "gripper" not in m.name:
            m.ctrlrange = joints[m.target].range
    for seat in B.SEATS:
        for b in s.bodies:
            if b.name.startswith(f"{seat} "):
                b.gravcomp = 1.0                             # the arm carries its own weight, as the real one's controller does
                for g in b.geoms:
                    if g.contype or g.conaffinity:
                        g.contype, g.conaffinity = ARM_BITS[seat], TABLE_BIT | CUBE_BIT | (sum(ARM_BITS.values()) - ARM_BITS[seat])
                        g.friction = [0.8, 0.005, 0.0001]
