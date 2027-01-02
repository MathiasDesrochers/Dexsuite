"""Only some of the grid's four pieces on the sheet (``partgrid.py``): which ones, by any arm's photo; then a whole turn and its reset on half a grid."""

import contextlib
import math
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import Lab, can_draw  # noqa: E402
from test_turn import long, models, rows, whole_turn  # noqa: E402
from there import Tilted, Typist, crooked, gone, sent  # noqa: E402

from edwin_real import boardfind as F  # noqa: E402
from edwin_real import fingers, look, place, reset, sheet, turn  # noqa: E402
from edwin_real import partgrid as G  # noqa: E402
from edwin_real.webcam import CameraError  # noqa: E402
from fourarms import board as B  # noqa: E402
from fourarms import scene  # noqa: E402
from fourarms.standin import Standin  # noqa: E402

draws = pytest.mark.skipif(not can_draw(), reason="this PC can't draw")
H, OUT, ARM = B.PITCH / 2, B.GRID["outline"]["out"], B.GRID["outline"]["arm"]


def whose(x: float, y: float) -> str:
    """The piece a place of the board belongs to."""
    if abs(x) < H and abs(y) < H:
        return G.MIDDLE
    return next(p for p, (u, v) in zip("ABCD", ((x, y), (-y, x), (-x, -y), (y, -x))) if u < H < v)


def pieces(parts: str, cut=()) -> scene.Shape:
    """These pieces of the printed grid, where they belong; with none, a speck under the table. ``cut``: where its top is cut too (mm, both ways)."""
    low, mouth, wall, high = B.POCKET_LOW / 2, B.POCKET_MOUTH / 2, B.GRID["pocket"]["wall"], B.GRID_HIGH
    s, holes = scene.Shape(), np.array(list(B.POCKETS.values()))
    xs = sorted({-OUT, -ARM, ARM, OUT, -H, H, *(x + d * mouth for x, _ in B.POCKETS.values() for d in (-1, 1)), *cut})
    for x0, x1 in zip(xs, xs[1:]):
        for y0, y1 in zip(xs, xs[1:]):
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if (abs(x) < ARM or abs(y) < ARM) and not (np.abs(holes - (x, y)) < mouth).all(1).any() and whose(x, y) in parts:
                s.face([(x0, y0, high), (x1, y0, high), (x1, y1, high), (x0, y1, high)], (0, 0, 1))
    for x, y in B.POCKETS.values():
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if whose(x, y) in parts else ():
            at = lambda r, side, z: (x + dx * r - dy * side * r, y + dy * r + dx * side * r, z)                                     # noqa: E731
            s.face([at(mouth, -1, high), at(mouth, 1, high), at(low, 1, wall), at(low, -1, wall)], (-dx, -dy, 0.5))
            s.face([at(low, -1, wall), at(low, 1, wall), at(low, 1, 0), at(low, -1, 0)], (-dx, -dy, 0))
    if not s.f:
        s.face([(0, 0, -50), (1, 0, -50), (0, 1, -50)], (0, 0, 1))
        s.face([(0, 0, -50), (1, 0, -50), (0, 0, -51)], (0, -1, 0))
    return s


def lies(monkeypatch, parts: str):
    """From now on, every table that's drawn has only these pieces on it."""
    monkeypatch.setattr(scene, "grid_shape", lambda filled=(): pieces(parts))


def small_sheet(monkeypatch, size: float, off: tuple = (0.0, 0.0, 0.0)):
    """From now on the sheet on every table that's drawn came out of the printer at this much of its size ("fit to page"), on wood. ``off``: how it lies under the
    grid (mm to the right, mm up, degrees to the left): the grid was put down by eye."""
    from PIL import Image, ImageDraw

    real, (ex, ey, cut) = scene.paper, scene.PAPER_EDGE
    corners = [(i * x, j * y) for i, j, x, y in ((1, -1, cut - ey, ey), (1, -1, ex, cut - ex), (1, 1, ex, cut - ex), (1, 1, cut - ey, ey),
                                                 (-1, 1, cut - ey, ey), (-1, 1, ex, cut - ex), (-1, -1, ex, cut - ex), (-1, -1, cut - ey, ey))]

    def paper(signs, scale=3.0):
        full = Image.fromarray(real(signs, scale))
        (w, h), sheet, wood = full.size, Image.new("L", full.size), Image.fromarray(scene.wood()).convert("RGB").resize(full.size)
        ImageDraw.Draw(sheet).polygon([((x + ex) * scale, (ey - y) * scale) for x, y in corners], fill=255)
        c, n = (f(math.radians(off[2])) / size for f in (math.cos, math.sin))
        x, y = w / 2 + off[0] * scale, h / 2 - off[1] * scale                                       # where the sheet's middle is now: rows go down
        was = (c, -n, w / 2 - c * x + n * y, n, c, h / 2 - n * x - c * y)
        new, where = (im.transform(full.size, Image.AFFINE, was, how) for im, how in ((full, Image.BILINEAR), (sheet, Image.NEAREST)))
        return np.asarray(Image.composite(new, wood, where))

    monkeypatch.setattr(scene, "paper", paper)


def orange_on_top(monkeypatch, parts: str, piece: str, part: bool = False):
    """As ``lies``, and the flat top of this piece has the cubes' own orange. ``part``: only its outer half and a bit, cut slantwise, as in the photo of 1 January 2027."""
    def outer(corners) -> bool:
        x, y = (corners.min(0) + corners.max(0)) / 2
        for _ in range("ABCD".index(piece)):
            x, y = -y, x                                             # turned to where A lies
        return x + 0.45 * y < 20

    class Both(scene.Shape):
        def into(self, spec, name, scale=scene.MM):
            import mujoco

            super().into(spec, name, scale)
            top = pieces(piece, np.arange(-210, 211, 7.0) if part else ())
            top.f = [f for f in top.f if all(top.v[i][2] == B.GRID_HIGH for i in f) and (not part or outer(np.array([top.v[i][:2] for i in f])))]
            top.v = [(x, y, z + 0.05) for x, y, z in top.v]
            top.into(spec, "orange top", scale)
            spec.add_material(name="orange top", rgba=[*scene.ORANGE, 1], specular=0.08, shininess=0.2)
            spec.worldbody.add_geom(name="orange top", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="orange top", material="orange top", contype=0, conaffinity=0)

    def shape(filled=()):
        white, both = pieces(parts), Both()
        both.v, both.n, both.f = white.v, white.n, white.f
        return both

    monkeypatch.setattr(scene, "grid_shape", shape)


def one_hard_lamp(drawn, rng):
    """From now on one lamp, up to 40 degrees from straight above, gives a quarter to half of the light, and what stands in it throws a shadow with hard edges."""
    m, h, light, deep = drawn.m, drawn.m.vis.headlight, 1.12, rng.uniform(.25, .55)
    up, side = math.radians(rng.uniform(0, 40)), math.radians(rng.uniform(0, 360))
    down = -np.array([math.sin(up) * math.cos(side), math.sin(up) * math.sin(side), math.cos(up)])
    m.light_castshadow[0], m.light_dir[0], m.light_pos[0], m.light_diffuse[0] = 1, down, -2.5 * down, light * deep / math.cos(up)
    h.ambient[:], h.diffuse[:], m.vis.quality.shadowsize = .7 * light * (1 - deep), .3 * light * (1 - deep), 2048
    m.vis.map.shadowclip, m.vis.map.shadowscale = 1.0, 0.6


def test_each_piece_has_its_pockets():
    of = {p: [k for k in B.POCKETS if G.piece_of(k) == p] for p in G.WHOLE}
    assert {p: len(v) for p, v in of.items()} == {"A": 11, "B": 11, "C": 11, "D": 11, "M": 1} and of["M"] == ["C3"]
    assert sorted(of["A"]) == ["3-3", "3-4", "3-5", "4-1", "4-2", "A4", "A5", "B4", "B5", "C4", "C5"]                               # as it's printed: three waiting on its long side
    assert all(G.piece_of(k) == whose(*B.POCKETS[k]) for k in B.POCKETS)
    whole, eye = G.PartGrid(G.WHOLE), np.array([0.1, 0.2, 0.6])
    assert not whole.bare.any() and all(np.allclose(a, b) for a, b in zip(whole.seen(eye), F.Grid().seen(eye)))                     # all four: the grid as it was
    assert "arms 4 and 3 and between arms 3 and 1 are there" in G.in_words("AB") and "bare paper" in G.in_words("") and "whole" in G.in_words("ABCD")


@draws
@pytest.mark.parametrize("parts, seat", [("AB", 3), ("ADM", 4), ("C", 2), ("ABCDM", 4), ("", 3)])
def test_the_pieces_are_told_from_any_side(monkeypatch, parts, seat):
    from edwin_real.pretendcam import Drawn, _slightly, rough, standing

    lies(monkeypatch, parts)
    rng, hide = np.random.default_rng(ord(parts[:1] or "x") + seat), fingers.hidden(look.OPEN)
    at = dict(zip([str(c) for c in rng.permutation(B.CUBES)[:8]], [str(p) for p in rng.permutation(list(B.POCKETS))[:8]]))
    drawn = Drawn()
    try:
        rgb = drawn.photo(seat, standing(), {c: (*B.POCKETS[p], B.CUBE / 2) for c, p in at.items()}, held=_slightly(rng))
        T = drawn.camera(seat)
    finally:
        drawn.close()
    near = F.turned(T, np.r_[rng.normal(0, math.radians(1.5), 3), rng.normal(0, .010, 3)])
    grid, f = G.find(rough(rgb, rng), near, hidden=hide)
    flat = grid.corners * [1, 1, 0]
    assert grid.parts == parts and f.met > G.SURE
    assert np.abs(f.pixels(flat) - F.project(T, F.focal(42.0, 720), flat, (1280, 720))[0]).max() < 1.0                            # px: every corner of the board where it is
    assert F.inside(rgb, grid, f, hide) == {p: "" for p in B.POCKETS} | {p: B.colour(c) for c, p in at.items()}


@draws
@pytest.mark.parametrize("parts, seed", [("BCD", 69), ("AB", 2067)])
def test_in_the_shadow_of_the_arms(monkeypatch, parts, seed):
    """The walls of a pocket can be as grey as the paper there. By the number of edges alone, these two passed for fewer pieces seen from 2 cm further, and then a
    straight cube for a crooked one."""
    from edwin_real.pretendcam import Drawn, _slightly, rough, standing

    lies(monkeypatch, parts)
    rng, hide, drawn = np.random.default_rng(seed), fingers.hidden(look.OPEN), Drawn()
    try:
        one_hard_lamp(drawn, rng)
        at = {f"orange{k}": str(p) for k, p in enumerate(rng.permutation(list(B.POCKETS))[:int(rng.integers(0, 11))], 1)}
        rgb = drawn.photo(3, standing(), {c: (*(np.array(B.POCKETS[p]) + rng.uniform(-1.5, 1.5, 2)), B.CUBE / 2) for c, p in at.items()}, held=_slightly(rng))
        T = drawn.camera(3)
    finally:
        drawn.close()
    rgb = rough(rgb, rng)
    grid, f = G.find(rgb, F.turned(T, np.r_[rng.normal(0, math.radians(1.5), 3), rng.normal(0, .010, 3)]), hidden=hide)
    assert grid.parts.replace(G.MIDDLE, "") == parts and np.linalg.norm(f.T[:3, 3] - T[:3, 3]) < 0.008
    seen = F.inside(rgb, grid, f, hide)
    assert seen == {p: "" for p in B.POCKETS} | dict.fromkeys(at.values(), "orange")
    assert reset.loose(SimpleNamespace(rgb=rgb, found=f, seen=seen, seat=3), (), grid.parts) == []


@draws
@pytest.mark.parametrize("piece, seat, k", [("B", 4, 0), ("C", 3, 0), ("D", 3, 2)])
def test_a_piece_partly_in_the_cubes_orange(monkeypatch, piece, seat, k):
    """Three pieces, hardly an edge to be seen on one of them: by its edges alone it passed for bare paper in 15 of 72 pictures like these, and then straight cubes
    for crooked ones."""
    from edwin_real.pretendcam import Drawn, _slightly, rough, standing

    orange_on_top(monkeypatch, "BCD", piece, part=True)
    rng, hide, drawn = np.random.default_rng(10 * seat + k), fingers.hidden(look.OPEN), Drawn()
    mine = [p for p in B.POCKETS if G.piece_of(p) == piece]
    spots = [*map(str, rng.permutation(mine)[:3]), *map(str, rng.permutation([p for p in B.POCKETS if p not in mine])[:5])]
    try:
        rgb = drawn.photo(seat, standing(), {f"orange{n}": (*B.POCKETS[p], B.CUBE / 2) for n, p in enumerate(spots, 1)}, held=_slightly(rng))
        T = drawn.camera(seat)
    finally:
        drawn.close()
    rgb = rough(rgb, rng)
    grid, f = G.find(rgb, F.turned(T, np.r_[rng.normal(0, math.radians(1.5), 3), rng.normal(0, .010, 3)]), hidden=hide)
    seen = F.inside(rgb, grid, f, hide)
    photo = SimpleNamespace(rgb=rgb, found=f, seen=seen, seat=seat)
    assert grid.parts.replace(G.MIDDLE, "") == "BCD" and seen == {p: "" for p in B.POCKETS} | dict.fromkeys(spots, "orange")
    assert reset.loose(photo, (), grid.parts) == [] and photo.odd == piece


@draws
@pytest.mark.parametrize("seat, pockets", [(4, "D3 B4"), (2, "D2 2-2")])
def test_the_tabs_and_the_glow_are_no_crooked_cube(monkeypatch, seat, pockets):
    """As in the photos of 2 January 2027: the orange piece's puzzle tabs reach into the next piece, and the white walls around a cube glow in its colour."""
    from PIL import Image, ImageDraw

    from edwin_real.pretendcam import Drawn, _slightly, rough, standing

    orange_on_top(monkeypatch, G.WHOLE, "C")
    rng, hide, drawn, spots = np.random.default_rng(seat), fingers.hidden(look.OPEN), Drawn(), pockets.split()
    try:
        rgb = drawn.photo(seat, standing(), {f"orange{n}": (*B.POCKETS[p], B.CUBE / 2) for n, p in enumerate(spots, 1)}, held=_slightly(rng))
        T = drawn.camera(seat)
    finally:
        drawn.close()
    size, (wide, deep) = (rgb.shape[1], rgb.shape[0]), G.TAB
    f, glow, tabs, cubes = F.find(rgb, F.Grid("connect5"), T, hidden=hide), *(Image.new("1", size) for _ in range(3))
    for p in spots:
        ImageDraw.Draw(glow).polygon(G.mouth(f, size, p, 1.0), fill=1)
        ImageDraw.Draw(cubes).polygon(G.outline(f, size, B.POCKETS[p], 0.0), fill=1)
    for x in G.TABS:                                                 # C is the piece A, turned by half a turn
        ImageDraw.Draw(tabs).polygon(G._flat(f, size, [(x - wide, -H), (x + wide, -H), (x + wide, deep - H), (x - wide, deep - H)], B.GRID_HIGH), fill=1)
    glow, tabs, cubes = map(np.asarray, (glow, tabs, cubes))
    top = np.median(rgb[F.colours(rgb) == 1], 0)
    rgb = np.where((tabs & ~cubes)[..., None], top, np.where((glow & ~cubes)[..., None], 0.45 * rgb + 0.55 * top, rgb)).astype(np.uint8)
    rgb = rough(rgb, rng)
    grid, f = G.find(rgb, F.turned(T, np.r_[rng.normal(0, math.radians(1.0), 3), rng.normal(0, .006, 3)]), hidden=hide)
    photo = SimpleNamespace(rgb=rgb, found=f, seen=G.inside(rgb, grid, f, hide), seat=seat)
    assert grid.parts == G.WHOLE and photo.seen == {p: "" for p in B.POCKETS} | dict.fromkeys(spots, "orange")
    assert reset.loose(photo, (), grid.parts) == [] and photo.odd == "C"
    with monkeypatch.context() as m:
        m.setattr(G, "TABS", ())
        assert [x.at for x in reset.loose(photo, (), grid.parts)] == [B.POCKETS[spots[0]]]
    monkeypatch.setattr(reset, "CROOKED", 10.0)
    assert reset.loose(photo, (), grid.parts) == []
    monkeypatch.setattr(reset, "GLOW", -9.0)
    assert {x.at for x in reset.loose(photo, (), grid.parts)} == {B.POCKETS[p] for p in spots if G.piece_of(p) != "C"}          # on orange plastic a glow is no news


@draws
@pytest.mark.parametrize("seat, pocket, side", [(3, "E1", 90), (2, "C4", 270), (4, "1-3", 180)])
def test_one_side_up_is_seen_by_one_camera_alone(seat, pocket, side):
    """The least crooked there is, a cube with one side 7 mm up on the grid, toward the side that hides it best from that arm."""
    from edwin_real.pretendcam import _slightly, rough, standing

    rng, hide, drawn = np.random.default_rng(seat), fingers.hidden(look.OPEN), Tilted("connect5")
    try:
        at, drawn.turns["orange1"] = crooked(pocket, "edge", side)
        rgb = drawn.photo(seat, standing(), {"orange1": at, "blue1": (*B.POCKETS["A3"], B.CUBE / 2)}, held=_slightly(rng))
        T = drawn.camera(seat)
    finally:
        drawn.close()
    rgb = rough(rgb, rng)
    f = F.find(rgb, F.Grid("connect5"), T, hidden=hide)
    photo = SimpleNamespace(rgb=rgb, found=f, seen=G.inside(rgb, F.Grid("connect5"), f, hide), seat=seat)
    assert [(x.near()[0], x.words()) for x in reset.loose(photo)] == [(pocket, f"an orange cube stands crooked in {pocket}")]


@draws
def test_cubes_in_a_row_are_no_piece(monkeypatch):
    """Three orange cubes that lie in a row on bare paper are as long as the rib between two rows of pockets. But a piece there wouldn't fit, and they're told."""
    from edwin_real.pretendcam import Drawn, _slightly, rough, standing

    lies(monkeypatch, "BCD")
    rng, hide, drawn = np.random.default_rng(5), fingers.hidden(look.OPEN), Drawn()
    try:
        rgb = drawn.photo(3, standing(), {f"orange{n}": (-60 + 35.3 * (n - 2), 90.0, B.CUBE / 2) for n in (1, 2, 3)}, held=_slightly(rng))
        T = drawn.camera(3)
    finally:
        drawn.close()
    rgb = rough(rgb, rng)
    grid, f = G.find(rgb, T, hidden=hide)
    assert grid.parts.replace(G.MIDDLE, "") == "BCD"
    off = reset.loose(SimpleNamespace(rgb=rgb, found=f, seen=F.inside(rgb, grid, f, hide), seat=3), (), grid.parts)
    assert [math.dist(x.at, (-60, 90)) < 10 for x in off] == [True]
    monkeypatch.setattr(G, "NEARLY", 0.5)
    assert "A" in G.find(rgb, T, hidden=hide)[0].parts                  # by the colour alone it would be one


@draws
@pytest.mark.parametrize("seat, parts, off", [(3, "ABCD", (1.4, -0.6, -0.85)), (4, "ABCD", (-1.6, 1.2, 0.5)), (2, "BCD", (0.8, 1.5, 0.9))])
def test_a_sheet_that_came_out_smaller(monkeypatch, seat, parts, off):
    """As on 2 January 2027: 94.17 % of its size, the grid put down by eye. In the outer pockets white paper shows beside the grey. Taken for a whole sheet, no grid is
    found; taken to lie right under the grid, the camera is 2 cm off and a pocket can be read wrong."""
    from edwin_real.pretendcam import Drawn, _slightly, rough, standing

    lies(monkeypatch, parts + G.MIDDLE)
    small_sheet(monkeypatch, 0.9417, off)
    monkeypatch.setattr(reset, "printed", lambda: 0.9417)
    rng, hide, drawn = np.random.default_rng(seat), fingers.hidden(look.OPEN), Drawn()
    spots = dict(zip(map(str, rng.permutation([p for p in B.POCKETS if G.piece_of(p) in parts])), ["orange"] * 6 + ["blue"] * 3))
    try:
        rgb = drawn.photo(seat, standing(), {f"{c}{n}": (*B.POCKETS[p], B.CUBE / 2) for n, (p, c) in enumerate(spots.items(), 1)}, held=_slightly(rng))
        T = drawn.camera(seat)
    finally:
        drawn.close()
    rgb, near = rough(rgb, rng), F.turned(T, np.r_[rng.normal(0, math.radians(1.5), 3), rng.normal(0, .010, 3)])
    grid, f = G.find(rgb, near, hidden=hide, paper=0.9417)
    assert grid.parts == "".join(p for p in G.WHOLE if p in parts + G.MIDDLE)
    assert np.abs(np.subtract((1000 * grid.lies[0], 1000 * grid.lies[1], 5 * math.degrees(grid.lies[2])), (*off[:2], 5 * off[2]))).max() < 1.0              # mm, mm, fifths of a degree
    assert np.linalg.norm(f.T[:3, 3] - T[:3, 3]) < 0.008
    seen = G.inside(rgb, grid, f, hide)
    assert seen == {p: "" for p in B.POCKETS} | spots
    assert reset.loose(SimpleNamespace(rgb=rgb, found=f, seen=seen, seat=seat), (), grid.parts) == []
    if parts == "ABCD":
        try:
            assert F.find(rgb, F.Grid(), near, hidden=hide, most=F.LOOSE).met < 0.75                        # as a sheet of the right size
        except F.NotFound:
            pass


@draws
def test_a_whole_turn_on_a_smaller_sheet(tmp_path, monkeypatch, capsys):
    """The photo, the LLM's call, the move, the reset, with the sheet of 2 January under the grid."""
    small_sheet(monkeypatch, 0.9417, (1.4, -0.6, -0.85))
    (tmp_path / "paper.json").write_text('{"size": 0.9417}')
    whole_turn(tmp_path, monkeypatch, capsys, 3, "waiting", 3)


@draws
def test_the_table_of_2_january(tmp_path, monkeypatch, capsys):
    """As it was at the real arms: the smaller sheet, the grid put down by eye, one piece partly orange, orange cubes in every row, and only arm 4 has power. Its player's
    turn, and then the cube goes back to the pocket it was taken from."""
    orange_on_top(monkeypatch, "ABCDM", "C", part=True)
    small_sheet(monkeypatch, 0.9417, (1.3, 0.0, -0.85))
    (tmp_path / "paper.json").write_text('{"size": 0.9417}')
    at = dict(zip((f"orange{n}" for n in range(1, 11)), ("2-1", "2-2", "2-3", "3-1", "3-2", "3-3", "1-1", "1-2", "4-1", "4-3")))
    with Lab(tmp_path, monkeypatch, at=at) as lab:
        lab.marked()
        gone(lab, monkeypatch, 2, 3)
        monkeypatch.setattr(turn, "typed", Typist())
        with Standin(seed=3) as server:
            line = f"turn 4 --model good --models {models(tmp_path, server.address)} --no-page --go --reset"
            assert lab.edwin(f"{line} --any-row --out {(tmp_path / 'a').as_posix()}") == 0
            said, one = capsys.readouterr().out, rows(tmp_path / "a", "turn")[0]
            assert one["outcome"] == "placed" and one["moved"]["arm"] == 4 and one["moved"]["start"] in ("4-1", "4-3") and one["after"]["agrees"] is True
            assert "ALL HOME: 10 cubes, each in a pocket of a row, after 1 move." in said and lab.cubes.where() == at


@draws
def test_a_white_cube_is_no_empty_pocket(monkeypatch):
    from edwin_real.pretendcam import Drawn, _slightly, rough, standing

    small_sheet(monkeypatch, 0.9417, (1.3, 0.0, -0.85))
    monkeypatch.setattr(scene, "BLUE", (0.93, 0.92, 0.90))                                         # the blue cube is the white one here
    rng, hide, drawn = np.random.default_rng(4), fingers.hidden(look.OPEN), Drawn()
    try:
        rgb = drawn.photo(4, standing(), {"orange1": (*B.POCKETS["4-1"], B.CUBE / 2), "blue1": (*B.POCKETS["4-2"], B.CUBE / 2), "blue2": (*B.POCKETS["C4"], B.CUBE / 2)}, held=_slightly(rng))
        T = drawn.camera(4)
    finally:
        drawn.close()
    rgb = rough(rgb, rng)
    grid, f = G.find(rgb, T, hidden=hide, paper=0.9417)
    assert G.inside(rgb, grid, f, hide) == {p: "" for p in B.POCKETS} | {"4-1": "orange", "4-2": None, "C4": None}


@draws
def test_a_grid_that_seems_too_low_may_be_the_lens(tmp_path, monkeypatch, capsys):
    """Its marks have the arm 4 cm higher than its picture: that's refused, and as the camera hasn't said its own lens, that's named too."""
    with Lab(tmp_path, monkeypatch, at={"orange1": "4-1"}) as lab:
        lab.marked()
        p = place.Place.load(str(tmp_path / "place_4.json"))
        p.pos = p.pos + [0.0, 0.0, 0.044]
        p.save(str(tmp_path / "place_4.json"))
        with contextlib.suppress(SystemExit):
            assert lab.edwin(f"turn photo 4 --out {(tmp_path / 'a').as_posix()} --no-page") != 0
        said = capsys.readouterr()
        assert "Or it's the lens" in said.out + said.err


@draws
def test_it_says_when_the_grid_lies_off_the_sheets_marks(tmp_path, monkeypatch, capsys):
    """The arms touched the sheet's own marks, then the grid was put down a degree off: they would put cubes down on its walls. What the cameras say of the marks is meant then."""
    small_sheet(monkeypatch, 0.9417, (1.0, 0.5, 1.0))
    (tmp_path / "paper.json").write_text('{"size": 0.9417}')
    with Lab(tmp_path, monkeypatch, at={"orange1": "3-1"}) as lab:
        lab.marked()
        p, words = place.Place.load(str(tmp_path / "place_3.json")), "The grid doesn't lie on the sheet as it did for the marks of arm"
        assert lab.edwin(f"turn photo 3 --out {(tmp_path / 'a').as_posix()} --no-page") == 0 and words not in capsys.readouterr().out                                 # pretend marks: the grid's own
        p.marks = {k: np.zeros(3) for k in place.points(3)}
        p.save(str(tmp_path / "place_3.json"))
        assert lab.edwin(f"turn photo 3 --out {(tmp_path / 'b').as_posix()} --no-page") == 0
        assert re.search(words + r" 3: pockets are up to [56] mm from where they look for them\. Straighten the grid", capsys.readouterr().out)
        c, n = math.cos(math.radians(1.0)), math.sin(math.radians(1.0))
        place.marks_seen({k: [0.9417 * (c * x - n * y) + 1.0, 0.9417 * (n * x + c * y) + 0.5] for k, (x, y) in sheet.MARKS.items()})                                  # seen by the cameras, as they lie
        assert np.allclose(G.lying(), (0.0010, 0.0005, math.radians(1.0)), atol=2e-5)
        p.marks = {k: np.zeros(3) for k in place.corners(3)}
        p.save(str(tmp_path / "place_3.json"))
        assert lab.edwin(f"turn photo 3 --out {(tmp_path / 'b2').as_posix()} --no-page") == 0 and words not in capsys.readouterr().out
        (tmp_path / "paper.json").unlink()                       # nobody said that it came out smaller: it finds no grid, or pieces of one
        lab.edwin(f"turn photo 3 --out {(tmp_path / 'c').as_posix()} --no-page")
        assert "./edwin paper" in capsys.readouterr().out and not any(sent(lab).values())


@draws
def test_a_whole_turn_on_half_a_grid(tmp_path, monkeypatch, capsys):
    """Arm 3, an orange cube in its row, the two pieces on its side; the LLM may name any cell, a bare one too. Then the reset."""
    lies(monkeypatch, "AB")
    said = []
    real = capsys.readouterr
    monkeypatch.setattr(capsys, "readouterr", lambda: said.append(real()) or said[-1])
    whole_turn(tmp_path, monkeypatch, capsys, 3, "waiting", 3)
    assert "the grid's pieces between arms 4 and 3 and between arms 3 and 1 are there; the rest of the board is bare paper" in said[0].out


@draws
@pytest.mark.parametrize("parts, at", [("AB", "A3"), ("BC", "B4")])
def test_a_reset_by_itself_on_half_a_grid(tmp_path, monkeypatch, capsys, parts, at):
    """It isn't told which game's grid lies there. On half a grid the one with its lids seemed to fit, a centimetre off, and a straight cube passed for a crooked one."""
    lies(monkeypatch, parts)
    with Lab(tmp_path, monkeypatch, at={"orange1": at}) as lab:
        lab.marked()
        take = lab.eyes.take

        def only_3(seat, wait=0.0):
            if seat != 3:
                raise CameraError(f"camera {seat}: not plugged in")
            return take(seat, wait)

        lab.eyes.take = only_3
        assert lab.edwin("reset") == 0
        said = capsys.readouterr().out
        assert G.in_words(parts) in said and f"1. the orange cube from {at} to " in said and not any(sent(lab).values())


@draws
@pytest.mark.parametrize("game, at", [("connect5", {"orange1": "C3", "blue1": "A3"}), ("meeting", {"orange1": "B2", "blue1": "D4"})])
def test_a_reset_by_itself_on_a_smaller_sheet(tmp_path, monkeypatch, capsys, game, at):
    """It isn't told which game's grid lies there, and the one with its nine lids always fits a little better: it's the same with nine pockets less. So a straight cube
    in C3 passed for a crooked one."""
    small_sheet(monkeypatch, 0.9417, (1.4, -0.6, -0.85))
    (tmp_path / "paper.json").write_text('{"size": 0.9417}')
    lids, real = [], reset.loose
    monkeypatch.setattr(reset, "loose", lambda photo, under=(), parts=G.WHOLE: lids.append(set(under)) or real(photo, under, parts))
    with Lab(tmp_path, monkeypatch, game, at=at) as lab:
        lab.marked()
        assert lab.edwin("reset") == 0
        said = capsys.readouterr().out
        assert all(f" cube from {p} to " in said for p in at.values()) and "THE MOVES: 2" in said and not any(sent(lab).values())
        assert lids == [set(B.LIDS) if game == "meeting" else set()] * 3


@draws
def test_a_piece_in_the_cubes_own_orange(tmp_path, monkeypatch, capsys):
    """Three pieces, one of them orange on top, as on 1 January 2027. The plastic isn't taken for cubes: the two come home. One that lies on its rib is still
    found, and nothing moves."""
    orange_on_top(monkeypatch, "BCD", "D")
    with Lab(tmp_path, monkeypatch, at={"orange1": "B2", "orange2": "C4"}) as lab:
        lab.marked()
        monkeypatch.setattr(turn, "typed", Typist())
        assert lab.edwin(f"reset --go --out {(tmp_path / 'a').as_posix()}") == 0
        said = capsys.readouterr().out
        assert "ALL HOME: 2 cubes" in said and "The plastic between arms 2 and 4 has the cubes' colour" in said and "nothing moves" not in said.lower()
        x, y = B.POCKETS["B2"]
        lab.cubes.at["orange1"], before = np.array([x, y + B.PITCH / 2, B.GRID_HIGH + B.CUBE / 2]), sent(lab)
        assert lab.edwin(f"reset --go --yes --out {(tmp_path / 'b').as_posix()}") == 1
        assert "nothing moves: an orange cube lies beside B" in capsys.readouterr().out and sent(lab) == before


@draws
def test_on_bare_wood_it_says_what_is_missing(tmp_path, monkeypatch, capsys):
    """Two pieces on the table without the sheet, as on 1 January: brown in every pocket. It finds nothing, moves nothing, and says what to look at."""
    lies(monkeypatch, "AB")
    monkeypatch.setattr(scene, "paper", lambda signs, scale=3.0: np.full((60, 60, 3), (74, 46, 34), np.uint8))
    with Lab(tmp_path, monkeypatch, at={"orange1": "3-1"}) as lab:
        lab.marked()
        assert lab.edwin(f"turn photo 3 --out {(tmp_path / 'out').as_posix()} --no-page") == 1
        said = capsys.readouterr().out
        assert "Is the sheet under it, with its grey squares?" in said and "./edwin light, once the sheet and the grid lie there" in said and not any(sent(lab).values())


@long
@draws
@pytest.mark.parametrize("parts, arm, others_are, seed", [("AB", 3, "folded", 4), ("BM", 3, "waiting", 13), ("CD", 2, "waiting", 2), ("AD", 4, "folded", 5), ("", 3, "waiting", 7)])
def test_a_whole_turn_on_other_parts(tmp_path, monkeypatch, capsys, parts, arm, others_are, seed):
    lies(monkeypatch, parts)
    whole_turn(tmp_path, monkeypatch, capsys, arm, others_are, seed)
