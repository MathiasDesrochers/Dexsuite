"""Only some of the grid's four pieces on the sheet (``partgrid.py``): which ones, by any arm's photo; then a whole turn and its reset on half a grid."""

import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import Lab, can_draw  # noqa: E402
from test_turn import long, whole_turn  # noqa: E402
from there import Typist, sent  # noqa: E402

from edwin_real import boardfind as F  # noqa: E402
from edwin_real import fingers, look, reset, turn  # noqa: E402
from edwin_real import partgrid as G  # noqa: E402
from edwin_real.webcam import CameraError  # noqa: E402
from fourarms import board as B  # noqa: E402
from fourarms import scene  # noqa: E402

draws = pytest.mark.skipif(not can_draw(), reason="this PC can't draw")
H, OUT, ARM = B.PITCH / 2, B.GRID["outline"]["out"], B.GRID["outline"]["arm"]


def whose(x: float, y: float) -> str:
    """The piece a place of the board belongs to."""
    if abs(x) < H and abs(y) < H:
        return G.MIDDLE
    return next(p for p, (u, v) in zip("ABCD", ((x, y), (-y, x), (-x, -y), (y, -x))) if u < H < v)


def pieces(parts: str) -> scene.Shape:
    """These pieces of the printed grid, where they belong; with none, a speck under the table."""
    low, mouth, wall, high = B.POCKET_LOW / 2, B.POCKET_MOUTH / 2, B.GRID["pocket"]["wall"], B.GRID_HIGH
    s, holes = scene.Shape(), np.array(list(B.POCKETS.values()))
    xs = sorted({-OUT, -ARM, ARM, OUT, -H, H, *(x + d * mouth for x, _ in B.POCKETS.values() for d in (-1, 1))})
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


def orange_on_top(monkeypatch, parts: str, piece: str):
    """As ``lies``, and the flat top of this piece has the cubes' own orange."""
    class Both(scene.Shape):
        def into(self, spec, name, scale=scene.MM):
            import mujoco

            super().into(spec, name, scale)
            top = pieces(piece)
            top.f = [f for f in top.f if all(top.v[i][2] == B.GRID_HIGH for i in f)]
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
