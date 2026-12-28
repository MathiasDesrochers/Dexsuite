"""The arms' own views without the sim: the geometry, the places' visibility rules, and the sheet's layout."""

import math

import numpy as np
import pytest

from edwin_game.board import stand_in
from edwin_sim import armview as V


def camera(pos, at):
    """A camera at ``pos`` looking at ``at``, its up toward +y."""
    pos, at = np.asarray(pos, float), np.asarray(at, float)
    f = (at - pos) / np.linalg.norm(at - pos)
    side = np.cross(f, (0.0, 1.0, 0.0))
    side /= np.linalg.norm(side)
    return V.rigid(np.column_stack([side, np.cross(side, f), -f]), pos)


def test_to_pixels_puts_what_it_looks_at_in_the_middle():
    T = camera((0.0, -0.3, 0.7), (0.0, 0.05, 0.0))
    uv, z = V.to_pixels(T, [[0.0, 0.05, 0.0], [0.05, 0.05, 0.0], [0.0, 0.15, 0.0]])
    assert np.allclose(uv[0], (960, 540)) and z[0] == pytest.approx(math.hypot(0.35, 0.7))
    assert uv[1][0] > 960 and uv[2][1] < 540                      # right is right, far is up


def test_hull_area():
    assert V.hull_area([(0, 0), (2, 0), (2, 3), (0, 3), (1, 1)]) == pytest.approx(6.0)


@pytest.mark.parametrize("robot", ["so_101", "gen3_lite"])
def test_shows_says_what_is_in_front_and_what_is_off_the_picture(robot):
    t = stand_in("tictactoe", {"robot": robot})
    v = V.Views()
    v.t = t

    class Ent:
        def __init__(self, i):
            self.idx = i

    for i, p in enumerate(t.pieces.values()):
        p.ent = Ent(i + 1)
    T, res = camera((0.0, 0.0, 1.8), (0.0, 0.0, 0.0)), (400, 400)
    fov = 2 * math.degrees(math.atan(t.L.TABLE_SIZE / 2 / 1.8))
    far = np.full(res[::-1], 1.8)                                 # nothing on the table
    pieces, places = v.shows(T, far, np.full(res[::-1], -1), fov)
    assert not any(ok for _, ok in pieces.values())
    assert all(places[p][1] for p in ("A1", "B2", "C3"))
    near = far.copy()
    near[:, :200] = 1.0                                           # something over the left half of the picture
    _, places = v.shows(T, near, np.full(res[::-1], -1), fov)
    assert not places["B1"][1] and places["B3"][1]
    _, places = v.shows(T, far, np.full(res[::-1], -1), fov / 12)  # only the middle fits
    assert places["B2"][1] and not places["A1"][1]
    for p in t.pieces.values():
        p.ent = None


def test_the_four_seats_of_the_gen3_lite_are_the_same_table_turned():
    from edwin_sim.lookfind import seen_from

    for scene in ("shape", "tictactoe", "tictactoe4", "connect4"):
        t = stand_in(scene, {"robot": "gen3_lite"})
        seats = {a: seen_from(t, a) for a in (1, 2, 3, 4)}
        key = lambda pts: sorted(np.round(np.abs(np.asarray(pts)), 4).tolist())      # left and right may swap
        for a in (2, 3, 4):
            for k in (0, 1):
                assert key(seats[a][k]) == key(seats[1][k]), (scene, a)
            assert len(seats[a][2]) == len(seats[1][2])


def test_sheet_puts_each_picture_on_its_arm_s_side():
    from edwin_sim.sheet import compose

    c = {1: (250, 10, 10), 2: (10, 250, 10), 3: (10, 10, 250), 4: (250, 250, 10)}
    own = {a: np.full((108, 192, 3), rgb, np.uint8) for a, rgb in c.items()}
    im = np.asarray(compose(np.full((160, 160, 3), 128, np.uint8), own, {a: ("red", rgb) for a, rgb in c.items()},
                            None, "Test", ""))
    h, w = im.shape[:2]
    at = {1: (w // 2, h - h // 8), 2: (w // 8, h // 2), 3: (w // 2, h // 8), 4: (w - w // 8, h // 2)}
    for a, (x, y) in at.items():
        assert tuple(im[y, x]) == c[a]
    assert tuple(im[h // 2, w // 2]) == (128, 128, 128)


def test_put_fills_a_column_in_the_order_given():
    from edwin_sim.viewcheck import put

    t = stand_in("connect4", {"robot": "gen3_lite"})

    class Ent:
        def set_pos(self, p):
            self.pos = p

        def set_quat(self, q):
            pass

        def zero_all_dofs_velocity(self):
            pass

    was = {p: (pc.ent, pc.pos.copy()) for p, pc in t.pieces.items()}
    t._initial = {p: (pc.pos.copy(), np.array([1.0, 0, 0, 0])) for p, pc in t.pieces.items()}
    for pc in t.pieces.values():
        pc.ent = Ent()
    put(t, {"O9": "c2", "X4": "c2", "O1": "c2"})                  # not the order they are built in
    assert t.pieces["O9"].ent.pos[2] < t.pieces["X4"].ent.pos[2] < t.pieces["O1"].ent.pos[2]
    for p, (e, pos) in was.items():
        t.pieces[p].ent, t.pieces[p].pos = e, pos
    del t._initial


def test_the_text_says_which_supply_slots_are_out_of_view(monkeypatch):
    """A piece out of view must not read as an empty slot, and the check has to notice when it does."""
    from types import SimpleNamespace

    from edwin_game import seats
    from edwin_sim import viewcheck as C

    t = stand_in("shape", {"robot": "gen3_lite"})
    board = {"red1": "C3", "red2": "s1_1", "yellow1": "s4_1", "yellow2": "s4_2", "blue1": "s2_3"}
    monkeypatch.setattr(V, "where", lambda _: dict(board))
    own = {p for p, pl in t.places.items() if pl.kind == "slot" and pl.owner == 1}
    spots = {p for p, pl in t.places.items() if pl.kind == "spot"}
    look = SimpleNamespace(arm=1, seen=spots | own | {"red1", "red2", "yellow1", "s4_1", "s4_3"}, rgb=np.zeros((4, 4, 3)), T=None)
    v = V.Views()
    v.t = t
    text = v.own_text(look)
    lines = text.splitlines()
    k = {s: i + 1 for i, s in enumerate(V.slots_of(t, 1)[4])}
    out = ", ".join(str(n) for n in sorted(set(k.values()) - {k["s4_1"], k["s4_3"]}))
    assert lines[-1].startswith("Not in your view: ") and "your own supply" not in lines[-1]
    assert "all of the supply of the arm on your left" in lines[-1] and "all of the supply of the arm across from you" in lines[-1]
    assert f"slots {out} of the supply of the arm on your right" in lines[-1]
    assert any(x.startswith("The supply of the arm on your right") and x.endswith(f"cubes on {k['s4_1']}.") for x in lines)
    everything = SimpleNamespace(arm=1, seen=set(t.places) | set(t.pieces))
    assert "Not in your view" not in v.own_text(everything)

    # the check itself (the colours taken as right: they need the picture)
    monkeypatch.setattr(C, "share_in", lambda *a: 1.0)
    monkeypatch.setattr(C, "hue_masks", lambda _: {c: None for c in ("red", "blue", "green", "yellow")})
    monkeypatch.setattr(V, "body_points", lambda _: None)
    monkeypatch.setattr(V, "to_pixels", lambda *a: (None, None))
    assert C.against_supplies(t, look, text, board) == []
    old = seats.describe("shape", 1, board, t.config, visible=look.seen)              # without the line
    assert {b.split(":")[0] for b in C.against_supplies(t, look, old, board)} == {"s4_2", "s2_3"}
    wrong = text.replace(f"cubes on {k['s4_1']}.", f"cubes on {k['s4_3']}.")
    assert {b.split(":")[0] for b in C.against_supplies(t, look, wrong, board)} == {"s4_1", "s4_3"}


def test_the_shared_text_has_the_discs_of_the_rack(monkeypatch):
    """``get_state`` says ``on: None`` for them."""
    import json
    from types import SimpleNamespace

    state = {"pieces": [{"id": "X1", "on": None}, {"id": "O1", "on": "s2_1"}, {"id": "X2", "on": None}]}
    monkeypatch.setattr(V, "where", lambda _: {"X1": "c4", "O1": "s2_1", "X2": None})
    v = V.Views()
    v.t = SimpleNamespace(get_state=lambda: state)
    on = {p["id"]: p["on"] for p in json.loads(v.get_view(1, "world_text")["text"])["pieces"]}
    assert on == {"X1": "c4", "O1": "s2_1", "X2": None}
