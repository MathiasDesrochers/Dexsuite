"""The drawn pictures: what a view hides is hidden to the last pixel (G3), and what it shows can be read by colour alone (G4).

``FOURARMS_FULL=1`` runs the full numbers (100 pairs a view, 200 boards); without it a tenth, so that the tests stay quick.
"""

import os
import random

import numpy as np
import pytest

from fourarms import board as B
from fourarms import tell, views
from fourarms.rules import PLACED
from fourarms.settings import Settings
from fourarms.tests.test_told import MODELS, PAST, pair, scatter

FULL = bool(os.environ.get("FOURARMS_FULL"))
PAIRS, BOARDS = (100, 200) if FULL else (10, 20)


@pytest.fixture(scope="module", params=["connect5", "meeting", "meeting-sides"])
def paint(request):
    from fourarms.drawn import Painter

    game = request.param.split("-")[0]
    try:
        return game, request.param, Painter.of(game, request.param == "meeting", False)
    except SystemExit as e:
        pytest.skip(str(e))


@pytest.mark.parametrize("view", ["whole", "nearest", "random"])
def test_pictures_dont_leak(paint, view):
    game, _, p = paint
    if game == "meeting":
        pytest.skip("Meeting point has its own test")
    rng, same = random.Random(view), 0
    for i in range(PAIRS):
        seat = B.SEATS[i % 4]
        cells = ("own", "shared")[i // 4 % 2]
        s = Settings(game=game, table="pictures", view=view, cells=cells)
        a, b = pair(rng, seat, view, i)
        t, u = (tell.turn(s, seat, i, PAST, w, MODELS, p.look(seat, w)) for w in (a, b))
        assert t.text == u.text and t.system == u.system
        assert (t.image == u.image).all(), f"{(t.image != u.image).any(-1).sum()} pixels differ, seat {seat}, {a} {b}"
        same += (p.look(seat, a).image == p.look(seat, b).image).all()
    assert same < PAIRS / 2                                    # the camera's own pictures did differ: the covers did it


def test_meeting_point_pictures_dont_leak(paint):
    """The same colours on the plates, other cubes of those colours, others waiting: the same picture."""
    game, kind, p = paint
    if game != "meeting":
        pytest.skip("for Meeting point")
    rng = random.Random(2)
    s = Settings(game=game, table="pictures", plates="signs" if kind == "meeting" else "sides")
    for i in range(PAIRS):
        plates, seat = {k: rng.choice(list(B.PLATES)) for k in B.SEATS}, B.SEATS[i % 4]
        both = []
        for _ in range(2):
            at = dict(B.HOME)
            for k, plate in plates.items():
                at[rng.choice([c for c in B.CUBES if B.colour(c) == B.COLOUR[k] and at[c] in B.WAITING])] = B.PLATES[plate][k]
            both.append(tell.turn(s, seat, i, [("A1", PLACED)], at, MODELS, p.look(seat, at)))
        assert both[0].text == both[1].text and (both[0].image == both[1].image).all()


def test_a_blind_seat_gets_no_picture(paint):
    game, _, p = paint
    s = Settings(game=game, table="pictures", view="blind")
    assert tell.turn(s, 2, 0, [], dict(B.HOME), MODELS, p.look(2, B.HOME)).image is None


def test_colours_read_every_visible_cell(paint):
    """What the LLM gets, covers and numbers on it, read by a program that only knows orange and blue and where the camera is."""
    game, kind, p = paint
    rng, read, wrong = random.Random(4), 0, []
    spots = B.CELLS if game == "connect5" else [k for q in B.PLATES.values() for k in q.values()]
    for i in range(BOARDS):
        at = scatter(rng, spots)
        for seat in B.SEATS:
            view = rng.choice(["whole", "nearest", "random"]) if game == "connect5" else "whole"
            s = Settings(game=game, table="pictures", view=view, plates="sides" if kind == "meeting-sides" else "signs")
            t = tell.turn(s, seat, i, [], at, MODELS, p.look(seat, at))
            got, true = views.read_colours(t.image, t.camera, t.cells), views.seen(at, t.cells)
            read += len(true)
            wrong += [(i, seat, k, got[k], true[k]) for k in true if got[k] != true[k]]
    print(f"{kind}: {read} cells read in {4 * BOARDS} pictures, {len(wrong)} wrong")
    assert not wrong, wrong[:5]


def test_the_four_seats_see_alike(paint):
    """The same board in front of each of them: the same picture, all of it, but for a pixel here and there along an edge."""
    game, kind, p = paint
    if kind != "connect5":
        pytest.skip("one game is enough")
    mine = {(1, 2): "orange", (2, 4): "blue", (4, 1): "orange", (5, 5): "blue", (3, 3): "orange"}
    got = []
    for seat in B.SEATS:
        at = scatter(random.Random(1), (), {B.cell(seat, *k): v for k, v in mine.items()})
        s = Settings(table="pictures")
        got.append(tell.turn(s, seat, 0, [], at, MODELS, p.look(seat, at)).image.astype(int))
    for g in got[1:]:
        d = np.abs(g - got[0])
        assert g.shape == got[0].shape and d.mean() < 2 and (d.max(-1) > 25).mean() < 0.03


def test_a_game_by_colours_alone(tmp_path, paint):
    from fourarms.log import games
    from fourarms.play import run
    from fourarms.replay import check

    game, kind, _ = paint
    done = run(Settings(game=game, table="pictures", team="colours", games=2, plates="sides" if kind == "meeting-sides" else "signs"), str(tmp_path), say=lambda *_: None)
    assert all(o["status"] == "finished" for o in done) and not any(check(g) for g in games(str(tmp_path)))
    if game == "connect5":
        assert all(o["success"] and o["taken"] == 0 for o in done)
