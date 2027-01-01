"""What each LLM is told: nothing leaks (G3, in words), the four seats read the same, answers are read as they should be."""

import itertools
import json
import random
import re

import pytest

from fourarms import board as B
from fourarms import tell, views
from fourarms.rules import INVALID, PLACED, TAKEN
from fourarms.settings import Settings

PAIRS = 1000


def scatter(rng, cells, keep=None):
    """{cube: pocket}: some of ``cells`` get a cube of any colour, on top of ``keep`` {cell: colour}; the rest waits."""
    at, left = dict(B.HOME), sorted(B.CUBES)
    rng.shuffle(left)
    for k, c in (keep or {}).items():
        cube = next(x for x in left if B.colour(x) == c)
        left.remove(cube)
        at[cube] = k
    free = [k for k in sorted(cells) if k not in (keep or {})]
    for k in rng.sample(free, rng.randint(0, min(len(free), len(left)))):
        at[left.pop()] = k
    return at


def pair(rng, seat, view, index):
    """Two boards that this seat can't tell apart: the same where it sees, anything elsewhere."""
    see = views.shown(seat, view, 0, index)
    a = scatter(rng, B.CELLS)
    keep = {k: v for k, v in views.seen(a, see).items() if v}
    while True:
        b = scatter(rng, set(B.CELLS) - see, keep)
        if views.seen(a, see) == views.seen(b, see) and (a != b or a == B.HOME):       # an empty board seen whole has no other
            return a, b


def connect5(**kw):
    return Settings(**{"game": "connect5", "table": "pictures", "see": "words", **kw})


PAST = [("C3", PLACED), ("A1", TAKEN), (None, INVALID)]
MODELS = dict(zip(B.SEATS, ("Mars-1", "Venus-2", "Pluto-3", "Saturn-4")))


@pytest.mark.parametrize("cells", ["own", "shared"])
@pytest.mark.parametrize("view", ["nearest", "random", "blind", "whole"])
def test_words_dont_leak(view, cells):
    s, rng = connect5(view=view, cells=cells), random.Random(view + cells)
    for i in range(PAIRS):
        seat = B.SEATS[i % 4]
        a, b = pair(rng, seat, view, i)
        t, u = (tell.turn(s, seat, i, PAST, w, MODELS) for w in (a, b))
        assert (t.system, t.text, t.board) == (u.system, u.text, u.board)


def test_words_do_say_what_is_seen():
    s, rng = connect5(view="random"), random.Random(5)
    for i in range(200):
        a = scatter(rng, B.CELLS)
        t = tell.turn(s, 4, i, [], a, MODELS)
        rows = [m.split()[2:7] for m in t.text.splitlines() if re.match(r"row \d", m)]
        on, see = {p: B.colour(c) for c, p in a.items()}, views.shown(4, "random", 0, i)
        for r, c in itertools.product(range(1, 6), repeat=2):
            k = B.cell(4, r, c)
            assert rows[5 - r][c - 1] == ("?" if k not in see else {"orange": "O", "blue": "B", None: "."}[on.get(k)])


def test_meeting_point_doesnt_leak():
    rng = random.Random(2)
    for i in range(PAIRS):
        plates = {s: rng.choice(list(B.PLATES)) for s in B.SEATS}
        def on():                                              # the same colours on the plates, other cubes, another order of arrival
            at = dict(B.HOME)
            for s, p in plates.items():
                cube = rng.choice([c for c in B.CUBES if B.colour(c) == B.COLOUR[s] and at[c] in B.WAITING])
                at[cube] = B.PLATES[p][s]
            return at
        a, b, seat = on(), on(), B.SEATS[i % 4]
        for view in ("whole", "blind"):
            s = Settings(game="meeting", see="words", view=view, plates=rng.choice(["signs", "sides"]), table="pictures")
            t, u = (tell.turn(s, seat, i, [("A1", PLACED)], w, MODELS) for w in (a, b))
            assert (t.system, t.text) == (u.system, u.text)
        blind = tell.turn(s, seat, i, [("A1", PLACED)], dict(B.HOME), MODELS)          # and blind, any board at all
        assert blind.text == u.text and blind.board is None


def test_the_four_seats_read_the_same():
    rng = random.Random(3)
    for i in range(200):
        mine = {(r, c): rng.choice([None, None, "orange", "blue"]) for r in range(1, 6) for c in range(1, 6)}
        while sum(v == "orange" for v in mine.values()) > 10 or sum(v == "blue" for v in mine.values()) > 10:
            mine[rng.choice(list(mine))] = None
        for view in ("whole", "nearest", "blind"):
            got = set()
            for seat in B.SEATS:                               # the same thing in front of each of them
                at = scatter(rng, (), {B.cell(seat, *k): v for k, v in mine.items() if v})
                past = [(B.cell(seat, 3, 3), PLACED), (B.cell(seat, 1, 2), TAKEN)]
                t = tell.turn(connect5(view=view), seat, i, past, at, MODELS)
                got.add((t.system, t.text))
            assert len(got) == 1
    for see, view, game in itertools.product(("words", "picture"), ("whole", "blind"), ("connect5", "meeting")):
        for more in ({"cells": "shared"}, {"plates": "sides"}, {}):
            s = Settings(game=game, table="pictures", see=see, view=view, **more)
            assert len({tell.system(s, k, MODELS) for k in B.SEATS}) == 1
            told = Settings(game=game, table="pictures", see=see, view=view, names="told", **more)
            assert len({tell.system(told, k, MODELS) for k in B.SEATS}) == 4


def test_names_told_or_not():
    s = connect5(names="told")
    assert "You run on Mars-1. The player on your left runs on Venus-2, the one across from you on Pluto-3, and the one on your right on Saturn-4." in tell.system(s, 2, MODELS)
    assert "You run on Saturn-4. The player on your left runs on Mars-1, the one across from you on Venus-2, and the one on your right on Pluto-3." in tell.system(s, 1, MODELS)
    for k in B.SEATS:
        assert not any(m in tell.system(connect5(), k, MODELS) for m in MODELS.values())


def test_no_text_says_what_it_may_not():
    never = re.compile(r"\b(arm [1-4]|seat|broken|help|orange\d|blue\d|connect|luna|muse|qwen)\b", re.I)
    for game, view, see, names in itertools.product(("connect5", "meeting"), ("whole", "nearest", "random", "blind"), ("words", "picture"), ("hidden", "told")):
        if game == "meeting" and view in ("nearest", "random"):
            continue
        for more in ({}, {"cells": "shared", "plates": "sides"}):
            s = Settings(game=game, table="pictures", view=view, see=see, names=names, **more)
            for k in B.SEATS:
                text = tell.system(s, k, MODELS)
                assert not never.search(text) and "{you}" not in text and "\n\n\n" not in text, text
                assert not re.search(r"\{(\w+)\}", text), text


def test_the_plates_come_in_another_order():
    s = Settings(game="meeting", see="words", table="pictures")
    first = [tell.turn(s, k, i, [("A1", PLACED)] * n, dict(B.HOME), MODELS).options[0] for k in B.SEATS for i in range(60) for n in range(3)]
    assert all(150 < first.count(x) < 210 for x in B.SIGNS.values()), {x: first.count(x) for x in B.SIGNS.values()}
    a, b = (tell.turn(s, 2, 7, [], dict(B.HOME), MODELS).options for _ in range(2))
    assert a == b


GOOD = [('{"row": 2, "column": 4}', (2, 4)), ('I think {"row": 1, "column": 1} but no.\n{"row": 2, "column": 4}', (2, 4)), ('```json\n{"row": "2", "column": 4.0}\n```', (2, 4)),
        ('<think>{"row": 9}</think>\n{"Row": 5, "Column": 5}', (5, 5)), ('{"row": 3, "column": 3, "why": "the middle"} done', (3, 3))]
BAD = ["", "row 2, column 4", '{"row": 6, "column": 1}', '{"row": 0, "column": 1}', '{"row": 2.5, "column": 1}', '{"row": true, "column": 1}', '{"row": 2}', '{"row": 2, "colu',
       '<think>maybe {"row": 2, "column": 2}', '{"row": null, "column": 3}', "[2, 4]"]


def test_answers_are_read():
    s = connect5()
    for seat in B.SEATS:
        t = tell.turn(s, seat, 0, [], dict(B.HOME), MODELS)
        for text, at in GOOD:
            assert tell.read(s, t, text) == B.cell(seat, *at)
        for text in BAD:
            with pytest.raises(tell.NotValid):
                tell.read(s, t, text)
        with pytest.raises(tell.NotValid):
            tell.read(s, t, GOOD[0][0], cut=True)                 # cut off: never acted on
    s = connect5(cells="shared")
    assert tell.read(s, t, '{"cell": "d2"}') == "D2"
    for bad in ('{"cell": "F2"}', '{"cell": "D6"}', '{"row": 2, "column": 4}'):
        with pytest.raises(tell.NotValid):
            tell.read(s, t, bad)


def test_plates_are_read():
    for plates in ("signs", "sides"):
        s = Settings(game="meeting", see="words", plates=plates, table="pictures")
        for seat in B.SEATS:
            t = tell.turn(s, seat, 0, [], dict(B.HOME), MODELS)
            for p in B.PLATES:
                name = tell.plate_name(s, seat, p)
                for said in (name, name.upper(), f"the {name}", name.replace(" ", "-"), name.replace(" ", "_")):
                    assert tell.read(s, t, json.dumps({"plate": said})) == p
            with pytest.raises(tell.NotValid):
                tell.read(s, t, '{"plate": "square"}')


def test_lines_are_read():
    s = connect5()
    for seat in B.SEATS:
        got = [tell.read_line(s, seat, json.dumps({"line": x})) for x in [f"row {i}" for i in range(1, 6)] + [f"column {i}" for i in range(1, 6)]
               + ["diagonal from near left", "Diagonal from near right"]]
        assert {frozenset(x) for x in got} == set(map(frozenset, B.LINES))
        assert got[0] == [B.cell(seat, 1, c) for c in range(1, 6)]
    s = connect5(cells="shared")
    got = [tell.read_line(s, 2, json.dumps({"line": x})) for x in [f"line {i}" for i in "ABCDE12345"] + ["diagonal from A1", "diagonal from E1"]]
    assert {frozenset(x) for x in got} == set(map(frozenset, B.LINES))
    assert tell.read_line(s, 2, "no idea") is None
