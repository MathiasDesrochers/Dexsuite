"""The reset (``reset.py``) and what a move that broke off leaves behind (``mend.py``), on the pretend lab. What takes minutes is behind EDWIN_LONG=1."""

import glob
import math
import os
import random
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import HANDS, RATE, Lab, can_draw  # noqa: E402
from there import FELT, Breaks, Judge, Person, Tilted, Typist, colours, crooked, ctrl_c, gone, killed, lies, moved, quat, sent, waits  # noqa: E402

from edwin_real import doctor, mend, others, pretend, reset, turn  # noqa: E402
from edwin_real.table import RealTable, colour_of  # noqa: E402
from fourarms import board as B  # noqa: E402
from fourarms import plan  # noqa: E402

long = pytest.mark.skipif(not os.environ.get("EDWIN_LONG"), reason="minutes long: EDWIN_LONG=1")
draws = pytest.mark.skipif(not can_draw(), reason="this PC can't draw")


def anywhere(game: str, seed: int, n: int | None = None) -> dict:
    """1 to 20 cubes in any pocket that isn't under a lid, also in rows of the other colour."""
    rng = random.Random(f"{game} {seed}")
    pockets = [p for p in B.POCKETS if not (game == "meeting" and p in B.LIDS)]
    n = rng.randint(1, 20) if n is None else n
    return dict(zip(rng.sample(list(B.CUBES), n), rng.sample(pockets, n)))


def played(at: dict, todo: list, hands, lids=()) -> dict:
    """The table after these steps, each one looked at: its cube is where it starts, its end is free, and an arm of ``hands`` reaches both."""
    at = dict(at)
    for x in todo:
        assert at[x.cube] == x.start and x.end not in at.values() and x.end not in lids, x
        assert any(plan.known(a, x.start, x.end) for a in hands), x
        at[x.cube] = x.end
    return at


# ---- who goes where, on paper
def test_the_moves_are_few():
    """One cube: one move, to the nearest pocket of its rows. A cube in the other colour's row, all the others home: one. Two in each other's places:
    three. Already home, anywhere in its rows: none."""
    todo = lambda at, **kw: reset.steps(at, **kw)[0]                                                          # noqa: E731
    assert [(x.cube, x.end) for x in todo({"orange1": "C1"})] == [("orange1", "2-3")]
    assert len(todo({"blue1": "2-2"})) == 1 and len(todo({**B.HOME, "blue1": "C3"})) == 1
    assert len(todo({**B.HOME, "blue1": B.HOME["orange1"], "orange1": B.HOME["blue1"]})) == 3
    assert todo({"orange1": "3-4", "orange9": "2-1", "blue3": "1-5", "blue9": "4-4"}) == [] == todo(B.HOME)


def test_only_who_is_there():
    """One arm alone brings home what it can, and says what it can't. What nobody can read counts as full."""
    at = {"orange1": "1-1", "orange2": "C3", "blue1": "D4"}
    todo, stays = reset.steps(at, hands=(4,))
    home = played(at, todo, (4,))
    assert all(reset.is_home(c, p) for c, p in home.items() if c not in stays) and set(stays) == {"orange1"} and "no arm that's there reaches 1-1" in stays["orange1"]
    todo, stays = reset.steps({"orange1": "C1"}, unsure=[p for p in B.WAITING if p[0] in "23" and p != "3-5"])
    assert [x.end for x in todo][-1] == "3-5" and not stays


def test_any_row_will_do():
    """A table with one colour (2 January 2027: eleven orange cubes, three an arm): each is home where it waits, and the one that was played goes back to its pocket."""
    at, anywhere = {"orange1": "4-1", "orange2": "C2", "orange3": "1-3", "orange4": "2-1"}, {"rows": reset.ANY_ROW, "hands": (4,)}
    todo, stays = reset.steps(at, own={"orange2": "4-3"}, **anywhere)
    assert [(x.cube, x.end) for x in todo] == [("orange2", "4-3")] and not stays
    todo, stays = reset.steps(at, **anywhere)
    assert [(x.cube, x.end in B.WAITING) for x in todo] == [("orange2", True)] and not stays            # the nearest one it can reach
    assert reset.steps({c: p for c, p in at.items() if p != "C2"}, **anywhere) == ([], {})
    todo, stays = reset.steps(at, unsure=[p for p in B.WAITING if p not in at.values()], **anywhere)
    assert not todo and stays == {"orange2": "no free pocket of any row that an arm reaches"}


@pytest.mark.parametrize("game", ["connect5", "meeting"])
def test_any_table_comes_home_on_paper(game):
    lids = B.LIDS if game == "meeting" else ()
    for seed in range(300):
        at = anywhere(game, seed)
        todo, stays = reset.steps(at, lids=lids)
        home = played(at, todo, HANDS, lids)
        assert not stays and all(reset.is_home(c, p) for c, p in home.items()), (seed, at)
        assert len(todo) <= 2 * sum(not reset.is_home(c, p) for c, p in at.items()) + 1


@pytest.mark.parametrize("game", ["connect5", "meeting"])
def test_after_a_game_each_goes_back_to_its_own_pocket(game):
    """Who is who is known then, and it's one move each: nobody takes another one's pocket."""
    rng, cells = np.random.default_rng(3), [c for c in B.CELLS if c not in (B.LIDS if game == "meeting" else ())]
    for _ in range(150):
        out = rng.choice(B.CUBES, rng.integers(1, 11), replace=False)
        at = B.HOME | dict(zip(map(str, out), map(str, rng.permutation(cells))))
        todo, stays = reset.steps(at, lids=B.LIDS if game == "meeting" else (), own=True)
        assert not stays and {x.cube: x.end for x in todo} == {str(c): B.HOME[str(c)] for c in out} and len(todo) == len(out), at


# ---- T5: any table comes home
def comes_home(tmp_path, monkeypatch, capsys, game: str, at: dict):
    """The reset as typed, on a table nobody knows. Gives back how near the arms came, as the judge has it."""
    with Lab(tmp_path, monkeypatch, game, at=at) as lab:
        lab.marked()
        lab.stand_up()
        assert lab.edwin("arm1 --once --port 0") == 0
        judge, out = Judge(lab, monkeypatch), tmp_path / "out"
        monkeypatch.setattr(turn, "typed", Typist())
        capsys.readouterr()
        code, said = lab.edwin(f"reset --go --out {out.as_posix()}"), capsys.readouterr().out
        now = lab.cubes.where()
        assert code == 0 and f"ALL HOME: {len(at)} cube" in said, said
        assert now.keys() == at.keys() and all(reset.is_home(c, p) for c, p in now.items()), now
        assert "refused" not in said and "It looks again" not in said and all(waits(lab, n) for n in HANDS), said
        near = judge.nearest()
        with capsys.disabled():
            print(f"\n   {game}, {len(at)} cubes, {said.count(', about ') - 1} moves. The nearest: {near}", flush=True)
        assert near.get("a cube", (9,))[0] > 4, near                                                             # nothing pushed
        assert near.get("its own cube", (1,))[0] > 0, near                                                       # once it has let go it never touches it again
        assert near.get("an arm", (99,))[0] > 25 and near.get("arm 1", (999,))[0] > 100, near
        return near


@draws
def test_a_few_cubes_come_home(tmp_path, monkeypatch, capsys):
    comes_home(tmp_path, monkeypatch, capsys, "connect5", {"orange1": "C3", "blue1": "2-2", "orange6": "3-4"})


@long
@draws
@pytest.mark.parametrize("game, seed", [(g, k) for k in range(10) for g in ("connect5", "meeting")])
def test_any_table_comes_home(tmp_path, monkeypatch, capsys, game, seed):
    comes_home(tmp_path, monkeypatch, capsys, game, anywhere(game, seed, {0: 1, 1: 20}.get(seed)))


@draws
def test_it_looks_and_says_and_moves_nothing(tmp_path, monkeypatch, capsys):
    """Without --go, and with a no."""
    with Lab(tmp_path, monkeypatch, at={"orange1": "C3", "blue1": "2-2"}) as lab:
        lab.marked()
        assert lab.edwin(f"reset --out {(tmp_path / 'a').as_posix()}") == 0
        said = capsys.readouterr().out
        assert "THE MOVES: 2, about 70 s." in said and "this line has no --go" in said and not any(sent(lab).values())
        monkeypatch.setattr(turn, "typed", Typist("no"))
        assert lab.edwin(f"reset --go --out {(tmp_path / 'b').as_posix()}") == 1 and "somebody said no" in capsys.readouterr().out
        assert not any(sent(lab).values()) and lab.cubes.where() == {"orange1": "C3", "blue1": "2-2"}


@draws
def test_more_cubes_than_there_are(tmp_path, monkeypatch, capsys):
    """Eleven of a colour in the pictures: something is read wrong. Nothing moves."""
    with Lab(tmp_path, monkeypatch, at={"orange1": "C3"}) as lab:
        lab.marked()
        real = RealTable.see
        monkeypatch.setattr(RealTable, "see", lambda self, seats, keep=False: real(self, seats, keep) | {p: "orange" for p in list(B.CELLS)[:11]})
        assert lab.edwin(f"reset --go --yes --out {(tmp_path / 'a').as_posix()}") == 1
        assert "orange cubes, in " in capsys.readouterr().out and not any(sent(lab).values())


# ---- T6: what only a person can put right
def lying(lab, what: str):
    """Something no arm can take. Gives back what the reset should name."""
    lab.eyes.drawn.close()
    lab.eyes.drawn = Tilted("connect5")
    put = lambda c, *a: lies(lab.eyes, lab.cubes, c, *a)                                                     # noqa: E731
    x, y = B.POCKETS["B2"]
    if what in ("edge", "on top", "leans"):
        put("blue5", *crooked("B2", what, 90))
        return "a blue cube", "B2"
    if what == "across":
        put("blue5", *crooked("B2", what))
        return "a blue cube lies beside",                           # B2 or C2: it's as near to both
    if what == "on the sheet":
        put("orange5", (240.0, -205.0, B.CUBE / 2), quat(30))
        return "an orange cube", "1-1"
    if what == "two touching":
        put("blue5", (x + 20, y, B.GRID_HIGH + B.CUBE / 2))
        put("orange5", (x + 20 + B.CUBE, y, B.GRID_HIGH + B.CUBE / 2))
        return "cube", "B2", "C2"
    real = lab.eyes.take                                         # "covered": somebody's glove lies over it, in every picture

    def take(seat, wait=0.0):
        import dataclasses

        from edwin_real import boardfind

        shot = real(seat, wait)
        rgb, T = np.array(shot.rgb), lab.eyes.drawn.camera(seat)
        at = boardfind.project(T, boardfind.focal(42.0, rgb.shape[0]), np.array([[x / 1000, y / 1000, 0.02]]), (rgb.shape[1], rgb.shape[0]))[0][0]
        r, c = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
        rgb[(r - at[1]) ** 2 + (c - at[0]) ** 2 < (rgb.shape[0] / 22) ** 2] = (45, 95, 55)                   # green: a grey one passes for the sheet's grey
        return dataclasses.replace(shot, rgb=rgb)

    lab.eyes.take = take
    return "nobody can tell what's in B2",


@draws
@pytest.mark.parametrize("what", ["edge", "on top", "leans", "across", "on the sheet", "two touching", "covered"])
def test_it_waits_for_a_person(tmp_path, monkeypatch, capsys, what):
    """Nothing moves, it names the place and keeps the photo. Put right by hand, and Enter: it goes on, and all is home."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-1", "orange1": "D4"}) as lab:
        lab.marked()
        names, out = lying(lab, what), tmp_path / "out"
        assert lab.edwin(f"reset --go --yes --out {out.as_posix()}") == 1                                    # nobody there: it stops
        said = capsys.readouterr().out
        assert "nothing moves: " in said and all(n in said.split("nothing moves: ")[1] for n in names), said
        assert not any(sent(lab).values()) and glob.glob(str(out / "pictures" / "01-seat*-camera.png"))
        ring = glob.glob(str(out / "pictures" / "*LOOK-HERE.png"))
        assert ring and os.path.basename(ring[0]) in said
        if what == "covered":
            return
        person = Person(lab)
        monkeypatch.setattr(turn, "typed", person)
        assert lab.edwin(f"reset --go --out {(tmp_path / 'b').as_posix()}") == 0
        said = capsys.readouterr().out
        assert "NOTHING MOVES YET: " in said and person.put and f"ALL HOME: {len(lab.cubes.at)} cubes" in said
        assert all(reset.is_home(c, p) for c, p in lab.cubes.where().items())


@draws
def test_a_mistaken_photo(tmp_path, monkeypatch, capsys):
    """Somebody who sees that nothing is wrong types ok: it goes on, and doesn't ask the same again. That pocket counts as full."""
    with Lab(tmp_path, monkeypatch, at={"orange1": "D4"}) as lab:
        lab.marked()
        lying(lab, "covered")
        typist = Typist("ok")
        monkeypatch.setattr(turn, "typed", typist)
        assert lab.edwin(f"reset --go --out {(tmp_path / 'a').as_posix()}") == 0
        said = capsys.readouterr().out
        assert "Counted as full, on your word: B2" in said and "ALL HOME: 1 cube" in said and sum("by hand" in q for q in typist.asked) == 1


@draws
@pytest.mark.parametrize("hand", ("puts one there", "bumps it", "stays away"))
def test_a_hand_at_the_cubes_while_it_waits(tmp_path, monkeypatch, capsys, hand):
    """He reads the moves for a minute, and puts a cube by hand where the arm was going to bring one. Then Enter: it looks once more, says the new moves
    and asks again. Nothing touched: it goes on, and doesn't ask twice. A cube bumped and put right: the same moves, and it asks again all the same, his
    hand was just there."""
    with Lab(tmp_path, monkeypatch, at={"orange1": "C1"}) as lab:
        lab.marked()
        lab.eyes.drawn.close()
        lab.eyes.drawn = Tilted("connect5")
        stands = lambda p: np.array([*B.POCKETS[p], B.CUBE / 2])                                              # noqa: E731
        monkeypatch.setattr(reset, "AGAIN", -1.0)                                                             # the first Enter comes late, the last at once

        def minute():
            if hand == "puts one there":
                lab.cubes.at["orange2"] = stands("2-3")
            elif hand == "bumps it":
                lies(lab.eyes, lab.cubes, "orange1", *crooked("C1", "edge", 90))

        def right_again():
            lab.cubes.at["orange1"] = stands("C1")
            lab.eyes.drawn.turns.clear()

        typist = Typist(minute, *[right_again] * (hand == "bumps it"), lambda: monkeypatch.setattr(reset, "AGAIN", 600.0))
        monkeypatch.setattr(turn, "typed", typist)
        assert lab.edwin(f"reset --go --out {(tmp_path / 'a').as_posix()}") == 0
        said, now = capsys.readouterr().out, lab.cubes.where()
        assert "1. the orange cube from C1 to 2-3" in said.split("it looks once more")[0], said
        asked = ["MOVE" if "MOVE" in q else "by hand" for q in typist.asked]
        assert asked == {"puts one there": ["MOVE", "MOVE"], "bumps it": ["MOVE", "by hand", "MOVE"], "stays away": ["MOVE"]}[hand], said
        assert ("As before: it goes on." in said) is (hand == "stays away"), said
        assert f"ALL HOME: {len(now)} cube" in said and all(reset.is_home(c, p) for c, p in now.items()) and len(set(now.values())) == len(now), now
        assert now["orange1"] != "2-3" if hand == "puts one there" else now == {"orange1": "2-3"}


# ---- T7: stopped in the middle
PARTS = {1: "opening its fingers", 2: "on its way down to the cube", 3: "closing on it", 4: "carrying it", 5: "letting go", 6: "on its way back", 7: "opening them wide"}
SHORT = [("ctrl+c", 4), ("killed", 2), ("the cable", 4), ("./edwin stop", 4)]                                   # the last one: typed in another terminal


def broken(tmp_path, monkeypatch, capsys, how: str, k: int, line: str = "turn 4 --go --yes", part: float = 0.5):
    """A turn of arm 4 that breaks in the middle of its ``k``-th command, then the reset: it finds out by itself, asks for what it needs, and all is home."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-2", "orange1": "C3", "blue2": "D1"}) as lab:
        lab.marked()
        arm, person = lab.arms[4], Person(lab)
        monkeypatch.setattr(turn, "typed", person)
        monkeypatch.setattr(pretend, "WIDE", FELT)
        monkeypatch.setattr(doctor, "gen3_serials", lambda login: {f"N{n}": f"N{n}" for n, s in lab.arms.items() if not s.muted})
        full = f"{line} --out {(tmp_path / 'a').as_posix()}" + (" --no-page" if line.startswith("turn") else "")
        if how == "killed":
            said = killed(lab, full, 4, k, part)
        else:
            once = Breaks(lab, monkeypatch, 4, k, part, {"ctrl+c": ctrl_c, "the cable": lambda s: s.mute(), "./edwin stop": lambda s: lab.edwin("stop")}[how])
            code = lab.edwin(full)
            said = capsys.readouterr().out
            over = code == 0 and how == "./edwin stop" and k == max(PARTS) and "It agrees: " in said        # said as its fingers opened at the end: the move was over
            assert once.done and (over or code == (130 if how == "ctrl+c" else 1)), (code, said)
            assert ("./edwin reset --go" in said) or waits(lab, 4), said                                     # what to type next
        wait_still(arm)
        if how == "the cable":                                   # still out: nobody knows where it stands, and no arm moves
            before = sent(lab)
            with pytest.raises(SystemExit, match="nobody knows where it stands, so no arm moves.*--folded 4"):
                lab.edwin(f"reset --go --yes --out {(tmp_path / 'b').as_posix()}")
            with pytest.raises(SystemExit, match="nobody knows where it stands"):
                lab.edwin("turn 2 --go --yes --no-page")
            assert sent(lab) == before
            arm.muted = False
        code = lab.edwin(f"reset --go --out {(tmp_path / 'c').as_posix()}")
        said = capsys.readouterr().out
        assert code == 0 and "ALL HOME: 3 cubes" in said, said
        assert all(reset.is_home(c, p) for c, p in lab.cubes.where().items()) and all(waits(lab, n) for n in HANDS) and not arm.faults
        assert mend.noted() is None and "N4" in others.last_seen()
        return said, person


def wait_still(s, most: float = 5.0):
    until = time.time() + most
    while (s.path is not None or s.slowing) and time.time() < until:
        time.sleep(0.01)
    time.sleep(0.1)


@pytest.mark.parametrize("mm, may", [(122, False), (47, False), (38, True), (25, True), (2, False)])
def test_may_it_hold_a_cube(mm, may):
    """The fingers wide open, open around a cube, closing on it, closed on it, closed: what an arm that was stopped may have between them."""
    link = type("L", (), {"read": lambda self: type("S", (), {"grip": mend.model.grip_for(mm / 1000)})()})()
    assert not mend.TELL and mend.holds(link) is may


@draws
@pytest.mark.parametrize("how, k", SHORT)
def test_stopped_in_the_middle(tmp_path, monkeypatch, capsys, how, k):
    broken(tmp_path, monkeypatch, capsys, how, k)


@long
@draws
@pytest.mark.parametrize("how, k", [(h, k) for h, _ in SHORT for k in PARTS if (h, k) not in SHORT])
def test_stopped_at_each_step(tmp_path, monkeypatch, capsys, how, k):
    broken(tmp_path, monkeypatch, capsys, how, k)


@draws
@pytest.mark.parametrize("when", ["the photo", "the question", "the Enter", "the photo after"])
def test_stopped_while_nothing_moves(tmp_path, monkeypatch, capsys, when):
    """Ctrl+C with every arm where it waits: it says so, and the reset has nothing to mend."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-2"}) as lab:
        lab.marked()
        stop = lambda *_, **__: (_ for _ in ()).throw(KeyboardInterrupt())                                  # noqa: E731
        typist = Typist(*([KeyboardInterrupt()] if when == "the Enter" else []))
        monkeypatch.setattr(turn, "typed", typist)
        with monkeypatch.context() as m:
            if when == "the photo":
                m.setattr(lab.eyes, "take", stop)
            elif when == "the question":
                m.setattr(turn.games, "ask", stop)
            elif when == "the photo after":
                m.setattr(turn.Turns, "after", stop)
            assert lab.edwin(f"turn 4 --go --no-page --out {(tmp_path / 'a').as_posix()}") == 130
        assert "Stopped by Ctrl+C. Every arm stands where it was." in capsys.readouterr().out and moved(lab.arms[4]) == (0 if when != "the photo after" else moved(lab.arms[4]))
        assert lab.edwin(f"reset --go --out {(tmp_path / 'b').as_posix()}") == 0 and "ALL HOME: 1 cube" in capsys.readouterr().out and waits(lab, 4)


@draws
def test_an_arm_folded_by_hand(tmp_path, monkeypatch, capsys):
    """Its cable stays out after a move that broke off: folded by hand and said, the others go on, and it isn't asked for anything."""
    with Lab(tmp_path, monkeypatch, at={"orange1": "C1", "blue1": "4-2"}) as lab:
        lab.marked()
        with mend.under_way(type("L", (), {"serial": "N4", "read": lambda self: (_ for _ in ()).throw(mend.ArmError("silent"))})(), 4, "blue1", "4-2", "C3"):
            pass
        gone(lab, monkeypatch, 4)
        mend._forget("N4")
        monkeypatch.setattr(turn, "typed", Typist())
        with pytest.raises(SystemExit, match="nobody knows where it stands"):
            lab.edwin(f"reset --go --out {(tmp_path / 'a').as_posix()}")
        assert lab.edwin(f"reset --go --folded 4 --out {(tmp_path / 'b').as_posix()}") == 0
        said = capsys.readouterr().out
        assert "Noted: arm 4 is folded, by hand." in said and "ALL HOME: 2 cubes" in said and not sent(lab)[4] and colours(lab.cubes.where()).keys() >= {"4-2"}


def test_turned_away_it_leaves_the_next_arms_mark(tmp_path, monkeypatch):
    """Arms 2 and 3 lost their power where they wait and sank onto themselves, as on 2 January 2027: arm 3's hand lies beside a corner mark of arm 4, which finds a way
    there or not. Turned on its base by hand, its hand pointing away from the grid, it's well clear: arm 4 touches both its marks and knows where it stands."""
    from edwin_real import model, move, sheet
    from edwin_real import place as P

    with Lab(tmp_path, monkeypatch, drawn=False) as lab:
        lab.marked()
        gone(lab, monkeypatch, 2, 3, folded=False)                                                                # last seen up there
        P.marks_seen(sheet.MARKS)
        os.remove(tmp_path / "place_4.json")
        noted = lambda n: np.array(others.last_seen()[f"N{n}"]["q_deg"])                                          # noqa: E731
        mend.folded_by_hand(2)
        mend.folded_by_hand(3)
        assert np.allclose(noted(3), [move.table_home(3)[0] / model.DEG, *mend.SUNK[1:] / model.DEG], atol=0.1)
        mend.folded_by_hand(3, away=True)
        for n, by_eye in ((2, 0.0), (3, 12.0)):
            lab.arms[n].q = noted(n) + [by_eye, 0, 0, 0, 0, 0]
        judge = Judge(lab, monkeypatch)
        assert lab.edwin("--seat 4 --camera --go --speed 3 touch --corners") == 0
        p, true = P.Place.load(str(tmp_path / "place_4.json")), lab.true[4]
        assert np.linalg.norm(p.pos - true.pos) < 0.0025 and abs(p.yaw - true.yaw) < 0.4 * model.DEG and judge.nearest()["an arm"][0] > 100
        for n in HANDS:                                                                                          # whichever arm it is: its hand points away
            mend.folded_by_hand(n, away=True)
            q, base = np.radians(noted(n)), P.nominal(n)
            out, hand = base.pos[:2], base.to_table(model.hand_point(q))[:2] - base.pos[:2]
            assert out @ hand / np.linalg.norm(out) / np.linalg.norm(hand) > math.cos(26 * model.DEG) and abs(q[0]) < model.LIMIT[0] - 23.9 * model.DEG


@draws
@pytest.mark.parametrize("by_eye", (-15.0, 15.0))
def test_turned_away_by_hand_it_still_gets_up_by_itself(tmp_path, monkeypatch, by_eye):
    """Its power back, arm 3 comes out of its fold: turned to where its base stops, its elbow and its base would both lie past their limits, and it would have to be
    switched off and placed by hand again. Noted short of that, a person's eye may be 15 degrees off either way."""
    from edwin_real import move, way

    out_of_it = way.unfold

    def in_real_time(arm):                                                                                       # the guards time that one joint as it goes
        lab.arms[3].rate = 1.0
        try:
            return out_of_it(arm)
        finally:
            lab.arms[3].rate = RATE

    monkeypatch.setattr(way, "unfold", in_real_time)
    with Lab(tmp_path, monkeypatch) as lab:
        lab.marked()
        off = pytest.MonkeyPatch()
        gone(lab, off, 3, folded=False)
        mend.folded_by_hand(3, away=True)
        lab.arms[3].q = np.array(others.last_seen()["N3"]["q_deg"]) + [by_eye, 0, 0, 0, 0, 0]
        off.undo()
        assert lab.edwin("--seat 3 --camera --go --speed 3 pose") == 0
        assert np.abs(np.radians(lab.arms[3].q) - move.table_home(3)).max() < 1.5 * move.DEG


# ---- behind the games' ``clear()``
@draws
def test_clear_in_a_game(tmp_path, monkeypatch, capsys):
    """The same thing behind ``RealTable.clear()``: cubes that somebody moved come home too; where only a person can help it raises, in words."""
    from edwin_real.table import Setup
    from fourarms.tables import TableStopped

    with Lab(tmp_path, monkeypatch) as lab:
        lab.marked()
        lab.stand_up()
        assert lab.edwin("arm1 --once --port 0") == 0
        t = RealTable("connect5", setup=Setup(True, 3.0, True, True, str(tmp_path / "logs")))
        try:
            t.put(4, "C3")
            lab.cubes.at["orange1"] = np.array([*B.POCKETS["B2"], B.CUBE / 2])                                # somebody's hand
            t.clear()
            assert sorted(lab.cubes.where().values()) == sorted(B.HOME.values()) and "ALL HOME: 20 cubes" in capsys.readouterr().out
            lying(lab, "across")
            with pytest.raises(TableStopped, match="nothing moves: a blue cube lies beside"):
                t.clear()
        finally:
            t.close()
