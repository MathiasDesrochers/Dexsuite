"""The commands in the order they are typed at the arms, on the pretend lab (``lab.py``): the marks, the first cube, arm 1's camera, both games. What
only takes long is behind EDWIN_LONG=1."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import Lab, can_draw  # noqa: E402

from edwin_real import eye, move  # noqa: E402
from edwin_real import model as M  # noqa: E402
from edwin_real import place as P  # noqa: E402
from edwin_real.pretendcam import Drawn  # noqa: E402
from fourarms import board as B  # noqa: E402

DEG = M.DEG
long = pytest.mark.skipif(not os.environ.get("EDWIN_LONG"), reason="minutes long: EDWIN_LONG=1")
draws = pytest.mark.skipif(not can_draw(), reason="this PC can't draw")


def waits(lab, n, fingers=0.0):
    return np.allclose(lab.arms[n].q * DEG, move.table_home(n), atol=0.6 * DEG) and abs(lab.arms[n].grip - fingers) < 0.1


def right_place(n, true):
    p = P.kept(n)
    return np.linalg.norm(p.pos - true.pos) < 0.002 and abs(p.yaw - true.yaw) < 0.4 * DEG and p.check < 0.003


def test_from_folded_to_the_marks(tmp_path, monkeypatch, capsys):
    """As they were switched off: folded, over the sheet. All three up to where they wait, then arm 4's four points and a look at whether the place is right."""
    with Lab(tmp_path, monkeypatch, drawn=False, at={}) as lab:
        assert lab.edwin("--seat 4 --camera --go --speed 3 touch") == 1                    # too soon: it says who is in the way
        assert "Bring arm 3 to where it waits first (home)" in capsys.readouterr().out
        for n in (4, 2, 3):
            assert lab.edwin(f"--seat {n} --camera --go --speed 3 home") == 0 and waits(lab, n)
        assert lab.edwin("--seat 4 --camera --go --speed 3 touch") == 0 and waits(lab, 4)
        assert right_place(4, lab.true[4])
        assert lab.edwin("--seat 4 --camera --go --speed 3 hover B3 --height 60") == 0
        tip = lab.true[4].to_table(M.hand_point(lab.arms[4].q * DEG, (0, 0, M.TIP_CLOSED)))
        assert np.allclose(tip, [*np.array(B.POCKETS["B3"]) / 1000, 0.060], atol=0.003)
        assert "NO:" not in capsys.readouterr().out


FAR = {2: ([0.007, 0.007, 0.005], 2.0), 3: ([-0.010, 0.0, -0.005], -2.0), 4: ([0.003, -0.0095, 0.003], 2.0)}          # m, deg: 1 cm and 2 degrees


def test_the_marks_while_the_others_wait(tmp_path, monkeypatch, capsys):
    """Three arms 1 cm and 2 degrees from where the board has them, each where it waits. One after the other touches its four points, shows that its place is
    right, and goes back. Nobody has to go behind its base."""
    with Lab(tmp_path, monkeypatch, drawn=False, at={}, off=FAR) as lab:
        for n, s in lab.arms.items():
            s.q = move.table_home(n) / DEG
        for n in (4, 2, 3):
            for what in ("touch", "hover B3", "home"):
                assert lab.edwin(f"--seat {n} --camera --go --speed 3 {what}") == 0
            assert right_place(n, lab.true[n]) and waits(lab, n)
        assert "NO:" not in capsys.readouterr().out


def test_a_real_cube_needs_its_marks_its_camera_and_a_go(tmp_path, monkeypatch, capsys):
    with Lab(tmp_path, monkeypatch, drawn=False, at={"blue1": "B3"}) as lab:
        assert lab.edwin("--seat 4 --camera --go cube") == 1 and "touch" in capsys.readouterr().out          # no marks
        lab.marked()
        assert lab.edwin("--seat 4 --go cube") == 1 and "add --camera" in capsys.readouterr().out
        was = lab.arms[4].q.copy()
        assert lab.edwin("--seat 4 --camera cube") == 0 and "NOT sent" in capsys.readouterr().out
        assert np.allclose(was, lab.arms[4].q, atol=0.3) and lab.cubes.where() == {"blue1": "B3"}


@draws
def test_the_first_cube(tmp_path, monkeypatch, capsys):
    with Lab(tmp_path, monkeypatch, at={"blue1": "B3"}) as lab:
        lab.marked()
        assert lab.edwin("--seat 4 --camera --go --speed 3 cube --times 1") == 0
        said = capsys.readouterr().out
        assert "2 of 2 drops" in said and "The cube is in B3" in said and lab.cubes.where() == {"blue1": "B3"}
        assert lab.pictures == [4, 4, 4] and len(list((tmp_path / "pictures").glob("*camera_4*.jpg"))) == 3              # before, and after each drop


@draws
def test_the_picture_says_where_the_cube_is(tmp_path, monkeypatch, capsys):
    """The real fingers read the same around a cube as around nothing. Left behind: once more, then it stops. Lost on the way, or no cube at all: it stops."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "B3"}) as lab:
        lab.marked()
        take, misses = lab.cubes.take, iter([True] * 3)

        def sometimes(arm, q):
            got = take(arm, q)
            if got and next(misses, False):
                lab.cubes.held.clear()
                return None
            return got

        monkeypatch.setattr(lab.cubes, "take", sometimes)

        def typed():
            lab.pictures.clear()
            ok = lab.edwin("--seat 4 --camera --go --speed 3 cube") == 0
            assert waits(lab, 4)
            return ok, capsys.readouterr().out, len(lab.pictures)

        ok, said, n = typed()
        assert not ok and n == 3 and said.count("still in B3") == 2 and "0 of 2 drops" in said and "The cube is in B3" in said
        ok, said, n = typed()
        assert ok and n == 4 and said.count("still in B3") == 1 and lab.cubes.where() == {"blue1": "B3"}
        lab.cubes.slips = [3.0]                                                                                         # halfway
        ok, said, n = typed()
        assert not ok and n == 2 and "no coloured cube in either pocket" in said and "The cube is in" not in said and lab.cubes.where() == {"blue1": None}
        ok, said, n = typed()
        assert not ok and n == 1 and "Nothing was taken" in said


@draws
def test_play_says_what_is_missing(tmp_path, monkeypatch):
    """On the real arms nothing starts without the marks, the cables seen, arm 1's camera placed, the cubes home. Each is said, and nothing moves."""
    with Lab(tmp_path, monkeypatch) as lab:
        moved = [s.calls.count("ExecuteWaypointTrajectory") for s in lab.arms.values()]
        for says, then in (("where arm 2 stands isn't known", lab.marked), ("arm 1's camera isn't placed yet", None)):
            with pytest.raises(SystemExit, match=says):
                lab.edwin("play connect5 --team colours --go")
            if then:
                then()
        assert moved == [s.calls.count("ExecuteWaypointTrajectory") for s in lab.arms.values()]


@long
@draws
def test_the_whole_list_in_its_order(tmp_path, monkeypatch, capsys):
    """README's list from the first line to the last: three arms folded, no marks, no cable seen, arm 1's camera not placed."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "B3"}) as lab:
        arms = (4, 2, 3)
        for n in arms:
            assert lab.edwin(f"--seat {n} --camera --go pose") == 0 and lab.edwin(f"--seat {n} pose --cable-ok") == 0
        for n in arms:
            assert lab.edwin(f"--seat {n} --camera --go --speed 3 touch") == 0
            assert lab.edwin(f"--seat {n} --camera --go --speed 3 hover B3") == 0
            assert lab.edwin(f"--seat {n} --camera --go --speed 3 home") == 0                                      # before the next one comes
        for n in arms:
            assert lab.edwin(f"--seat {n} --camera --go --speed 3 cube --empty") == 0
            assert lab.edwin(f"--seat {n} --camera --go --speed 3 cube --times 1") == 0 and lab.cubes.where() == {"blue1": "B3"}
        lab.cubes.at = {c: np.array([*B.POCKETS[p], B.CUBE / 2]) for c, p in B.HOME.items()}                 # the grid on, its 20 cubes in
        lab.stand_up()
        assert lab.edwin("arm1 --once") == 0 and lab.edwin("light") == 0
        assert lab.edwin(f"play connect5 --team colours --go --out {(tmp_path / 'out').as_posix()}") == 0
        assert lab.cubes.where() == B.HOME and "NO:" not in capsys.readouterr().out
        lab.eyes.drawn.close()
        lab.eyes.drawn = Drawn("meeting")                                                                     # the signs and the nine lids in; arm 1 stays as it was placed
        assert lab.edwin(f"play meeting --team follower --games 2 --go --out {(tmp_path / 'out2').as_posix()}") == 0
        said = capsys.readouterr().out
        assert "2 of 2 games" in said and lab.cubes.where() == B.HOME and "NO:" not in said
        for n in arms:
            assert lab.edwin(f"--seat {n} --camera --go --speed 3 retract") == 0


@long
@draws
@pytest.mark.parametrize("game, team, games", [("connect5", "colours", 2), ("meeting", "follower", 2)])
def test_whole_games_as_typed(tmp_path, monkeypatch, capsys, game, team, games):
    """Arm 1 placed, then the games by the line he types, with --go: played by the rules, everything put back, the next one starts by itself."""
    with Lab(tmp_path, monkeypatch, game) as lab:
        lab.marked()
        lab.stand_up()
        assert lab.edwin("arm1 --once") == 0
        k = eye.kept()
        assert k is not None and np.abs(k.q - lab.eyes.arm1_q).max() < 3 * DEG
        assert lab.edwin(f"play {game} --team {team} --games {games} --go --out {(tmp_path / 'out').as_posix()}") == 0
        said = capsys.readouterr().out
        assert f"{games} of {games} games" in said and "NO:" not in said
        assert lab.cubes.where() == B.HOME
        assert all(np.allclose(s.q * DEG, move.table_home(n), atol=1 * DEG) for n, s in lab.arms.items())
        seen = json.load(open(tmp_path / "last_seen.json"))
        assert np.allclose(seen["N1"]["q_deg"], np.degrees(k.q), atol=0.2)                                            # the others know where arm 1 stands
