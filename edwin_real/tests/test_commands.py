"""The commands as they're typed at an arm, in order, on the stand-in: read, out of the way, the points with the pad, hover, the first cube."""

import json

import numpy as np
import pytest

from edwin_real import model as M
from edwin_real import move
from edwin_real import place as P
from edwin_real.__main__ import login, main, parser
from fourarms import plan
from fourarms.board import POCKETS

DEG = M.DEG
TRUE = P.Place(4, P.nominal(4).pos + [0.009, -0.007, 0.002], P.nominal(4).yaw - 2.0 * DEG)
ASIDE = plan.pose("aside", 4)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    monkeypatch.delenv("EDWIN_ARM_LOGIN", raising=False)
    return tmp_path


def put(home, q, grip=1.0):
    np.savez(home / "standin.npz", q=q, grip=grip)


def at(home):
    with np.load(home / "standin.npz") as z:
        return z["q"]


def grip(home):
    with np.load(home / "standin.npz") as z:
        return float(z["grip"])


def test_the_whole_session(home, capsys):
    assert main(["read"]) == 0 and "firmware 2.3.4" in capsys.readouterr().out
    assert main(["over"]) == 1 and "close the gripper first" in capsys.readouterr().out
    assert main(["--go", "--speed", "4", "aside"]) == 0 and np.allclose(at(home), ASIDE, atol=0.5 * DEG) and grip(home) > 0.95        # its fingers close first
    assert main(["--go", "--speed", "4", "over"]) == 0
    tip = M.hand_point(at(home), (0, 0, M.TIP_CLOSED))
    assert np.allclose(P.nominal(4).to_table(tip), [0, 0, 0.120], atol=0.002)

    # the pad: somebody puts the fingertips on each point
    pl = plan.Planner(4, {4: (TRUE.pos, TRUE.yaw)}, {}, grid=False)
    for k in P.points(4):
        put(home, pl.solutions(P.on_table(k) + [0, 0, M.TIP_CLOSED], plan.hand(0.0, 0.0, pl.out))[0])
        capsys.readouterr()
        assert main(["mark", str(k)]) == 0
    assert "the check mark was" in capsys.readouterr().out
    p = P.Place.load(str(home / "place.json"))
    assert np.linalg.norm(p.pos - TRUE.pos) < 1e-3 and abs(p.yaw - TRUE.yaw) < 0.1 * DEG

    put(home, ASIDE)
    assert main(["--go", "--speed", "4", "hover", "B3", "--height", "60"]) == 0
    tip = TRUE.to_table(M.hand_point(at(home), (0, 0, M.TIP_CLOSED)))
    assert np.allclose(tip, [*np.array(POCKETS["B3"]) / 1000, 0.060], atol=0.002), "it doesn't hover over the pocket"

    capsys.readouterr()
    assert main(["--speed", "4", "cube"]) == 0 and "NOT sent" in capsys.readouterr().out              # no --go: only checked
    assert main(["--go", "--speed", "4", "cube", "--empty"]) == 0 and "2 of 2 drops" in capsys.readouterr().out
    assert main(["--go", "--speed", "4", "cube"]) == 0 and "The cube is in B3" in capsys.readouterr().out
    assert np.allclose(at(home), move.table_home(4), atol=0.5 * DEG) and grip(home) < 0.05


def test_a_base_on_its_plate(home):
    """Before the marks: a ruler says the base stands 35 mm up, and everything is that much lower for the arm."""
    put(home, ASIDE)
    assert main(["--go", "--speed", "4", "--base-height", "35", "over", "--height", "100"]) == 0
    assert M.hand_point(at(home), (0, 0, M.TIP_CLOSED))[2] == pytest.approx(0.100 - 0.035, abs=0.002)
    assert main(["--go", "--base-height", "35", "zone", "on"]) == 0


def test_poses_by_name_and_by_angles(home, capsys):
    """Folded, out of the way (not straight: the hand would go through the arm), where it waits, folded again, a pose in angles, the holder's pose,
    Kinova's Home."""
    assert main(["--go", "--speed", "4", "aside"]) == 0 and "not straight" in capsys.readouterr().out
    assert main(["--go", "--speed", "4", "home"]) == 0 and np.allclose(at(home), move.table_home(4), atol=0.3 * DEG) and grip(home) < 0.05
    assert main(["--go", "--speed", "4", "retract"]) == 0 and np.allclose(at(home), M.RETRACT, atol=0.3 * DEG)
    assert main(["--go", "--speed", "4", "home"]) == 0 and np.allclose(at(home), move.table_home(4), atol=0.3 * DEG)                # and straight from there
    assert main(["--go", "--speed", "4", "retract"]) == 0
    assert main(["--go", "--speed", "4", "joints", "20", "x", "120", "x", "x", "-60"]) == 0
    want = M.RETRACT.copy()
    want[[0, 2, 5]] = np.array([20, 120, -60]) * DEG
    assert np.allclose(at(home), want, atol=0.3 * DEG)
    put(home, M.RETRACT)
    assert main(["--go", "--speed", "4", "holder"]) == 0
    R, _ = M.frames(at(home))
    assert R[5][2, 0] > 0.999 and "must be upright" in capsys.readouterr().out
    put(home, M.RETRACT)
    assert main(["--go", "--speed", "4", "home", "--kinova"]) == 0 and np.allclose(at(home), M.HOME, atol=0.5 * DEG)


def test_marks_out_of_order_or_stale(home, capsys):
    put(home, M.HOME, 0.0)
    a, b = P.points(4)[:2]
    assert main(["mark", str(b)]) == 1 and "must be closed" in capsys.readouterr().out
    other = next(k for k in range(1, 9) if k not in P.points(4))
    assert main(["mark", str(other)]) == 1 and "doesn't touch" in capsys.readouterr().out
    assert not (home / "place.json").exists()
    d = P.nominal(4)
    d.marks, d.check, d.lean = {a: np.zeros(3)}, 0.0, 0.0
    d.save(str(home / "place.json"))
    old = json.loads((home / "place.json").read_text())
    (home / "place.json").write_text(json.dumps({k: v for k, v in old.items() if k != "sheet"}))                       # an older sheet's
    assert main(["hover", "B3"]) == 1 and "older sheet" in capsys.readouterr().out


def test_refusals_say_no_and_return_1(home, capsys):
    put(home, M.HOME, 0.0)
    assert main(["--go", "joint", "2", "-140"]) == 1
    assert "NO: " in capsys.readouterr().out and np.allclose(at(home), M.HOME)
    assert main(["--go", "clear"]) == 0
    assert main(["--go", "cube"]) == 1 and "touch" in capsys.readouterr().out                                          # no marks yet
    assert main(["hover", "Z9"]) == 1


def test_what_play_takes(home):
    """The games' own choices, and this table's. What this table decides itself can't be typed."""
    a = parser().parse_args(["play", "connect5", "--games", "3", "--go"])
    assert a.games == 3 and a.go and a.pictures and not a.trust and a.game == "connect5"
    with pytest.raises(SystemExit):
        parser().parse_args(["play", "connect5", "--table", "words"])
    with pytest.raises(SystemExit, match="Without --seat"):
        main(["--seat", "4", "play", "connect5"])


def test_the_login_is_read_and_never_shown(home, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit) as e:
        login()
    assert "login.txt" in str(e.value)
    (home / "login.txt").write_text("somebody\na word\n")
    assert login() == ("somebody", "a word")
    monkeypatch.setenv("EDWIN_ARM_LOGIN", "x:y:z")
    assert login() == ("x", "y:z")
    assert capsys.readouterr().out == ""
