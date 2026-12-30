"""The commands as they're typed at the arm, in order, on the stand-in: read, Home, the marks, hover, the move."""

import json

import numpy as np
import pytest

from edwin_real import model as M
from edwin_real import move, sheet
from edwin_real import place as P
from edwin_real.__main__ import login, main

DEG = M.DEG
TRUE = P.Place(1, np.array([0.009, -0.302, 0.002]), 88.0 * DEG)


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


def test_the_whole_session(home, capsys):
    assert main(["read"]) == 0 and "firmware 2.3.4" in capsys.readouterr().out
    assert main(["--go", "home"]) == 0 and np.allclose(at(home), M.HOME, atol=0.5 * DEG)
    assert main(["over"]) == 1 and "close the gripper first" in capsys.readouterr().out
    assert main(["--go", "grip", "close"]) == 0
    assert main(["--go", "over"]) == 0
    tip = M.hand_point(at(home), (0, 0, M.TIP_CLOSED))
    assert np.allclose(P.nominal(1).to_table(tip), [0, 0, 0.120], atol=0.002)

    # the pad: somebody puts the fingertips on each mark
    G, pl = move._sim()[0], move.planner(TRUE)
    for k in sheet.MARKS:
        put(home, pl.solutions(P.on_table(k) + [0, 0, M.TIP_CLOSED], G.hand_down(0.0))[0])
        capsys.readouterr()
        assert main(["mark", str(k)]) == 0
    assert "the check mark was" in capsys.readouterr().out
    p = P.Place.load(str(home / "place.json"))
    assert np.linalg.norm(p.pos - TRUE.pos) < 1e-3 and abs(p.yaw - TRUE.yaw) < 0.1 * DEG

    put(home, M.HOME)
    assert main(["--go", "hover", "C4", "--height", "60"]) == 0
    tip = TRUE.to_table(M.hand_point(at(home), (0, 0, M.TIP_CLOSED)))
    assert np.allclose(tip, [0.068, 0, 0.060], atol=0.002), "it doesn't hover over the spot"

    put(home, M.HOME, 0.0)
    assert main(["--go", "move", "--empty"]) == 0
    assert main(["--go", "move"]) == 0
    d = json.load(open(home / "last_move.json"))
    assert d["piece"] == "red1" and d["to"] == "C4"
    assert main(["--go", "replay", str(home / "last_move.json")]) == 0
    put(home, M.RETRACT, 0.0)
    assert main(["--go", "replay", str(home / "last_move.json")]) == 1
    assert "from where the arm is" in capsys.readouterr().out


def test_a_base_on_its_plate(home):
    """Before the marks: a ruler says the base stands 35 mm up, and everything is that much lower for the arm."""
    put(home, M.HOME)
    assert main(["--go", "--base-height", "35", "over", "--height", "100"]) == 0
    assert M.hand_point(at(home), (0, 0, M.TIP_CLOSED))[2] == pytest.approx(0.100 - 0.035, abs=0.002)
    assert main(["--go", "--base-height", "35", "zone", "on"]) == 0


def test_poses_by_name_and_by_angles(home, capsys):
    """Fold, wait, fold again (not straight: the hand would go through the arm), a pose in angles, the holder's pose."""
    assert main(["--go", "--speed", "4", "home", "--table"]) == 1 and "Close the gripper first" in capsys.readouterr().out
    assert main(["--go", "grip", "close"]) == 0
    assert main(["--go", "--speed", "4", "home", "--table"]) == 0 and np.allclose(at(home), move.table_home(), atol=0.3 * DEG)
    assert "not straight" in capsys.readouterr().out
    assert main(["--go", "--speed", "4", "retract"]) == 0 and np.allclose(at(home), M.RETRACT, atol=0.3 * DEG)
    assert main(["--go", "--speed", "4", "joints", "20", "x", "120", "x", "x", "-60"]) == 0
    want = M.RETRACT.copy()
    want[[0, 2, 5]] = np.array([20, 120, -60]) * DEG
    assert np.allclose(at(home), want, atol=0.3 * DEG)
    put(home, M.RETRACT)
    assert main(["--go", "--speed", "4", "holder"]) == 0
    R, _ = M.frames(at(home))
    assert R[5][2, 0] > 0.999 and "it must be upright" in capsys.readouterr().out


def test_marks_out_of_order_or_stale(home, capsys):
    assert main(["mark", "2"]) == 1 and "must be closed" in capsys.readouterr().out
    assert not (home / "place.json").exists()


def test_refusals_say_no_and_return_1(home, capsys):
    put(home, M.HOME, 0.0)
    assert main(["--go", "joint", "2", "-140"]) == 1
    assert "NO: " in capsys.readouterr().out and np.allclose(at(home), M.HOME)
    assert main(["--go", "clear"]) == 0
    with pytest.raises(SystemExit):
        main(["hover", "1"])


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
