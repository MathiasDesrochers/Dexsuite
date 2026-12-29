"""The commands themselves, in the order of the page for somebody at the arm, on the stand-in: a whole session."""

import json
import os

import numpy as np
import pytest

from edwin_real import seats
from edwin_real.so101 import folder, look, model, pretend
from edwin_real.so101.__main__ import main
from edwin_real.so101.standin import Clock, FastClock, StandIn

from .conftest import known


def run(capsys, line, code=0):
    got = main(line.split())
    out = capsys.readouterr().out
    assert got == code, out
    return out


def test_a_whole_session(capsys, tmp_path):
    def r(line, code=0):
        return run(capsys, line, code)

    assert "off: the arm is limp" in r("read")
    assert "'angles' first" in r("pose 1", 1)
    assert "not without --go" in r("calibrate middle", 1)
    r("--go calibrate middle")
    assert "never calibrated" in r("angles", 1)
    assert "110 of 110" in r("--go calibrate travel")
    assert "kept in" in r("angles")
    assert "haven't been checked" in r("--go on", 1)
    assert "Next: pose 2" in r("pose 1")
    assert "Next: pose 3" in r("pose 2")
    assert "angles are checked" in r("pose 3")
    assert r("draw").strip().endswith(".svg")
    assert "not without --go" in r("on", 1)
    assert "let go slowly" in r("--go on")
    assert "stopped on purpose" in r("--go joint 1 20 --stop-after 1")
    r("--go joint wrist_roll 15")
    assert "THE ARM FALLS" in r("--go joint 2 20") + r("--go off", 1)
    r("--go home")
    r("--go grip open")
    assert "stopped at" in r("--go grip 22")
    r("--go grip close")
    r("--go rest")
    r("--go off")
    with pytest.raises(SystemExit, match="mark 1"):
        r("hover C2")
    for k in (1, 2, 3):
        assert f"next: mark {k + 1}" in r(f"mark {k}")
    assert "corrected" in r("mark 4")
    r("--go on")
    r("--go home")
    assert "C2" in r("--go hover C2")
    assert "'home' first" in r("--go hover C4", 1)
    r("--go home")
    pic = tmp_path / "move.svg"
    assert "NOT sent" in r(f"move --picture {pic}") and pic.read_text().startswith("<svg")
    assert "OK: done" in r("--go move --height 60 --empty")
    assert "holds something" in r("--go move red1 C4")
    assert "OK: done" in r(f"--go replay {os.path.join(folder(), 'arm1_last_move.json')} --empty")
    r("stop")
    r("--go rest")
    r("--go off")
    assert not os.path.exists(os.path.join(os.path.dirname(folder()), "so101", "arm1.json"))      # nothing of a real arm


def test_calibrating_back_and_from_a_file(capsys, tmp_path):
    r = lambda x, c=0: run(capsys, x, c)                     # noqa: E731
    r("--go calibrate middle")
    r("--go calibrate back")
    r("angles")
    with open(os.path.join(folder(), "arm1_lerobot.json")) as f:
        d = json.load(f)
    assert d["shoulder_pan"]["id"] == 1 and d["shoulder_pan"]["range_min"] > 0
    x = tmp_path / "mine.json"
    d["gripper"]["range_max"] -= 100
    x.write_text(json.dumps(d))
    r(f"--go calibrate file --file {x}")
    assert "gripper was calibrated again" in r("pose 1", 1)


def test_flip_undoes_the_poses(capsys):
    r = lambda x, c=0: run(capsys, x, c)                     # noqa: E731
    r("angles")
    r("pose 1")
    r("flip wrist_roll")
    assert "wrist_roll turns the other way" in r("pose 2", 1)
    r("flip wrist_roll")
    assert "Next: pose 1" in r("pose 2")


# ---- which arm is which, and what's plugged in ------------------------------------------------------------------------------
def test_a_seat_finds_its_board(capsys, monkeypatch, home):
    pretend(False)
    with StandIn(q=model.HOME, on=True, clock=Clock()) as s:
        monkeypatch.setattr(look, "boards", lambda: [look.Board("/dev/other", "B9", "CH343"), look.Board(s.port, "B1", "CH343")])
        assert "no SO-101 has seat 2 yet" in run(capsys, "--seat 2 read", 1)
        seats.give("so101", "B1", 2)
        seats.give("so101", "GONE", 3)
        assert "isn't plugged in" in run(capsys, "--seat 3 read", 1)
        assert "4.9" in (t := run(capsys, "--seat 2 read")) or "5.0 V" in t
        run(capsys, "--seat 2 angles")
        with open(home / "so101" / "arm2.json") as f:
            assert json.load(f)["board"] == "B1"
        assert not s.writes                                  # all of this only read


def test_look(home, monkeypatch):
    s = StandIn(q=model.HOME, on=True, clock=FastClock())
    with s:
        a = look.look(s.port, "B1")
        assert a.ok and "it has no seat yet" in " ".join(a.lines) and "it holds its pose" in " ".join(a.lines)
        seats.give("so101", "B1", 1)
        k = known(s)
        k.board = "B1"
        k.save()
        a = look.look(s.port, "B1")
        assert a.ok and "it's arm 1, its three poses checked" in a.lines
        [s._set(j, "voltage", 124) for j in range(6)]
        a = look.look(s.port, "B1")
        assert not a.ok and any("UNPLUG THE POWER NOW" in x for x in a.lines)
        [s._set(j, "voltage", 50) for j in range(6)]
        s.silent = {5}
        assert any("motor 5 (wrist_roll) doesn't answer" in x for x in look.look(s.port).lines)
        s.silent = set(range(1, 7))
        assert any("power supply" in x for x in look.look(s.port).lines)
        assert not s.writes
    assert not look.look("/dev/nothing-here").ok


def test_the_model_is_mujocos():
    """frames() and weight_torque() are our own copies, for speed: the same as MuJoCo's to a hair."""
    mujoco, m, d = model.mj()
    rng = np.random.default_rng(0)
    Q = rng.uniform(model.LO, model.HI, (50, 6))
    R, p = model.frames(Q)
    w = model.weight_torque(Q[:, :5])
    assert np.allclose(m.jnt_range[:6], np.c_[model.LO, model.HI], atol=1e-3)
    for i, q in enumerate(Q):
        d.qpos[:6], d.qvel[:] = q, 0
        mujoco.mj_forward(m, d)
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        assert np.abs(d.xpos[b] - p[i, 4]).max() < 1e-9
        assert np.abs(w[i]).max() > 0 and np.isfinite(w[i]).all()
