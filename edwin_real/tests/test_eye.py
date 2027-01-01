"""Arm 1 that only looks (``eye.py``): what's said to who places it, what's kept, who's told, when it isn't watched any more."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import can_draw  # noqa: E402

from edwin_real import boardfind, eye, others, seats  # noqa: E402
from edwin_real import pretendcam as C  # noqa: E402
from edwin_real.guards import Refused  # noqa: E402
from fourarms import arm as A  # noqa: E402
from fourarms import board as B  # noqa: E402
from fourarms import plan  # noqa: E402

DEG = np.pi / 180
HD = (1920, 1080)
draws = pytest.mark.skipif(not can_draw(), reason="this PC can't draw")


def found(T, within=(0.002, 0.2)):
    return boardfind.Found(T, 42.0, within, 1.0, 0.1, HD)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    seats.give("gen3_lite", "N1", 1)
    return tmp_path


def test_the_joints_from_the_camera():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = eye.plan() + rng.uniform(-6, 6, 6) * DEG
        got = eye.joints(eye.cameras_at(q))
        assert got is not None and np.allclose(got, q, atol=1e-3)


def test_its_place_by_hand():
    """Inside its limits, in nobody's way, the whole board and its own row in the picture with every joint up to two degrees off, 9 times of 10."""
    q = eye.plan()
    assert (np.abs(q) < eye.model.LIMIT - 8 * DEG).all()
    pl = plan.Planner(1, None, {b: plan.Standing(plan.pose("wait", b), plan.NEAR_STILL) for b in (2, 3, 4)}, wait=plan.pose("left", 1))
    pl.look_at(dict(B.HOME))
    assert pl.hits(q, A.GRIP_CLOSED) == []
    rng, p, n = np.random.default_rng(1), eye.Placing(), 1000
    fine = sum(not p.misses(found(eye.cameras_at(q + rng.uniform(-2, 2, 6) * DEG))) for _ in range(n))
    assert fine >= 0.88 * n                                                       # with 6 px of room to spare all around: 91 of 100; 95 without


def test_the_words_bring_it_to_its_place():
    """Somebody who does what it says, the worst joint first, gets there; joint 6 is said by the clock."""
    q, want = eye.plan() + np.array([8, -6, 5, -9, 4, 11]) * DEG, eye.plan()
    first = eye.turns(q)[0]
    assert first.startswith("joint 6, the hand: 11 degrees counterclockwise")
    for _ in range(6):
        said = eye.turns(q)
        if not said:
            break
        i = int(said[0].split(",")[0].split()[1]) - 1
        assert abs(want[i] - q[i]) == pytest.approx(np.abs(want - q).max())
        q[i] = want[i]
    assert eye.turns(q) == [] and "arm 2" in " ".join(eye.turns(want + [0.2, 0, 0, 0, 0, 0]) + eye.turns(want - [0.2, 0, 0, 0, 0, 0]))


def test_kept_told_and_let_go(home):
    q = eye.plan() + 1 * DEG
    k = eye.Kept(found(eye.cameras_at(q)), q, 0.004, "2027-01-01 10:00")
    assert eye.kept() is None and "wasn't being watched" in eye.off()
    eye._tell_others(q, 1.0, "then")
    k.save()
    got = eye.kept()
    assert np.allclose(got.q, q, atol=1e-3) and np.allclose(got.found.T, k.found.T, atol=1e-5) and got.found.size == HD
    assert np.allclose(others.last_seen()["N1"]["q_deg"], np.degrees(q), atol=0.1)
    d = json.loads((home / "eye.json").read_text())
    (home / "eye.json").write_text(json.dumps({**d, "table": "square"}))                             # placed over an older board
    assert eye.kept() is None
    (home / "eye.json").write_text(json.dumps(d))
    assert "isn't watched any more" in eye.off() and eye.kept() is None
    k.save()
    assert "as it was left" in eye.put_back() and eye.kept() is None                                # it's on its cone again: the others are told
    assert np.allclose(others.last_seen()["N1"]["q_deg"], np.degrees(eye.left()), atol=0.1)


def test_its_seat_is_needed(tmp_path, monkeypatch):
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    with pytest.raises(Refused, match="arm 1 has no seat"):
        eye._tell_others(eye.plan(), 1.0, "")


@draws
def test_placed_on_a_pretend_camera(home, capsys):
    """The command, arm 1 a little off: its words, then kept (pretend: nothing is written)."""
    from edwin_real.__main__ import main

    assert main(["arm1", "--pretend", "--once", "--port", "0"]) == 0
    said = capsys.readouterr().out
    assert "Kept at" in said and "nothing is written" in said and not (home / "eye.json").exists()


@draws
def test_on_a_stand(home):
    """The same camera anywhere on arm 1's side: found, kept without joints, and watched the same way."""
    d, rng = C.Drawn(), np.random.default_rng(4)
    T = eye.around(rng, 40)
    p = eye.Placing(True)
    T = next(t for t in T if not p.misses(found(t)))
    arms = C.standing()
    d.photo(1, arms, {}, (64, 36))
    held = np.linalg.inv(d.camera(1)) @ T
    arms[1] = (arms[1][0], 1.0, arms[1][2] + [0, 0, 5.0], arms[1][3])                                # arm 1 itself out of the picture
    held[:3, 3] += np.linalg.inv(d.camera(1))[:3, :3] @ [0, 0, -5.0]
    img = C.rough(d.photo(1, arms, {}, HD, held=held), rng)
    says = p.see(img)
    if says.found is None:
        says = p.see(img)
    assert says.fits, says.words
    k = p.keep(says, img)
    assert k.q is None and eye.kept().q is None and 1000 * np.linalg.norm(k.found.T[:3, 3] - T[:3, 3]) < 1000 * k.found.within[0] < 80
    assert boardfind.moved(k.found, found(T), p.grid.corners) < 6, "the grid is where it is in the picture, whatever the zoom"
    assert eye.Watch(k, None).check(C.rough(d.photo(1, arms, {}, HD, held=held), rng)) < 1.5
    d.close()
