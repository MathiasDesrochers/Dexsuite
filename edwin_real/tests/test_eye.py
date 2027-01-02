"""Arm 1 that only looks (``eye.py``): what's said to who places it, what's kept, who's told, when it isn't watched any more."""

import json
import os
import sys
from dataclasses import replace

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


def test_how_it_stands_when_its_base_isnt_quite_there():
    """Its base is known to a centimetre, its camera sits a little askew in its holder: there's still a way to stand, every part of it where it really is
    to 3 cm, and the code knows how wrong it can be."""
    rng, (pos, yaw), off = np.random.default_rng(5), eye.base(), []
    for _ in range(60):
        q = eye.plan() + rng.uniform(-2, 2, 6) * DEG
        at = pos + rng.normal(0, .006, 3), yaw + rng.normal(0, .6) * DEG
        held = boardfind.turned(eye.LENS, np.r_[rng.uniform(-.5, .5, 3) * DEG, rng.uniform(-.001, .001, 3)])
        got = eye.joints(eye.cameras_at(q, at, held), known=eye.KNOWN)
        assert got is not None and np.abs(got - eye.plan()).max() < eye.TOO_FAR
        off.append(np.linalg.norm(eye.parts(got) - eye.parts(q, at), axis=1).max())
    says = eye.how_wrong(found(eye.cameras_at(eye.plan()), (0.009, 0.6)), eye.plan())
    assert max(off) < 0.030 and np.percentile(off, 95) < says < eye.WRONG


def test_not_kept_when_it_isnt_known(home):
    """A picture that says too little of how arm 1 stands: nothing is written, and the other arms aren't told."""
    p, T = eye.Placing(), eye.cameras_at(eye.plan())
    assert p.keep(eye.Says(True, [], found(T, (0.120, 6.0)), eye.plan())) is None and eye.kept() is None and "N1" not in (others.last_seen() or {})
    assert p.keep(eye.Says(True, [], found(T, (0.009, 0.6)), eye.plan())) is not None and eye.kept() is not None


def test_its_place_by_hand(monkeypatch):
    """Inside its limits, not against itself, 15 cm and more from the arms that wait over the board. Its camera is on the middle line of its side, level,
    the board and its own row in the middle of its picture; they stay in it with every joint up to two degrees off."""
    from edwin_real import body, place

    q, solids = eye.plan(), eye.model.camera_solids
    assert (np.abs(q) < eye.model.LIMIT - 8 * DEG).all()
    monkeypatch.setattr(eye.model, "camera_solids", lambda tilt=None: solids(A.STRAIGHT))
    me = body.SelfCheck(True)
    monkeypatch.undo()
    assert me.hits(q, eye.CLOSED) == []
    it = others.Seen(q, eye.CLOSED, ("told", *eye.base()), others.KEEP_TOLD, True, "", A.STRAIGHT)
    for a in (2, 3, 4):
        assert others.Others({1: it}, (place.nominal(a).pos, place.nominal(a).yaw)).nearest(plan.pose("look", a), 0.0)[1] > 0.150
    T, f = eye.cameras_at(q), found(eye.cameras_at(q))
    assert abs(T[1, 3]) < 0.003 and abs(T[2, 0]) < 0.01 and abs(T[0, 0]) < 0.01                        # (its picture's wide side runs along the board's)
    uv = f.pixels(eye.must_see())
    assert np.abs((uv.min(0) + uv.max(0)) / 2 - np.array(HD) / 2).max() < 30
    rng, p, n = np.random.default_rng(1), eye.Placing(), 1000
    assert sum(not p.misses(found(eye.cameras_at(q + rng.uniform(-2, 2, 6) * DEG))) for _ in range(n)) >= 0.99 * n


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
def test_placed_with_the_lids_in(home):
    """Meeting point's nine lids on the table: it's found all the same, by the second look at most, and how it stands is right."""
    d, rng, p = C.Drawn("meeting"), np.random.default_rng(3), eye.Placing()
    q = eye.plan() + np.array([1.0, -0.8, 0.9, -1.0, 0.7, 1.2]) * DEG
    cubes = {c: (*B.POCKETS[k], B.CUBE / 2) for c, k in B.HOME.items()}
    for _ in range(2):
        says = p.see(C.rough(d.photo(1, C.standing({1: (q, 1.0)}), cubes, HD, held=C._slightly(rng)), rng))
        if says.found is not None:
            break
    assert says.fits, says.words
    k = p.keep(says)
    assert np.linalg.norm(eye.parts(k.q) - eye.parts(q), axis=1).max() < 0.02 and k.wrong < eye.WRONG
    d.close()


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
    assert says.fits and "another side of each cube" in says.words[0], says.words
    k = p.keep(says, img)
    assert k.q is None and eye.kept().q is None and 1000 * np.linalg.norm(k.found.T[:3, 3] - T[:3, 3]) < 1000 * k.found.within[0] < 80
    assert boardfind.moved(k.found, found(T), p.grid.corners) < 6, "the grid is where it is in the picture, whatever the zoom"
    assert eye.Watch(k, None).check(C.rough(d.photo(1, arms, {}, HD, held=held), rng)) < 1.5
    for turn in ([[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]]):                            # an empty grid looks the same from its four sides
        R = np.eye(4)
        R[:2, :2] = turn
        assert np.linalg.norm(p._its_side(img, replace(says.found, T=R @ says.found.T)).T[:3, 3] - says.found.T[:3, 3]) < 0.002
    d.close()


@draws
def test_the_cubes_say_which_side_a_stand_is_on():
    """Almost straight over the board, a little nearer arm 3 than arm 1: by its place alone it would be taken for a camera a quarter turn round."""
    d, rng, at = C.Drawn(), np.random.default_rng(5), np.array([0.05, 0.16, 0.76])
    z = (at - [0.02, 0.02, 0]) / np.linalg.norm(at - [0.02, 0.02, 0])
    x = np.cross([0, 0, 1.0], z) / np.linalg.norm(np.cross([0, 0, 1.0], z))
    T = np.r_[np.c_[x, np.cross(z, x), z, at], [[0, 0, 0, 1.0]]]
    arms = C.standing()
    d.photo(1, arms, {}, (64, 36))
    held = np.linalg.inv(d.camera(1)) @ T
    arms[1] = (arms[1][0], 1.0, arms[1][2] + [0, 0, 5.0], arms[1][3])                                # arm 1 itself out of the picture
    held[:3, 3] += np.linalg.inv(d.camera(1))[:3, :3] @ [0, 0, -5.0]
    cubes = {c: (*B.POCKETS[p], B.CUBE / 2) for c, p in {**B.HOME, "blue6": "C3", "orange2": "D2"}.items()}
    img, p = C.rough(d.photo(1, arms, cubes, HD, held=held), rng), eye.Placing(True)
    try:
        f = p.find(img)
    except boardfind.NotFound:
        f = p.find(img)                                                                              # the grid with its lids is tried every other time
    assert 1000 * np.linalg.norm(f.T[:3, 3] - T[:3, 3]) < 20
    d.close()
