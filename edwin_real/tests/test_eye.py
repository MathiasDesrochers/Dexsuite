"""Arm 1 that only looks (``eye.py``, ``boardfind.py``), on pretend pictures and in the pretend lab: where it stands, from the printed board in its
picture; what's said to who places it; nobody moves once it has moved; whole games by the command as typed."""

import json
import math
import os
import sys

import numpy as np
import pytest

from edwin_real import boardfind, eye, look, seats
from edwin_real import model as M
from edwin_real.guards import Refused
from edwin_real.pretendcam import Paper

pytest.importorskip("edwin_game.run")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import SQUARE, Lab  # noqa: E402
from test_afternoon import a_whole_game, records  # noqa: E402
from test_square import CAMERAS, THREE, WHO, marked, there  # noqa: E402

DEG = M.DEG
BOARDS = ("tictactoe", "tictactoe4")
HD = (1920, 1080)


def photo(q, scene="tictactoe", fov=boardfind.FOV, lens=(0.0, 0.0), cubes=(), fingers="closed", size=HD, seed=0):
    """Arm 1's picture with joints ``q``: a soft lens, noise. ``cubes``: where some stand."""
    from PIL import Image, ImageFilter

    from edwin_real import pretendcam
    from edwin_sim import eyecut

    w, T = eye.What(scene), eye.cameras_at(q)
    col = {p: w.t.L.COLORS[x.color] for p, x in w.t.pieces.items() if x.movable}
    side = next(x.size[0] for x in w.t.pieces.values() if x.movable)
    blocks = {p: type("B", (), dict(at=at, side=side)) for p, at in zip(col, cubes)}
    a = Paper(w.t).photo(T, fov, size, pretendcam.cubes(blocks, {k: p.xy for k, p in w.t.places.items()}, col, T, size, fov), eyecut.fingers_hide(fingers), lens)
    a = np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.8 * size[1] / 1080)), float)
    return np.clip(a * 0.85 + np.random.default_rng(seed).normal(0, 3, a.shape), 0, 255).astype(np.uint8)


def off(T, true):
    return 1000 * np.linalg.norm(T[:3, 3] - true[:3, 3]), math.degrees(np.linalg.norm(eye._apart(T, true)[3:]))


# ====================================================================== on paper
def test_the_joints_from_the_camera():
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = eye.plan() + rng.uniform(-8, 8, 6) * DEG
        assert np.abs(eye.joints(eye.cameras_at(q)) - q).max() < 1e-3 * DEG
    T = eye.cameras_at(eye.plan())
    T[:3, 3] += [0.6, 0, 0]
    assert eye.joints(T) is None                                 # out of its reach


@pytest.mark.parametrize("scene", BOARDS)
def test_where_it_stands_from_its_picture(scene):
    p, q = eye.Placing(scene), eye.plan() + np.array([2.0, -1.5, 1.5, -3.0, 2.0, 3.0]) * DEG
    f = p.find(photo(q, scene, fov=42.4))
    mm, deg = off(f.T, eye.cameras_at(q))
    print(f"{scene}: {mm:.1f} mm and {deg:.2f} deg off, it says {1000 * f.within[0]:.1f} and {f.within[1]:.2f}; zoom {f.fov:.2f}")
    assert mm < 5 and deg < 0.5 and np.abs(eye.joints(f.T) - q).max() < 1.5 * DEG


def test_the_sheets_taped_a_little_off():
    """The board is printed on several sheets: with each quarter 0.4 mm off, the place is as good as it says, no better."""
    w, q = eye.What("tictactoe"), eye.plan()
    paper = Paper(w.t)
    paper._draw()
    a, k = np.asarray(paper.im).copy(), round(0.0004 / Paper.DOT)
    i, j = round(paper.h + paper.lo[1] / Paper.DOT), round(-paper.lo[0] / Paper.DOT)                       # the board's middle in the drawing
    for part, by in (((slice(None, i), slice(None, j)), (k, k)), ((slice(i, None), slice(None, j)), (-k, k)), ((slice(None, i), slice(j, None)), (0, -k))):
        a[part] = np.roll(a[part], by, (0, 1))
    from PIL import Image

    paper.im = Image.fromarray(a)
    T = eye.cameras_at(q)
    f = eye.Placing("tictactoe").find(paper.photo(T, boardfind.FOV, HD))
    mm, deg = off(f.T, T)
    assert 0.3 < mm < 1000 * f.within[0] and deg < f.within[1] and 8 < 1000 * f.within[0] < 25


def test_it_says_when_it_can_not(tmp_path):
    p = eye.Placing("tictactoe")
    grey = np.full((1080, 1920, 3), 150, np.uint8)
    says = p.see(grey)
    assert not says.fits and says.found is None and "green outline" in says.words[1]
    with pytest.raises(boardfind.NotFound):                      # the other board lies there: three of its cells look like the 3x3, nearer
        p.find(photo(eye.plan(), "tictactoe4"))
    with pytest.raises(boardfind.NotFound):
        eye.Placing("tictactoe4").find(photo(eye.plan(), "tictactoe"))


def test_the_words_bring_it_to_its_place():
    """Somebody who turns the first joint it names, each time, by what it says, ends up where it fits."""
    p, q = eye.Placing("tictactoe"), eye.plan() + np.array([5.0, 4.0, -5.0, 6.0, -4.0, 5.0]) * DEG
    for k in range(12):
        says = p.see(photo(q, seed=k))
        if says.fits:
            break
        line = next(w for w in says.words if w.startswith("joint "))
        j, d = int(line[6]) - 1, float(line.split(": ")[1].split()[0])
        print(line)
        q[j] += math.copysign(d * DEG, eye.plan()[j] - q[j])
    assert says.fits and k < 10


def test_the_board_moves_in_its_picture():
    q = eye.plan() + 1.0 * DEG
    for scene in BOARDS:
        p = eye.Placing(scene)
        cells = [k for k, x in p.what[scene].t.places.items() if x.kind == "cell"]
        w = eye.Watch(p.keep(p.see(photo(q, scene)), write=False), p.what[scene], None)
        assert w.check(photo(q, scene, cubes=cells[:-1], seed=4)) < 1.0          # a full board changes nothing
        sunk = q.copy()
        sunk[2] += 1.0 * DEG
        for on in ((), cells[:-1]):
            with pytest.raises(Refused, match="has shifted in arm 1's picture"):
                w.check(photo(sunk, scene, cubes=on, seed=5))
        sunk[2] += 25.0 * DEG
        with pytest.raises(Refused, match="doesn't see the board where it was"):
            w.check(photo(sunk, scene, seed=6))


def test_the_picture_a_player_gets():
    """The board straight, as big as in the others', from the picture's own numbers."""
    from edwin_sim import eyecut
    from edwin_sim.armview import hull_area, to_pixels

    for scene in BOARDS:
        p = eye.Placing(scene)
        w = eye.Watch(p.keep(p.see(photo(eye.plan(), scene, fov=42.3, lens=(6, -5))), write=False), p.what[scene], None)
        rgb, info = w.picture(photo(eye.plan(), scene, fov=42.3, lens=(6, -5)), 4, (1280, 720))
        T, fov = np.array(info["camera_at"]), info["fov_deg"]
        uv, _ = to_pixels(T, p.what[scene].corners, (1280, 720), fov)
        share = hull_area(uv) / (1280 * 720)
        assert rgb.shape == (720, 1280, 3) and share > 0.8 * eyecut.share_wanted(p.what[scene].t)
        again = boardfind.find(rgb, p.what[scene].lines, T, spread=(0.02, 0.01), fov=fov)        # its lines are where the numbers say
        assert np.linalg.norm(again.pixels(p.what[scene].corners) - uv, axis=1).max() < 3


# ====================================================================== in the pretend lab
@pytest.fixture
def lab(tmp_path, monkeypatch):
    with Lab(tmp_path, monkeypatch, SQUARE, kind="square", eye_q=eye.plan() + np.array([1.5, -1.0, 1.0, -2.0, 1.0, 2.0]) * DEG) as x:
        there(x)
        marked(x)
        seats.give("camera", "CAM-V", 1)
        for n in THREE:
            for b in BOARDS:
                look.note_cable(f"N{n}", look.board(b, None, eye.TABLE), "free")
        monkeypatch.setattr(eye, "STILL_S", 0.3)
        yield x


def test_placed_watched_and_let_go(lab, capsys):
    seen = lambda: json.loads((lab.home / "last_seen.json").read_text())["N1"]                             # noqa: E731
    assert lab.edwin("--seat 4 --camera --go pose tictactoe") == 1 and "place arm 1 first" in capsys.readouterr().out
    assert lab.edwin("arm1 tictactoe --once --port 0") == 0
    k = eye.kept()
    assert np.abs(k.q - lab.eye_q).max() < 1.0 * DEG and np.abs(np.radians(seen()["q_deg"]) - lab.eye_q).max() < 1.0 * DEG and seen()["grip"] == 1.0
    assert "by its own camera" in seen()["when"] and (lab.home / "eye.jpg").exists()
    assert lab.edwin("--seat 4 --camera --go pose tictactoe") == 0                                        # its one look, from its own side
    assert lab.edwin("--seat 4 --camera --go grip close") == 0
    at = lab.arms[2].q.copy()
    lab.eye_q[2] += 1.0 * DEG                                                                             # arm 1 sinks a little
    capsys.readouterr()
    assert lab.edwin("--seat 2 --camera --go home") == 1 and "has shifted in arm 1's picture" in capsys.readouterr().out
    assert np.array_equal(at, lab.arms[2].q)                                                              # and nobody moved
    assert lab.edwin("--seat 2 --camera read") == 0 and lab.edwin("--seat 2 --camera --go --alone grip open") in (0, 1)
    assert lab.edwin("arm1 off") == 0 and eye.kept() is None
    assert lab.edwin("--seat 2 --camera --go grip close") == 0
    assert np.abs(np.radians(seen()["q_deg"]) - k.q).max() < 0.1 * DEG                                    # still kept away from
    assert lab.edwin("arm1 folded") == 0 and seen()["q_deg"] == [-6.0, 27.0, 158.0, -77.0, -17.0, -98.0] and "somebody's word" in seen()["when"]
    assert lab.edwin("--seat 4 --camera --go pose tictactoe --turned left") == 0                          # as before it stood up


def test_not_without_arm_1(lab):
    line = "--config edwin_game/configs/square_eye_tictactoe_seer.yaml --games 1 --real-arms --go"
    with pytest.raises(SystemExit, match="arm 1 isn't placed yet"):
        lab.play(line)


@pytest.mark.parametrize("n, kind", [(3, "seer"), (4, "seer"), (3, "scripted")])
def test_a_whole_game(lab, n, kind):
    name = lab.scene = "tictactoe" if n == 3 else "tictactoe4"
    more = " --conditions shared" if kind == "scripted" else ""
    assert lab.edwin(f"arm1 {name} --once --port 0") == 0
    turns, _ = a_whole_game(lab, f"--config edwin_game/configs/square_eye_{name}_{kind}.yaml{more} --games 1 --real-arms --go", n, True, WHO,
                            0.068 if n == 4 else None, lab.cube)
    assert {u["arm"] for u in turns} == {1, 2, 3, 4}
    if kind == "seer":
        assert all(a["engine"] == "ok" for u in turns for a in u["attempts"]), "a player read another board"
        assert {u["arm"]: u["picture"]["camera"] for u in turns} == {1: 2, 2: 4, 3: 3, 4: 1}
        assert all(u.get("who") == "player 4 decides from arm 1's camera, arm 4 moves its cube" for u in turns if u["arm"] == 4)
        assert not any(u.get("who") for u in turns if u["arm"] != 4)


@pytest.mark.parametrize("when", ("play", "picture"))
def test_it_sinks_during_a_game(lab, monkeypatch, when):
    """Arm 1 sinks by 1 degree at the elbow after the third move, or between the fourth player's picture and its move: nobody moves any more."""
    from edwin_real.game import RealMirror

    assert lab.edwin("arm1 tictactoe --once --port 0") == 0
    was, calls, at = getattr(RealMirror, when), [], []

    def then_it_sinks(self, *a, **k):
        r = was(self, *a, **k)
        calls.append(a)
        if len(calls) == {"play": 3, "picture": 4}[when]:
            lab.eye_q[2] += 1.0 * DEG
            at.append({n: s.q.copy() for n, s in lab.arms.items()})
        return r

    monkeypatch.setattr(RealMirror, when, then_it_sinks)
    lab.let_go.clear()
    r = lab.play("--config edwin_game/configs/square_eye_tictactoe_seer.yaml --games 1 --real-arms --go")
    x = records(next((lab.home / "runs" / r["run_id"] / "games").rglob("000000.jsonl")))
    assert len(lab.let_go) == 3 and x[-1]["status"].startswith("stopped")                                 # three moves, not a fourth
    assert any("has shifted in arm 1's picture" in json.dumps(u, ensure_ascii=False) for u in x if u["type"] == "stopped")
    assert at and all(np.abs(lab.arms[n].q - q).max() < 0.3 for n, q in at[0].items())                    # (deg) nobody has left its place


def test_every_line_as_typed(tmp_path, monkeypatch):
    """The list for the people at the arms: the marks, the looks and the first blocks with arm 1 folded, then arm 1 stands up, whole games, and folded
    again. ``test_square.py`` types the first part line by line."""
    with Lab(tmp_path, monkeypatch, SQUARE, kind="square", eye_q=eye.plan() + np.array([1.5, -1.0, 1.0, -2.0, 1.0, 2.0]) * DEG) as lab:
        there(lab)
        assert lab.edwin("arm1 folded") == 0
        order = (4, 2, 3)

        def each(line, arms=order):
            for n in arms:
                assert lab.edwin(f"--seat {n} {line}") == 0, (n, line)

        each("--camera --go touch")
        for n in (2, 3):
            each("--camera --go pose tictactoe", (n,))
            each("--camera pose tictactoe --cable-ok", (n,))
        for n in order:
            each("--camera --go move red1 C3 --from C2 --empty", (n,))
            each("--camera --go move red1 C3 --from C2", (n,))
        each("--camera --go grip close")
        # arm 1, by hand, its power off
        assert lab.edwin("look all") == 0 and lab.edwin("seat 1 --camera --which CAM-V") == 0
        assert lab.edwin("arm1 tictactoe --once --port 0") == 0
        each("--camera --go pose tictactoe", (4,))
        each("--camera pose tictactoe --cable-ok", (4,))
        for kind, more in (("scripted", " --conditions shared"), ("seer", "")):
            a_whole_game(lab, f"--config edwin_game/configs/square_eye_tictactoe_{kind}.yaml{more} --games 1 --real-arms --go", 3, True, WHO, None, lab.cube)
        # the 4x4's sheet
        lab.scene = "tictactoe4"
        assert lab.edwin("--seat 2 --camera --go home") == 1                                                # another board: arm 1 is placed again
        assert lab.edwin("arm1 tictactoe4 --once --port 0") == 0
        for n in order:
            each("--camera --go pose tictactoe4", (n,))
            each("--camera pose tictactoe4 --cable-ok", (n,))
        a_whole_game(lab, "--config edwin_game/configs/square_eye_tictactoe4_seer.yaml --games 1 --real-arms --go", 4, True, WHO, 0.068, lab.cube)
        each("--camera --go retract")


def test_the_seats_without_arm_1():
    assert CAMERAS[-1] == ("CAM-W", "table") and WHO[4] == 4
