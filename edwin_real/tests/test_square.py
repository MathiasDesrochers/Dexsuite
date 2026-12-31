"""The table as it was built, on pretend arms (``lab.py``): the corners of a square, the board at 45 degrees, the hands leaning. Every
command as typed for the real ones: the marks each arm reaches, the looks, a cube, whole games, arm 1 broken at its corner."""

import os
import sys

import numpy as np
import pytest

from edwin_real import look, move, seats, sheet, tables
from edwin_real import model as M
from edwin_real import place as P

pytest.importorskip("edwin_game.run")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import SQUARE, Lab  # noqa: E402
from test_afternoon import a_whole_game  # noqa: E402

DEG = M.DEG
THREE = (2, 4, 3)
WHO = {1: 2, 2: 4, 3: 3, 4: 4}                       # {player: the real arm that plays for it}
SET = {"robot": "gen3_lite", "arms": 3, "table": "square"}
CAMERAS = (("CAM-X", 4), ("CAM-Y", 2), ("CAM-Z", 3), ("CAM-W", "table"))
POINTS = {2: (1, 2, 5, 6), 3: (3, 4, 5, 6), 4: (1, 4, 5, 6)}


def there(lab):
    """The arms where they wait, fingers closed, their cameras on the hands."""
    for n in THREE:
        s = lab.arms[n]
        s.q, s.grip, s._grip_to = move.table_home() / DEG, 1.0, 1.0
    for c, n in CAMERAS:
        seats.give("camera", c, n)


def marked(lab):
    for n in THREE:
        p = lab.true[n]
        p.marks, p.check, p.lean, p.when = {1: np.zeros(3)}, 0.0, 0.0, "pretend"
        p.save(str(lab.home / f"place_{n}.json"))


def watched():
    for n in THREE:
        for b in ("tictactoe", "tictactoe4"):
            for side in ("right", "left") if n == 4 else (None,):
                look.note_cable(f"N{n}", look.board(b, side, "square"), "free")


def test_who_is_who(tmp_path, monkeypatch):
    assert tables.seats_of(SET) == {1: 2, 2: 4, 3: 3} and {r: round(a[0] / DEG) for r, a in tables.leans(SET).items()} == {2: 10, 4: 5, 3: 10}
    assert tables.leans({"robot": "gen3_lite", "arms": 3}) == {} == tables.leans({"robot": "gen3_lite"})
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    assert P.square_arm(2) is None and P.points(2) == (1, 2, 3, 4)
    with Lab(tmp_path, monkeypatch, SQUARE, kind="square"):
        assert [P.square_arm(n) for n in THREE] == [1, 2, 3] and {n: P.points(n) for n in THREE} == POINTS
        with pytest.raises(P.BadMarks, match="none of its three places"):
            P.square_arm(1)
        stand = {n: P.nominal(n) for n in THREE}
        for k in range(4):                          # the sheet may lie turned
            got = tables.fit({r: tables.turn(p, k) for r, p in stand.items()}, tables.seats_of(SET), "square")
            assert np.allclose(got[4].pos, [-0.3925, 0, 0.045], atol=1e-9)
        with pytest.raises(tables.BadSeats, match="--seats 2,4,3"):
            tables.fit(stand, {1: 3, 2: 4, 3: 2}, "square")


def test_the_marks_with_the_cameras_on(tmp_path, monkeypatch, capsys):
    with Lab(tmp_path, monkeypatch, SQUARE, kind="square") as lab:
        there(lab)
        for n in THREE:
            lab.arms[n].q += 0.3                    # as an arm comes to rest: not exactly there
            assert lab.edwin(f"--seat {n} --camera --go touch") == 0
            p, true = P.kept(n), lab.true[n]
            off, turn = 1000 * np.linalg.norm(p.pos - true.pos), abs(p.yaw - true.yaw) / DEG
            print(f"arm {n}: its place is {off:.2f} mm and {turn:.2f} deg off, by {tuple(p.marks)}")
            assert tuple(p.marks) == POINTS[n] and off < 1.5 and turn < 0.4
        for n in THREE:                             # a look at each: also over the ones it only reaches leaning
            for k in (*POINTS[n][:2], "C4", "C2"):
                assert lab.edwin(f"--seat {n} --camera --go hover {k}") == 0
                xy = P.on_table(k)[:2] if isinstance(k, int) else np.array(sheet.SPOTS[k]) / 1000
                assert np.linalg.norm(lab.tip(n)[:2] - xy) < 0.003
            assert lab.edwin(f"--seat {n} --camera --go home --table") == 0


def test_the_looks_and_a_cube(tmp_path, monkeypatch):
    with Lab(tmp_path, monkeypatch, SQUARE, kind="square") as lab:
        there(lab)
        marked(lab)
        assert lab.edwin("--seat 4 --camera --go pose tictactoe") == 1 and lab.edwin("--seat 2 --camera --go pose tictactoe --turned left") == 1
        for b in ("tictactoe", "tictactoe4"):
            for n, turned in ((2, ""), (3, ""), (4, " --turned right"), (4, " --turned left")):
                assert lab.edwin(f"--seat {n} --camera --go pose {b}{turned}") == 0
                assert lab.edwin(f"--seat {n} --camera pose {b}{turned} --cable-ok") == 0
        for n in THREE:
            assert lab.edwin(f"--seat {n} --camera --go grip close") == 0
        for n in THREE:
            for more in (" --height 150 --empty", " --empty", ""):
                assert lab.edwin(f"--seat {n} --camera --go move red1 C3 --from C2{more}") == 0
            assert lab.edwin(f"--seat {n} --camera --go grip close") == 0
        assert [a for a, _ in lab.let_go] == list(THREE)
        for a, q in lab.let_go:
            assert np.linalg.norm(lab.cube(a, q)[:2] - move.places()["C3"]) < 0.004


@pytest.mark.parametrize("n, kind", [(3, "seer"), (4, "seer"), (3, "scripted"), (4, "scripted")])
def test_a_whole_game(tmp_path, monkeypatch, capsys, n, kind):
    with Lab(tmp_path, monkeypatch, SQUARE, kind="square") as lab:
        there(lab)
        marked(lab)
        watched()
        name = "tictactoe" if n == 3 else "tictactoe4"
        more = " --conditions shared" if kind == "scripted" else ""
        turns, _ = a_whole_game(lab, f"--config edwin_game/configs/square_{name}_{kind}.yaml{more} --games 1 --real-arms --go", n, True, WHO,
                                0.068 if n == 4 else None, lab.cube)
        if kind == "seer":
            assert all(a["engine"] == "ok" for u in turns for a in u["attempts"]), "a player read another board"
            assert {u["picture"]["camera"] for u in turns} == set(THREE)
        assert {u["arm"] for u in turns} == {1, 2, 3, 4}


def test_every_line_as_typed(tmp_path, monkeypatch):
    """From folded arms to folded arms, in the order of the list for the people at the arms; the holders go on here too."""
    with Lab(tmp_path, monkeypatch, SQUARE, kind="square") as lab:
        for c, n in CAMERAS[3:]:
            seats.give("camera", c, n)
        order = (4, 2, 3)

        def each(line, arms=order):
            for n in arms:
                assert lab.edwin(f"--seat {n} {line}") == 0, (n, line)

        for n in order:
            each("--go grip close", (n,))
            each("--go home --table", (n,))
        each("--go holder")
        assert lab.edwin("look all") == 0 and lab.edwin("--go match") == 0
        assert {n: seats.serial_at("camera", n) for n in order} == {4: "CAM-X", 2: "CAM-Y", 3: "CAM-Z"}
        for n in order:
            each("--camera --go grip close", (n,))
            each("--camera --go home --table", (n,))
        each("--camera --go touch")
        for n, k in ((4, 1), (2, 1), (3, 3)):
            each(f"--camera --go hover {k}", (n,))
            each("--camera --go home --table", (n,))
        for n, turned in ((2, ""), (3, ""), (4, " --turned right"), (4, " --turned left")):
            each(f"--camera --go pose tictactoe{turned}", (n,))
            each(f"--camera pose tictactoe{turned} --cable-ok", (n,))
        for n in order:
            for more in (" --height 150 --empty", " --empty", ""):
                each(f"--camera --go move red1 C3 --from C2{more}", (n,))
        each("--camera --go grip close")
        a_whole_game(lab, "--config edwin_game/configs/square_tictactoe_scripted.yaml --conditions shared --games 1 --real-arms --go", 3, True, WHO, None, lab.cube)
        each("--camera --go retract")


def test_the_mats_to_print():
    from edwin_real import mat

    for scene, pitch in (("tictactoe", 110), ("tictactoe4", 68)):
        for paper in mat.PAPER:
            data, nx, ny = mat.draw(scene, "square", paper)
            assert (nx, ny) == (2, 3) and data.count(b"/Type /Page ") == 6 and f"each cell {pitch} mm".encode() in data
            assert data.count(b"player 1, red") == 6 * (3 if scene == "tictactoe" else 4)          # on every page, each with its own window
