"""Three real arms, four players, on pretend arms: the seats, the table's axes, whole games, the stops, what's missing."""

import json
import math
import os
import re
import threading
import time

import numpy as np
import pytest

from edwin_real import game as G
from edwin_real import guards, look, move, tables
from edwin_real import model as M
from edwin_real.driver import Arm
from edwin_real.place import Place
from edwin_sim import three_arms

run = pytest.importorskip("edwin_game.run")
CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "edwin_game", "configs")
DEG, LAB, TURNED = M.DEG, {1: 4, 2: 2, 3: 3}, {1: 2, 2: 3, 3: 4}
SET = {"robot": "gen3_lite", "arms": 3, "n": 3, "teams": {"A": [1, 3], "B": [2, 4]}, "turn_order": [1, 2, 3, 4]}


def place(arm, x, y, yaw):
    return G._marked(Place(arm, np.array([x, y, 0.0]), yaw * DEG))


# ---- which real arm is which arm of the table -------------------------------------------------------------------------
def test_the_seats_setting():
    assert tables.seats_of(SET) == LAB and tables.seats_of({**SET, "seats": {"1": 2, "2": 3, "3": 4}}) == TURNED
    assert tables.parse("2,3,4") == TURNED and tables.words(LAB) == "4,2,3"
    assert tables.seats_of({"robot": "gen3_lite"}) == {1: 1, 2: 2, 3: 3, 4: 4}
    for bad in ({1: 4, 2: 2}, {1: 4, 2: 4, 3: 3}, {1: 5, 2: 2, 3: 3}, {1: 4, 2: 2, 4: 3}, {1: "x", 2: 2, 3: 3}, [4, 2, 3]):
        with pytest.raises(tables.BadSeats, match="seats"):
            tables.seats_of({**SET, "seats": bad})
    for bad in ("", "4,2", "4,2,2", "a,b,c"):
        with pytest.raises(tables.BadSeats):
            tables.parse(bad)
    with pytest.raises(tables.BadSeats, match="goes with arms: 3"):
        tables.seats_of({"robot": "gen3_lite", "seats": LAB})


# One cell by hand: A1 of the 3x3, 110 mm left of the middle and 110 mm down, (-110, -110). The shared arm stands at (-320, 0) and
# faces +x: for it the cell is 210 mm ahead and 110 mm to its right: (210, -110) in its own axes.
CELL, IN_SHARED = [-0.110, -0.110, 0.0], [0.210, -0.110, 0.0]


@pytest.mark.parametrize("seats, stand", [
    # real 4 at the table's arm 1 (0, -320) facing +y, real 2 at its arm 2 (-320, 0) facing +x, real 3 at its arm 3 (0, 320) facing -y
    (LAB, [place(4, 0, -0.32, 90), place(2, -0.32, 0, 0), place(3, 0, 0.32, -90)]),
    # the table for four with arm 1's place empty: 2 at (-320, 0) facing +x, 3 at (0, 320) facing -y, 4 at (320, 0) facing -x. The
    # game's axes are a quarter turn from these: what is at (x, y) here is at (-y, x) in the game
    (TURNED, [place(2, -0.32, 0, 0), place(3, 0, 0.32, -90), place(4, 0.32, 0, 180)])])
def test_a_cell_a_place_and_a_look_in_the_shared_arms_own_axes(seats, stand):
    got = tables.fit({p.arm: p for p in stand}, seats)
    shared = got[seats[2]]
    assert shared.arm == seats[2] and shared.measured
    assert shared.pos == pytest.approx([-0.32, 0, 0], abs=1e-9) and shared.yaw == pytest.approx(0, abs=1e-9)
    assert shared.to_base(CELL) == pytest.approx(IN_SHARED, abs=1e-9)
    assert got[seats[1]].to_base(CELL) == pytest.approx([0.210, 0.110, 0], abs=1e-9)         # ahead 210, to its left 110
    assert got[seats[3]].to_base(CELL) == pytest.approx([0.430, -0.110, 0], abs=1e-9)        # ahead 430, to its right 110
    # player 2's first waiting place (-210, 142): 110 ahead, 142 to its left. Player 4's (-210, -142): to its right
    for player, y in ((2, 0.142), (4, -0.142)):
        x = three_arms.waiting("tictactoe")[player][0]
        assert shared.to_base([*x, 0]) == pytest.approx([0.110, y, 0], abs=1e-9)
    # turned right its camera is on the table's arm 1's side (-y), turned left on arm 3's (+y)
    for scene in ("tictactoe", "tictactoe4"):
        for side, sign in (("right", -1), ("left", 1)):
            T = look.camera_on_table(look.pose(scene, 2, side), shared)
            assert sign * T[1, 3] > 0.1 and T[2, 3] > 0.3, (scene, side, T[:3, 3])


def test_the_sheet_may_lie_turned():
    stand = {4: place(4, 0.004, -0.31, 92), 2: place(2, -0.325, 0.01, -3), 3: place(3, 0, 0.33, -90)}
    straight = tables.fit(stand, LAB)
    for k in range(4):
        got = tables.fit({r: tables.turn(p, k) for r, p in stand.items()}, LAB)
        for r in stand:
            assert got[r].pos == pytest.approx(straight[r].pos, abs=1e-9) and math.cos(got[r].yaw - straight[r].yaw) == pytest.approx(1)


def test_arms_that_stand_otherwise_are_refused():
    """The shared arm at the other end is the mirror image: the same three arms, but arm 4 then has it on its right."""
    mirror = {4: place(4, 0, -0.32, 90), 2: place(2, 0.32, 0, 180), 3: place(3, 0, 0.32, -90)}
    with pytest.raises(tables.BadSeats, match="--seats 3,2,4"):
        tables.fit(mirror, LAB)
    assert tables.fit(mirror, {1: 3, 2: 2, 3: 4})[2].pos == pytest.approx([-0.32, 0, 0], abs=1e-9)
    corner = {4: place(4, 0, -0.32, 90), 2: place(2, -0.63, -0.32, 90), 3: place(3, 0, 0.32, -90)}
    with pytest.raises(tables.BadSeats, match="arm 2 is .* mm and 90 degrees off") as e:
        tables.fit(corner, LAB)
    assert "arm 4" not in str(e.value) and "arm 3" not in str(e.value)


# ---- whole games --------------------------------------------------------------------------------------------------------
def records(path):
    return [json.loads(x) for x in open(path)]


def spots(n):
    from edwin_sim import layout_gen3_lite as L

    p = L.SIZES["ttt_pitch"][n]
    return {f"{'ABCD'[r]}{c + 1}": ((c - (n - 1) / 2) * p, (r - (n - 1) / 2) * p) for r in range(n) for c in range(n)}


def a_game(out, config, seats, monkeypatch, *more):
    """One whole game, and every cube let go over the board: [(real arm, where in the room (m))]."""
    from edwin_real.standin import StandIn

    monkeypatch.setenv("EDWIN_REAL_HOME", str(out / "home"))
    let_go, real = [], StandIn._do_SendGripperCommand

    def note(self, conn, req, ans):
        if req.gripper.finger[0].value < self.grip and self.block and abs(self.grip - M.grip_for(self.block)) < 0.01:
            let_go.append((int(self.serial[-1]), np.array(self.q) * DEG))
        return real(self, conn, req, ans)

    monkeypatch.setattr(StandIn, "_do_SendGripperCommand", note)
    r = run.main(["--config", os.path.join(CONFIGS, config), "--games", "1", "--backend", "real", "--run-id", "t", "--out", str(out),
                  *(["--seats", tables.words(seats)] if seats != LAB else []), *more])
    assert r["games_played"] == 1
    return records(next((out / "t" / "games").rglob("000000.jsonl"))), let_go


def check(r, let_go, seats, n, out):
    turns, end = [x for x in r if x["type"] == "turn" and x["result"] == "moved"], r[-1]
    assert end["status"] == "done" and end["table"] == {"agrees": True, "differences": {}, "arms_home": True}
    assert end["outcome"]["winner"] or end["outcome"]["draw"]
    assert {x["arm"] for x in turns} == {1, 2, 3, 4} and all(x["sim"]["ok"] and len(x["sim"]["tries"]) == 1 for x in turns)
    who = {1: seats[1], 2: seats[2], 3: seats[3], 4: seats[2]}
    assert [x["sim"]["real_arm"] for x in turns] == [who[x["arm"]] for x in turns] == [a for a, _ in let_go]
    # where each hand really opened: by the arm's joints and the place of the table it stands at, not by the places the game used
    at = {seats[1]: ((0, -0.32), 90), seats[2]: ((-0.32, 0), 0), seats[3]: ((0, 0.32), -90)}
    for x, (a, q) in zip(turns, let_go):
        R, p = M.frames(q)
        (bx, by), yaw = at[a]
        tip = M.rz(yaw * DEG) @ (p[5] + R[5] @ np.array([0, 0, M.TIP_CLOSED])) + [bx, by, 0]
        assert tip[:2] == pytest.approx(spots(n)[x["move"]["to"]], abs=0.002), x["move"]
    assert sorted(os.listdir(out / "t" / "arms")) == [f"arm{a}.jsonl" for a in sorted(seats.values())]
    spans = []
    for a in seats.values():
        t = None
        for x in records(out / "t" / "arms" / f"arm{a}.jsonl"):
            if x["what"] == "plan":
                t = x["t"]
            elif x["what"] == "done":
                spans.append((t, x["t"]))
    spans.sort()
    assert len(spans) >= 3 * len(turns) and all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "two arms moved at once"
    return turns


@pytest.mark.parametrize("config, seats, n", [("three_tictactoe_scripted.yaml", TURNED, 3), ("three_tictactoe4_scripted.yaml", LAB, 4)])
def test_a_whole_game(tmp_path, monkeypatch, config, seats, n):
    check(*a_game(tmp_path, config, seats, monkeypatch, "--conditions", "shared"), seats, n, tmp_path)


def test_a_whole_game_from_each_players_own_picture(tmp_path, monkeypatch):
    """The shared arm turns right for player 2 and left for player 4, and each picture is of the board as that player sees it."""
    from PIL import Image

    from edwin_game.picturecheck import check_live, check_read
    from edwin_real.pretendcam import read_code

    r, let_go = a_game(tmp_path, "three_tictactoe_seer.yaml", LAB, monkeypatch)
    turns = check(r, let_go, LAB, 3, tmp_path)
    assert all(a["engine"] == "ok" for x in turns for a in x["attempts"]), "a seer read another board"
    for x in turns:
        p, a = x["picture"], x["sim"]["real_arm"]
        assert (p["arm"], p["camera"], p["look"]) == (x["arm"], a, {2: "right", 4: "left"}.get(x["arm"]))
        with Image.open(p["path"]) as im:
            assert read_code(np.asarray(im))[0] == a
    out = [str(tmp_path / "t")]
    read, live = check_read(out), check_live(out)
    assert read["pictures"] == len(turns) and read["wrong"] == 0 and live["n_bad"] == 0, (read["bad"], live["bad"])


# ---- stopped halfway: the same as for any arm ------------------------------------------------------------------------------
def make(tmp_path, three, cams=None, album=None):
    from edwin_game.games import make_game

    g = make_game("tictactoe", SET if three else {k: v for k, v in SET.items() if k != "arms"}, 0)
    return G.RealMirror(g, False, str(tmp_path / ("three" if three else "four")), album, cams)


def halfway(mirror, arm, how, carrying):
    """In a thread: once this arm is well on its way (with a cube, or on its way to a look), stop it as another program does, or
    jam a joint."""
    s, start = mirror.pretend[arm], None

    def go():
        nonlocal start
        end = time.time() + 60
        while time.time() < end:
            held = s.block is not None and abs(s.grip - M.grip_for(s.block)) < 0.01
            if s.path is not None and (held or not carrying):
                start = s.q if start is None else start
                if np.abs(s.q - start).max() > 8:
                    break
            time.sleep(0.001)
        if how == "fault":
            s.fault()
        else:
            with Arm(s.ip, ("a", "b"), guards.Guards(body=mirror.table.links[arm].guards.body), port=s.port, say=lambda *_: None) as b:
                b.stop()

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t


def plain(words, arm):
    """The words without this arm's number, nor how far it was."""
    return re.sub(r"\d+(\.\d+)?", "#", words.replace(f"arm {arm}", "arm N"))


@pytest.mark.parametrize("how", ["stop", "fault"])
def test_stopped_halfway_on_a_move(tmp_path, how):
    said = {}
    for three, player, arm in ((False, 1, 1), (True, 4, 2)):
        m = make(tmp_path, three)
        try:
            mv = next(x for x in m.game.legal_moves(player))
            after = m.game.board0.copy()
            after.apply(mv.piece, mv.to)
            t = halfway(m, arm, how, True)
            r = m.play(player, mv.piece, mv.to, after.on)
            t.join(20)
            s = m.pretend[arm]
            assert not r["ok"] and r["tries"][-1]["crashed"] and len(r["tries"]) == 1 and r["ended"] is None
            assert mv.piece in r["differences"] and not r["arms_home"] and r["asked"]["arm"] == player
            assert s.path is None and not s.slowing
            said[three] = plain(r["reason"], arm)
            # and nobody plays on: the two others stay where they are
            other = next(x for x in m.game.legal_moves(1 if three else 2))
            no = m.play(other.arm, other.piece, other.to, {})
            assert not no["ok"] and f"arm {arm} " in no["reason"] and "refused before moving" in no["reason"]
        finally:
            m.close()
    assert said[True] == said[False] and said[True]


@pytest.mark.parametrize("how", ["stop", "fault"])
def test_stopped_halfway_on_a_look(tmp_path, how):
    from edwin_game.pictures import Album, PictureError

    class Cams:
        def take(self, seat):
            raise AssertionError("no picture: the arm never got there")

    said = {}
    for three, player, arm in ((False, 1, 1), (True, 2, 2), (True, 4, 2)):
        m = make(tmp_path, three, None, Album(str(tmp_path / "p")))
        m.cams = Cams()
        try:
            t = halfway(m, arm, how, False)
            with pytest.raises(PictureError) as e:
                m.picture(m.game, player, "own_picture")
            t.join(20)
            assert m.pretend[arm].path is None and not m.pretend[arm].slowing and not m.home()
            said[three, player] = plain(str(e.value), arm)
            assert f"arm {arm}'s picture" in str(e.value)
        finally:
            m.close()
    assert len(set(said.values())) == 1, said


def test_never_two_moves_at_once(tmp_path):
    """The shared arm asked for player 4 while it moves for player 2: refused, the move goes on."""
    from edwin_game.pictures import Album, PictureError

    m = make(tmp_path, True, None, Album(str(tmp_path / "p")))
    try:
        mv, got = next(x for x in m.game.legal_moves(2)), {}
        after = m.game.board0.copy()
        after.apply(mv.piece, mv.to)
        t = threading.Thread(target=lambda: got.update(m.play(2, mv.piece, mv.to, after.on)), daemon=True)
        t.start()
        while m.pretend[2].path is None:
            time.sleep(0.001)
        four = next(x for x in m.game.legal_moves(4))
        r = m.table.do_move(m.hand(4), four.piece, four.to)
        assert not r["ok"] and "one at a time" in r["reason"]
        with pytest.raises(PictureError, match="one at a time"):
            m.picture(m.game, 4, "own_picture")
        t.join(60)
        assert got["ok"] and got["agrees"]
    finally:
        m.close()


# ---- what this table needs, and no more --------------------------------------------------------------------------------------
@pytest.fixture
def lab(tmp_path, monkeypatch):
    """The real way in, up to the first connection, which is refused here: nothing outside this process is ever asked."""
    import edwin_real.__main__ as main
    from edwin_real import doctor, others, seats

    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    for a in (1, 2, 3, 4):
        seats.give("gen3_lite", f"S{a}", a)
    for p in (place(4, 0, -0.32, 90), place(2, -0.32, 0, 0), place(3, 0, 0.32, -90)):
        p.save(str(tmp_path / f"place_{p.arm}.json"))
    plugged = {f"S{a}": f"plug{a}" for a in (2, 3, 4)}

    class Reached(Exception):
        pass

    def together(*_, plug, **k):
        assert plug == plugged
        raise Reached()

    monkeypatch.setattr(main, "login", lambda *a, **k: ("a", "b"))
    monkeypatch.setattr(doctor, "gen3_serials", lambda *_: plugged)
    monkeypatch.setattr(others, "together", together)

    def start(three=True, **settings):
        from edwin_game.games import make_game

        base = SET if three else {k: v for k, v in SET.items() if k != "arms"}
        return G.RealMirror(make_game("tictactoe", {**base, **settings}, 0), True, str(tmp_path / "out"))

    return start, plugged, Reached, tmp_path


def test_a_missing_arm_is_named_and_the_broken_one_isnt(lab):
    start, plugged, Reached, home = lab
    with pytest.raises(Reached):                              # arm 1 has a seat and doesn't answer: this game doesn't need it
        start()
    for a in (2, 3, 4):
        kept = plugged.pop(f"S{a}")
        with pytest.raises(SystemExit) as e:
            start()
        assert f"the arm of seat {a} doesn't answer" in str(e.value) and "1" not in str(e.value)
        plugged[f"S{a}"] = kept
    os.remove(home / "place_3.json")
    with pytest.raises(SystemExit, match="where arm 3 stands isn't known"):
        start()


def test_seats_that_dont_match_the_marks_stop_the_start(lab):
    start, _, Reached, home = lab
    place(2, 0.32, 0, 180).save(str(home / "place_2.json"))
    with pytest.raises(SystemExit, match="--seats 3,2,4"):
        start()
    with pytest.raises(Reached):
        start(seats={1: 3, 2: 2, 3: 4})


def test_four_arms_still_need_all_four(lab):
    start, *_ = lab
    with pytest.raises(SystemExit, match="the arm of seat 1 doesn't answer"):
        start(three=False)


def test_a_missing_camera_is_named(monkeypatch):
    from edwin_real import cameras as C

    asked = []

    class Some:
        def __init__(self, seats, pretend=False):
            self.seats = seats
            asked.append(seats)

        def start(self):
            return self

        def state(self):
            return {str(s): {"state": "not plugged in" if s in (1, 3) else "on"} for s in self.seats}

        def close(self):
            asked.append("closed")

    monkeypatch.setattr(C, "Cameras", Some)
    with pytest.raises(SystemExit) as e:
        G.open_cameras(True, need=(2, 3, 4, "table"))
    assert "camera 3: not plugged in" in str(e.value) and "camera 1" not in str(e.value) and asked == [(2, 3, 4, "table"), "closed"]
    G.open_cameras(True, need=(2, 4, "table"))
    with pytest.raises(SystemExit, match="camera 1: not plugged in; camera 3"):
        G.open_cameras(True)
    assert asked[-2] == C.SEATS

    class Program(Some):                                      # the cameras' own program, with one camera less than asked
        def __init__(self, address):
            super().__init__((1, 2, 4, "table"))

    monkeypatch.setattr(C, "Remote", Program)
    with pytest.raises(SystemExit, match="camera 3: the cameras' program doesn't have it"):
        G.open_cameras(True, "http://x", (2, 3, 4, "table"))
    G.open_cameras(True, "http://x", (2, 4, "table"))         # its camera 1 is off: this table doesn't use it


def test_each_of_the_two_looks_is_watched_by_itself(tmp_path, monkeypatch, capsys):
    from edwin_real.__main__ import main

    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    place(1, -0.32, 0, 0).save(str(tmp_path / "place.json"))
    np.savez(tmp_path / "standin.npz", q=move.table_home(), grip=1.0)
    assert main(["--camera", "--go", "pose", "tictactoe4", "--turned", "right"]) == 0
    assert "--turned right --cable-ok" in capsys.readouterr().out
    assert main(["--camera", "pose", "tictactoe4", "--turned", "right", "--cable-ok"]) == 0
    assert [look.cable_seen("STAND-IN", x) for x in ("tictactoe4 right", "tictactoe4 left", "tictactoe4")] == ["free", "", ""]
    assert main(["--camera", "--go", "pose", "jenga", "--turned", "left"]) == 1          # no three-arm table for this one
    assert "jenga" in capsys.readouterr().out


# ---- the air, by another ruler than the planner's ----------------------------------------------------------------------------
@pytest.mark.parametrize("scene", ["tictactoe", "tictactoe4"])
def test_the_shared_arms_looks_keep_their_air(scene):
    """Both looks and the ways there, by ``others.py``'s ruler (each pair of parts), with the two other arms folded."""
    from edwin_real.others import Others, Seen

    places = tables.fit(tables.pretend(LAB), LAB)
    pl = move.planner(places[2], {4: places[4], 3: places[3]}, move.table_home())
    assert (pl.m.body_margin[pl.m.geom_bodyid] >= pl.m.geom_margin).all()
    o = Others({a: Seen(move.table_home(), 1.0, [("", places[a].pos, places[a].yaw)]) for a in (4, 3)}, (places[2].pos, places[2].yaw))
    link = type("L", (), {"read": lambda self: type("S", (), {"q": move.table_home()})})()
    for side in ("right", "left"):
        q = look.pose(scene, 2, side)
        there, _ = look.plan(pl, link, q)
        assert min(x for x, _ in o.nearest(q, 0.0).values()) > 0.080
        rows = there.q[np.unique(np.linspace(0, len(there.q) - 1, 60).astype(int))]
        assert min(x for r in rows for x, _ in o.nearest(r, 1.0).values()) > 0.060
