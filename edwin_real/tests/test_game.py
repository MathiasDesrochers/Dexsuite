"""A whole scripted game of tic-tac-toe on four pretend arms, through ``do_move``: one arm at a time, the others home."""

import json
import os

import numpy as np
import pytest

from edwin_real import game as G
from edwin_real import model as M
from edwin_real import move

run = pytest.importorskip("edwin_game.run")
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "..", "..", "edwin_game", "configs", "gen3_tictactoe_scripted.yaml")
ASK = ["--config", CONFIG, "--games", "1", "--backend", "real", "--run-id", "t"]


def records(path):
    return [json.loads(x) for x in open(path)]


def test_a_whole_game(tmp_path):
    out = run.main(ASK + ["--out", str(tmp_path)])
    assert out["games_played"] == 1
    r = records(tmp_path / "t" / "games" / "random" / "000000.jsonl")
    turns, end = [x for x in r if x["type"] == "turn" and x["result"] == "moved"], r[-1]
    assert end["status"] == "done" and end["table"] == {"agrees": True, "differences": {}, "arms_home": True}
    assert len(turns) >= 5 and all(x["sim"]["ok"] and len(x["sim"]["tries"]) == 1 for x in turns)
    # one arm at a time: no two arms' moves share a moment
    spans = []
    for a in G.ARMS:
        log = records(tmp_path / "t" / "arms" / f"arm{a}.jsonl")
        t = None
        for x in log:
            if x["what"] == "plan":
                t = x["t"]
            elif x["what"] == "done":
                spans.append((t, x["t"], a))
    spans.sort()
    assert len(spans) == 3 * len(turns)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "two arms moved at once"
    assert [a for _, _, a in spans[::3]] == [x["arm"] for x in turns]


def test_real_arms_need_a_go(tmp_path):
    with pytest.raises(SystemExit, match="not without --go"):
        run.main(ASK + ["--out", str(tmp_path), "--real-arms"])


@pytest.fixture
def mirror(tmp_path):
    from edwin_game.games import make_game

    g = make_game("tictactoe", {"robot": "gen3_lite", "n": 3, "teams": {"A": [1, 3], "B": [2, 4]}, "turn_order": [1, 2, 3, 4]}, 0)
    m = G.RealMirror(g, False, str(tmp_path))
    m.game = g
    yield m
    m.close()


def first(m, arm=1):
    mv = next(x for x in m.game.legal_moves(arm))
    after = m.game.board0.copy()
    after.apply(mv.piece, mv.to)
    return mv, after.on


@pytest.mark.parametrize("wrong, says", [("elbow", "arm 3 isn't home"), ("fault", "arm 3 is in fault"), ("open", "fingers open"),
                                         ("gone", "")])
def test_nobody_moves_unless_the_others_are_right(mirror, wrong, says):
    s = mirror.pretend[3]
    if wrong == "elbow":
        s.q = s.q + np.array([0, 3.0, 0, 0, 0, 0])
    elif wrong == "fault":
        s.fault()
    elif wrong == "open":
        s.grip = s._grip_to = 0.2
    else:
        s.mute()
    mv, want = first(mirror)
    r = mirror.play(1, mv.piece, mv.to, want)
    assert not r["ok"] and says in r["reason"] and not r["agrees"]
    assert not {"ExecuteWaypointTrajectory", "SendGripperCommand"} & set(mirror.pretend[1].calls)


@pytest.fixture
def numbered(tmp_path, monkeypatch):
    """Four pretend arms that stand for the real ones: each with its number and its seat, found and connected to as those are. Where they
    stand isn't written down yet (``marks``)."""
    from edwin_real import doctor, driver, seats
    from edwin_real.standin import StandIn

    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    monkeypatch.setenv("EDWIN_ARM_LOGIN", "a:b")
    with G.contextlib.ExitStack() as st:
        s = {n: st.enter_context(StandIn(q=move.table_home(), rate=10, serial=f"N{n}")) for n in G.ARMS}
        for n, x in s.items():
            x.grip = x._grip_to = 1.0
            x.leaves = True
            seats.give("gen3_lite", f"N{n}", n)
        real, at = driver.Arm, {f"N{n}": x.port for n, x in s.items()}
        monkeypatch.setattr(doctor, "gen3_serials", lambda login: {k: k for k in at})
        monkeypatch.setattr(driver, "Arm", lambda ip, login, g, plug, expect, **kw: real("127.0.0.1", login, g, port=at[expect], expect=expect, **kw))
        yield s


def marks(tmp_path, *arms):
    from edwin_real.place import nominal

    for n in arms:
        G._marked(nominal(n)).save(str(tmp_path / f"place_{n}.json"))


def test_the_real_ones_know_each_other(numbered, tmp_path):
    """A game's start on real arms: it wants every arm's marks, and every move is checked against where the three others are."""
    from edwin_game.games import make_game

    g = make_game("tictactoe", {"robot": "gen3_lite", "n": 3, "teams": {"A": [1, 3], "B": [2, 4]}, "turn_order": [1, 2, 3, 4]}, 0)
    marks(tmp_path, 1, 2, 3)
    with pytest.raises(SystemExit, match="where arm 4 stands isn't known"):
        G.RealMirror(g, True, str(tmp_path))
    marks(tmp_path, 4)
    m = G.RealMirror(g, True, str(tmp_path), speed=4)
    m.game = g
    try:
        links = m.table.links
        assert set(links) == set(G.ARMS) and m.serials[2] == "N2"
        assert all(set(a.guards.others.links) == set(G.ARMS) - {n} and a.guards.camera for n, a in links.items())
        numbered[1].block = 0.040
        mv, want = first(m)
        assert m.play(1, mv.piece, mv.to, want)["ok"]
    finally:
        m.close()


def test_a_whole_game_the_way_real_arms_play_it(numbered, tmp_path, monkeypatch):
    """The command for the real arms, whole, on numbered pretend ones: no move is refused because of another arm, and by what each arm
    said on its way none came nearer to another than the check allows."""
    from edwin_real import others
    from edwin_real.place import nominal

    marks(tmp_path, *G.ARMS)
    real = move.RealTable.do_move

    def there_is_a_cube(self, arm, piece, *a, **kw):
        numbered[arm].block = self.blocks[piece].side
        return real(self, arm, piece, *a, **kw)

    monkeypatch.setattr(move.RealTable, "do_move", there_is_a_cube)
    out = run.main(ASK + ["--out", str(tmp_path), "--real-arms", "--go", "--arm-speed", "4"])
    r = records(tmp_path / "t" / "games" / "random" / "000000.jsonl")
    turns = [x for x in r if x["type"] == "turn" and x["result"] == "moved"]
    assert out["games_played"] == 1 and r[-1]["status"] == "done" and len(turns) >= 5
    assert r[-1]["table"] == {"agrees": True, "differences": {}, "arms_home": True}
    assert [t["reason"] for x in turns for t in x["sim"]["tries"]] == ["done"] * len(turns)
    pair, home, near = others.Pair(True), move.table_home(), {}
    for n in G.ARMS:
        log, = (tmp_path / "t" / "arms").glob(f"*-game-arm{n}.jsonl")
        o = others.Others({k: others.Seen(home, 1.0, [("", nominal(k).pos, nominal(k).yaw)]) for k in G.ARMS if k != n},
                          (nominal(n).pos, nominal(n).yaw), pair)
        at = [x for x in records(log) if x["what"] == "at"][::3]
        near[n] = min([d for x in at for d, _ in o.nearest(x["q"], x["grip"]).values()], default=9.0)
    print("moves:", len(turns), " nearest to another arm (mm):", {n: round(1000 * d) for n, d in near.items()})
    assert min(near.values()) > others.KEEP_MARKS


def test_a_missed_cube_is_tried_again(mirror):
    mv, want = first(mirror)
    r = mirror.play(1, mv.piece, mv.to, want, retries=1, fail_tries=1)
    assert r["ok"] and r["agrees"] and [x["ok"] for x in r["tries"]] == [False, True] and "nothing" in r["tries"][0]["reason"]


def test_how_fast_the_arms_go_is_asked_once(mirror, monkeypatch, tmp_path):
    seen, real = [], mirror.table.do_move
    monkeypatch.setattr(mirror.table, "do_move", lambda *a, speed: seen.append(speed) or real(*a, speed=speed))
    mirror.speed = 3.0
    mv, want = first(mirror)
    assert mirror.play(1, mv.piece, mv.to, want)["ok"] and seen == [3.0]
    with pytest.raises(ValueError, match="speed goes from"):
        G.opener(False, False, str(tmp_path), speed=5)


def test_a_fault_on_the_way_stops_the_game(mirror):
    import threading
    import time

    s = mirror.pretend[1]

    def jam():
        while s.block is None or abs(s.grip - M.grip_for(s.block)) > 0.01 or s.path is None:
            time.sleep(0.002)
        s.fault()

    threading.Thread(target=jam, daemon=True).start()
    mv, want = first(mirror)
    r = mirror.play(1, mv.piece, mv.to, want)
    assert not r["ok"] and r["tries"][-1]["crashed"] and len(r["tries"]) == 1
    assert r["ended"] is None and mv.piece in r["differences"] and not r["arms_home"]


def test_where_they_wait_is_inside_the_limits():
    assert (np.abs(move.table_home()) < M.LIMIT - 3 * M.DEG).all()


# ---- with the cameras: every arm looks with its own before it plays ---------------------------------------------------
SEER = os.path.join(HERE, "..", "..", "edwin_game", "configs", "play_tictactoe_seer.yaml")


@pytest.fixture(scope="module")
def looked(tmp_path_factory):
    """One whole game: four pretend arms, five pretend cameras, free agents that decide from their own picture's colours."""
    home, out = tmp_path_factory.mktemp("home"), tmp_path_factory.mktemp("out")
    old = os.environ.get("EDWIN_REAL_HOME")
    os.environ["EDWIN_REAL_HOME"] = str(home)
    r = run.main(["--config", SEER, "--conditions", "own", "--games", "1", "--backend", "real", "--run-id", "t", "--out", str(out)])
    os.environ.pop("EDWIN_REAL_HOME") if old is None else os.environ.update(EDWIN_REAL_HOME=old)
    assert r["games_played"] == 1
    return out / "t"


def test_a_whole_game_from_the_cameras_pictures(looked):
    """Check 4: picture, fingerprint, turn and arm agree on every turn, and each picture's light came after the arm's stop."""
    from PIL import Image

    from edwin_game.pictures import fingerprint
    from edwin_real.pretendcam import read_code

    r = records(looked / "games" / "own" / "000000.jsonl")
    turns = [x for x in r if x["type"] == "turn"]
    assert r[-1]["status"] == "done" and r[-1]["table"] == {"agrees": True, "differences": {}, "arms_home": True}
    moved = [x for x in turns if x["result"] == "moved"]
    assert len(moved) >= 5 and all(a["engine"] == "ok" for x in moved for a in x["attempts"]), "a seer read another board"
    files = set()
    for x in moved:
        p = x["picture"]
        assert (p["arm"], p["camera"], p["turn"], p["way"]) == (x["arm"], x["arm"], x["turn"], "pretend")
        assert fingerprint(p["path"]) == p["sha256"] and p["path"] not in files
        files.add(p["path"])
        with Image.open(p["path"]) as im:
            seat, t, turned = read_code(np.asarray(im))
        assert seat == x["arm"] and turned == p["turned"]
        assert p["asked"] >= p["stopped"] and p["began"] >= p["stopped"], "its light came before the arm stood still"
        assert p["off_pose_deg"] < 0.5 and os.path.isfile(x["sim"]["wide_picture"])


def test_the_pictures_pass_the_sims_own_check(looked):
    from edwin_game.picturecheck import check_live, check_read

    read, live = check_read([str(looked)]), check_live([str(looked)])
    assert read["pictures"] >= 5 and read["wrong"] == 0, read["bad"]
    assert live["n_bad"] == 0, live["bad"]


def test_a_picture_from_before_the_stop_is_refused(mirror, tmp_path):
    from edwin_game.pictures import Album, PictureError
    from edwin_real.cameras import Shot
    from edwin_real.webcam import CameraError

    class Cams:
        def __init__(self, seat, late):
            self.seat, self.late = seat, late

        def take(self, seat):
            if self.late is None:
                raise CameraError("camera 1: no picture in 20 s")
            t = __import__("time").time()
            return Shot(np.zeros((90, 160, 3), np.uint8), self.seat, t, t + self.late, {})

    mirror.album = Album(str(tmp_path / "p"))
    for cams, says in ((Cams(1, -5.0), "before the arm stood still"), (Cams(2, 0.1), "picture of camera 2"), (Cams(1, None), "no picture in")):
        mirror.cams = cams
        with pytest.raises(PictureError, match=says):
            mirror.picture(mirror.game, 1, "own_picture")
        assert mirror.home(), "the arm didn't come back"
    mirror.cams = Cams(1, 0.1)
    assert os.path.isfile(mirror.picture(mirror.game, 1, "own_picture"))
    mirror.table.blocks[next(iter(mirror.table.blocks))].at = None
    with pytest.raises(PictureError, match="isn't the game's board"):
        mirror.picture(mirror.game, 1, "own_picture")


def test_the_stop_is_never_noted_later_than_it_was(monkeypatch):
    """Rounded up, it made a good picture look older than the stop, and stopped a game (29 Dec)."""
    from edwin_real import look

    class Still:
        def read(self):
            return type("S", (), {"still": True})

    monkeypatch.setattr(look.time, "sleep", lambda s: None)
    for t in (1798596791.0006, 1798596791.0009, 1798596791.5):
        monkeypatch.setattr(look.time, "time", lambda t=t: t)
        assert t - 0.0011 < look.stands_still(Still())["stopped"] <= t


def test_a_real_arm_looks_only_where_its_cable_was_watched(tmp_path, monkeypatch):
    from edwin_real import look

    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    assert look.cable_seen("A", "tictactoe") == ""
    look.note_cable("A", "tictactoe", "tried")
    look.note_cable("A", "connect4", "free")
    assert (look.cable_seen("A", "tictactoe"), look.cable_seen("A", "connect4"), look.cable_seen("B", "connect4")) == ("tried", "free", "")


def test_the_pose_command(tmp_path, monkeypatch, capsys):
    from edwin_real import look
    from edwin_real.__main__ import main
    from edwin_real.place import nominal

    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    G._marked(nominal(1)).save(str(tmp_path / "place.json"))
    np.savez(tmp_path / "standin.npz", q=move.table_home(), grip=1.0)
    assert main(["--go", "pose", "tictactoe"]) == 1 and "add --camera" in capsys.readouterr().out
    assert main(["--camera", "pose", "tictactoe", "--cable-ok"]) == 1 and "do that first" in capsys.readouterr().out
    assert main(["--camera", "--go", "pose", "nothing"]) == 1
    assert main(["--camera", "--go", "pose", "tictactoe"]) == 0
    assert look.cable_seen("STAND-IN", "tictactoe") == "tried"
    assert main(["--camera", "pose", "tictactoe", "--cable-ok"]) == 0 and look.cable_seen("STAND-IN", "tictactoe") == "free"
