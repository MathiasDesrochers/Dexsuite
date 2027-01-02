"""The door in front of the real table's own code, on pretend arms and cameras: a player from outside decides, and nothing moves that nobody let through.
It needs the real arms' driver and Kinova's package, so it's skipped on a computer that has only the games."""

import contextlib
import gc
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("kortex_api")
real = pytest.importorskip("edwin_real.table")

from fourarms import receiver as way_in                          # noqa: E402
from fourarms.door import Door                                   # noqa: E402
from fourarms.panel import Panel                                 # noqa: E402
from fourarms.tests.test_panel import Page, in_thread, log       # noqa: E402
from fourarms.tests.test_receiver import Caller                  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")        # Kinova's own code


@pytest.fixture(scope="module", autouse=True)
def room():
    """The tests before these leave every drawn table they used in memory, some 500 MB each. This table needs that room."""
    from fourarms import drawn

    def close():
        for p in drawn.Painter._made.values():
            p.renderer.close()
        drawn.Painter._made.clear()
    if drawn.Painter._made:
        drawn.Painter.thread().submit(close).result()
        drawn._ends[:] = [f for f in drawn._ends if f.__self__._gl_context is not None]
        gc.collect()


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setattr(way_in, "GOODBYE", 0.3)
    with Panel(str(tmp_path / "runs"), str(tmp_path / "models.ini"), 0) as p:
        it = Page(p)
        yield it
        it.server.shutdown()
        it.server.server_close()


class Joints:
    """Where the pretend arms' joints and fingers truly are, looked at all the time: has anything moved since?"""

    def __init__(self, table):
        self.arms = table.standins

    def now(self) -> np.ndarray:
        return np.array([[*a.q, 100 * a.grip] for a in self.arms.values()])

    def still(self, seconds: float) -> bool:
        was, end = self.now(), time.monotonic() + seconds
        while time.monotonic() < end:
            if np.abs(self.now() - was).max() > 1e-9:
                return False
            time.sleep(0.005)
        return True


def says(x: dict, cell: str) -> str:
    """The answer that means this cell of the people's board, from this seat: the player itself only ever sees its own rows."""
    from fourarms.settings import Settings
    from fourarms.tell import answer_of

    return json.dumps(answer_of(Settings(), x["seat"], cell))


def test_nothing_moves_before_the_door_and_the_yes_and_stop_stops_in_the_middle(page, capsys):
    me = Caller(page.p.receiver, page.do("invite")["ticket"])
    me("/join", {"seats": [2, 4, 3, 1], "name": "theirs"})
    page.do("one", on=False)                                     # whatever was chosen for the sim: at arms like the real ones it starts closed, one move at a time
    assert page.start(table="real", team="outside", see="picture", tries=4) == {}
    x = me.turn(2)
    joints = Joints(page.p.table)
    assert x["picture"] and joints.still(0.5) and page.p.table.s.speed == page.p.speed == 3.0 and not page.p.table.s.go, "a picture needs no move"
    me("/answer", {"turn": x["turn"], "text": says(x, "C3")})
    s = page.until(lambda s: s["door"]["wants"], 30)
    w = s["door"]["wants"]
    assert s["door"]["arms"] == [2, 3, 4] and not s["door"]["open"] and s["door"]["one"]
    assert w["arm"] == w["seat"] == 2 and w["start"].startswith("2-") and w["end"] == "C3"
    for k, a in page.p.table.links.items():                      # the table's own hands on an arm, past the runner: the same answer
        with pytest.raises(Exception, match="the door is closed"):
            a.gripper(0.5)
        with pytest.raises(Exception, match="the door is closed"):
            a.follow(None)
    assert page.do("yes", id=w["id"])["no"] == "the door is closed" and joints.still(1.5), "closed: nothing moves"
    page.do("open", on=True)
    assert joints.still(1.5), "open, and nobody said yes: nothing moves"
    page.p.seen = 0.0
    page.p.door.let(yes=w["id"])
    assert joints.still(1.0), "nobody has the page open: nothing moves"
    was = joints.now()
    page.until(lambda s: np.abs(joints.now() - was)[:, :6].max() > 25, 60)   # the page is back, and the arm (not only its fingers) is well on its way
    t0 = time.monotonic()
    said = []
    th = threading.Thread(target=lambda: said.extend(page.do("stop")["said"]))
    th.start()
    last, still = joints.now(), None
    while still is None:
        time.sleep(0.01)
        at = joints.now()
        still, last = (time.monotonic() - t0 if np.abs(at - last).max() < 1e-9 else None), at
    th.join()
    assert len(said) == 3 and sum("stopped in" in x for x in said) == 1 and sum("stands still" in x for x in said) == 2, said
    assert joints.still(2.0), "it stays where it stopped"
    s = page.until(lambda s: s["phase"] == "stopped")
    (t,) = [r for r in log(s) if r["kind"] == "turn"]
    assert t["choice"] == "C3" and "stopped" in t["moved"] and s["game"]["end"]["status"] == "stopped" and "between" in s["why"]
    assert me("/next", {"seat": 2})[1]["over"] == [{"status": "stopped"}], "the player hears that it stopped, and nothing of the arms"
    assert not s["door"]["open"]
    assert not s["by_hand"] and page.do("reset") == {}
    s = page.until(lambda s: s["phase"] == "idle")
    assert s["by_hand"].startswith("Put the table right by hand") and "between" in s["why"] and s["by_hand"] in "".join(s["lines"][-3:])
    with capsys.disabled():
        print(f"\n  stopped {1000 * still:.0f} ms after the click, in the middle of a move. {[x for x in said if 'stopped in' in x][0]} (the pretend arms live {real.RATE:g} times faster)")


@pytest.mark.parametrize("game", ["connect5", "meeting"])
def test_a_whole_game_through_the_open_door(page, game):
    me = Caller(page.p.receiver, page.do("invite")["ticket"])
    assert page.start(table="real", team="outside", see="picture", game=game, tries=3, rounds=2) == {}
    me.plays(lambda x: says(x, {2: "A1", 4: "B2", 3: "E5", 1: "D4"}[x["seat"]]) if game == "connect5" else json.dumps({"plate": x["answer"]["plate"][x["number"] % 2]}))
    page.until(lambda s: s["door"]["arms"], 60)
    page.do("open", on=True)
    n, asked = 0, []
    while True:                                                  # a yes for each move, and one for putting all the cubes back
        s = page.until(lambda s: s["phase"] in ("idle", "stopped") or s["door"]["wants"] and s["door"]["wants"]["id"] > n, 120)
        if s["phase"] == "idle":
            break
        assert s["phase"] == "playing", s["why"]
        w = s["door"]["wants"]
        n = w["id"]
        asked.append(w)
        assert page.do("yes", id=n) == {}
    turns = [r for r in log(s) if r["kind"] == "turn"]
    moved, was = [r["moved"] for r in turns if isinstance(r.get("moved"), dict)], {}
    goes = [(was.get(r["seat"]), was.update({r["seat"]: r["choice"]}))[0] != r["choice"] for r in turns]      # a cube that's told to stay on its plate isn't picked up
    assert log(s)[-1]["status"] == "finished" and len(turns) == (3 if game == "connect5" else 8) and len(moved) == sum(goes) >= len(turns) / 2
    assert [(w["arm"], w["cube"], w["start"], w["end"]) for w in asked if w["kind"] == "move"] == [(m["arm"], m["cube"], m["start"], m["end"]) for m in moved], "each was named before it moved"
    assert [w["kind"] for w in asked].count("back") == 1 and asked[-1]["kind"] == "back" and not s["door"]["open"] and not s["door"]["arms"]
    assert 1 not in {w["arm"] for w in asked}


# ---------------------------------------------------------------------- stop, at the worst moments: one arm alone, no faster than a real one
@pytest.fixture
def one_arm(request):
    """(the pretend arm, its driver, the door in front of it: open, and nobody has to say yes)"""
    from edwin_real import guards, model
    from edwin_real.driver import Arm
    from edwin_real.standin import StandIn

    with StandIn(q=model.HOME, firmware=getattr(request, "param", "2.3.4")) as s, Arm(s.ip, ("a", "b"), guards.make(), go=True, port=s.port, say=lambda *_: None) as arm:
        d = Door(say=lambda *_: None)
        d.at(SimpleNamespace(links={2: arm}, where=dict, mover=SimpleNamespace(choices=lambda *_: [("orange1", 2)])))
        d.let(open=True, one=False)
        yield s, arm, d
        d.leave()


def moves(d, f):
    """``f(the arm, as the table's code has it)``, in a move that somebody let through: (its thread, what came of it)"""
    def go():
        with d("move", seat=2, calls=[], args=(None, "C3")):
            return f(d.table.links[2])
    return in_thread(go)


def until(f, seconds=20.0):
    end = time.monotonic() + seconds
    while not f():
        assert time.monotonic() < end, "it never came"
        time.sleep(0.005)


def stays(s, seconds=1.0) -> bool:
    was = [*s.q, s.grip]
    time.sleep(seconds)
    return np.abs(np.subtract([*s.q, s.grip], was)).max() < 1e-9


WENT_ON = "arm 2 went on after its stop, and was stopped again, the quick way: it's in fault until somebody clears that"


@pytest.mark.parametrize("what", ("a path", "the fingers"))
def test_what_was_about_to_be_sent_isnt_after_a_stop(one_arm, monkeypatch, what):
    """The click comes when the path is worked out and checked, and about to be sent. The arm stands still then, so stopping it is not enough."""
    s, arm, d = one_arm
    was, said, last = [*s.q, s.grip], [], arm._servoing

    def click():
        threading.Thread(target=lambda: said.append(d.stop("enough")), daemon=True).start()
        until(lambda: "Stop" in s.calls)
        last()
    monkeypatch.setattr(arm, "_servoing", click)
    th, got = moves(d, lambda a: a.joint(1, 40) if what == "a path" else a.gripper(1.0))
    th.join(30)
    until(lambda: said)
    assert np.abs(np.subtract([*s.q, s.grip], was)).max() < 1e-9 and stays(s), "it never moved"
    assert said == [["arm 2 stands still"]] and isinstance(got[0], Exception) and "enough" in str(got[0]) and not s.faults
    assert not {"ExecuteWaypointTrajectory", "SendGripperCommand"} & set(s.calls)


@pytest.mark.parametrize("one_arm, call, later", [("2.3.4", "ExecuteWaypointTrajectory", 0.3), ("2.1.1", "PlayPreComputedJointTrajectory", 1.5)], indirect=["one_arm"])
def test_a_path_that_begins_after_the_stop_is_stopped_too(one_arm, monkeypatch, call, later):
    """The arm has its path, and works through it before it moves. Older ones take longer for that than the moment they're watched at least."""
    s, arm, d = one_arm
    was, begins = s.q.copy(), getattr(s, "_do_" + call)

    def thinks(*a):
        def then():
            with s._lock, contextlib.suppress(Exception):
                begins(*a)
        threading.Timer(later, then).start()
    monkeypatch.setattr(s, "_do_" + call, thinks)
    th, got = moves(d, lambda a: a.joint(1, 40))
    until(lambda: call in s.calls)
    assert d.stop("enough") == [WENT_ON]
    th.join(30)
    assert isinstance(got[0], Exception) and 0.5 < np.abs(s.q - was).max() < 8 and s.faults and stays(s)


def test_stop_stops_the_fingers_too(one_arm):
    s, _, d = one_arm
    th, got = moves(d, lambda a: a.gripper(1.0))
    until(lambda: s.grip > 0.2)
    assert d.stop("enough") == [WENT_ON]
    th.join(10)
    assert isinstance(got[0], Exception) and 0.2 < s.grip < 0.7 and stays(s)


def test_an_arm_that_refuses_the_stop(one_arm, monkeypatch):
    """In fault it may. It stands still then. If it doesn't, the quick stop."""
    from edwin_real import standin

    s, _, d = one_arm

    def refuses(*_):
        raise standin._No("not now")
    monkeypatch.setattr(s, "_do_Stop", refuses)
    th, _ = moves(d, lambda a: a.joint(1, 40))
    was = s.q.copy()
    until(lambda: np.abs(s.q - was).max() > 10)
    (said,) = d.stop("enough")
    th.join(10)
    assert said.startswith("arm 2 stopped in") and "quick" in said and np.abs(s.q - was).max() < 30 and stays(s)
    assert d.stop("once more") == ["arm 2 stands still"]


@pytest.mark.parametrize("game", ("none", "one that broke off"))
def test_stop_on_the_page_stops_what_a_terminal_moves(tmp_path, monkeypatch, game):
    """``./edwin reset --go``, say, as the page told somebody to. It has a connection of its own, and no door."""
    from edwin_real import __main__ as command
    from edwin_real import guards, halt, model
    from edwin_real.driver import Arm, Stopped
    from edwin_real.standin import StandIn

    monkeypatch.setattr(halt, "home_folder", lambda: str(tmp_path))                       # where the word "stop" is left for every program here
    monkeypatch.setattr(command, "kept_login", lambda: None)                                # so no arm is asked itself: real ones may be plugged in
    with StandIn(q=model.HOME) as s, Panel(str(tmp_path / "runs"), str(tmp_path / "models.ini"), 0, go=True) as p:
        if game != "none":                                       # its table still has its connections, until the reset
            arm = Arm(s.ip, ("a", "b"), guards.make(), go=True, port=s.port, say=lambda *_: None).__enter__()
            p.table = SimpleNamespace(broken="arm 2 stopped", close=arm.close, links={2: arm})
            p.door.at(p.table)
        with Arm(s.ip, ("a", "b"), guards.make(), go=True, port=s.port, say=lambda *_: None) as theirs:
            was = s.q.copy()
            th, got = in_thread(lambda: theirs.joint(1, 40))
            until(lambda: np.abs(s.q - was).max() > 5)
            said = p.stop()["said"]
            th.join(10)
            assert isinstance(got[0], Exception) and np.abs(s.q - was).max() < 25 and stays(s)
            theirs.clear_fault()
            with pytest.raises(Stopped):                         # and it moves nothing more, once that's cleared either
                theirs.joint(1, 5)
            assert said == p.state()["told"] and ("login isn't kept here" in said[0] if game == "none" else said[0].startswith("arm 2 stopped in")), said


def test_stop_pressed_twice_is_one_stop(one_arm):
    s, _, d = one_arm
    got = [in_thread(lambda: d.stop("enough")) for _ in range(3)]
    for th, _ in got:
        th.join(10)
    assert [x for _, x in got] == [[["arm 2 stands still"]]] * 3 and s.calls.count("Stop") == 1
