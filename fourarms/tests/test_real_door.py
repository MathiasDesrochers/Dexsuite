"""The door in front of the real table's own code, on pretend arms and cameras: a player from outside decides, and nothing moves that nobody let through.
It needs the real arms' driver and Kinova's package, so it's skipped on a computer that has only the games."""

import gc
import json
import threading
import time

import numpy as np
import pytest

pytest.importorskip("kortex_api")
real = pytest.importorskip("edwin_real.table")

from fourarms import receiver as way_in                          # noqa: E402
from fourarms.panel import Panel                                 # noqa: E402
from fourarms.tests.test_panel import Page, log                  # noqa: E402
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
