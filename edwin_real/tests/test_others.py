"""A path that comes near another arm of the table is refused; one that goes away from it isn't."""

import json
import os
import time

import numpy as np
import pytest

from edwin_real import guards, model, move, others, shape
from edwin_real import place as P
from edwin_real.paths import Caps, line, pace

DEG = model.DEG
TUCK = np.array([4.8, 31.9, 115.2, -90.0, -84.7, -89.3]) * DEG
OVER = np.array([4.8, 21.8, 140.7, -90.0, -13.6, -89.3]) * DEG          # folded, the hand over the table's middle


@pytest.fixture(scope="module")
def pair():
    return others.Pair(True)


def seen(q, *sides, grip=1.0, **kw):
    n = {"on its left": 2, "opposite": 3, "on its right": 4}
    return others.Seen(np.asarray(q, float), grip, [(s, *others._sim_place(n[s])) for s in sides], **kw)


def real(m, g):
    """A solid part's points, in the world, as the distance library has it."""
    k = m.m.geom_dataid[g]
    v = m._points.get(g)
    v = m._outline(g) if v is None else v
    return v @ m.d.geom_xmat[g].reshape(3, 3).T + m.d.geom_xpos[g]


def test_the_distance_is_right(pair):
    """On poses drawn at random: never less than any direction shows, never more than between two of their points. This holds
    where the library says 0 by mistake too."""
    rng = np.random.default_rng(0)
    top = model.LIMIT - 0.1
    pair.put("me ", *others._sim_place(1), grip=1.0)
    checked = 0
    for _ in range(12):
        pair.put("me ", q=rng.uniform(-top, top))
        pair.put("it ", *others._sim_place(int(rng.integers(2, 5))), q=rng.uniform(-top, top), grip=float(rng.random()))
        x, _, _ = pair.gap()
        if not 0.001 < x < others.FAR:
            continue
        low = min(pair._at_least(a, b) for a in pair.parts["me "] for b in pair.parts["it "]
                  if np.linalg.norm(pair.d.geom_xpos[a] - pair.d.geom_xpos[b]) < x + pair.m.geom_rbound[a] + pair.m.geom_rbound[b])
        up = min(np.linalg.norm(real(pair, a)[:, None] - real(pair, b)[None], axis=2).min()
                 for a in pair.parts["me "] for b in pair.parts["it "])
        assert low - 0.001 < x < up + 0.001, (low, x, up)
        checked += 1
    assert checked > 4


def test_a_false_zero_is_seen_through(pair, monkeypatch):
    pair.put("me ", *others._sim_place(1), q=TUCK, grip=1.0)
    pair.put("it ", *others._sim_place(4), q=TUCK, grip=1.0)
    x = pair.gap()[0]
    monkeypatch.setattr(pair.mj, "mj_geomDistance", lambda *a: 0.0)
    assert x > 0.1 and x - 0.03 < pair.gap()[0] <= x + 0.001


def test_the_four_at_their_waiting_pose_are_far_apart(pair):
    o = others.Others({3: seen(move.table_home(), "on its left", "opposite", "on its right")}, pair=pair)
    assert o.nearest(move.table_home(), 1.0)[3][0] > 0.2
    assert o.check(line(TUCK, move.table_home()), 1.0) == []


def test_two_that_reach_for_the_middle(pair):
    """Kinova's Home holds the hand out over the middle: two arms there meet."""
    o = others.Others({3: seen(model.HOME, "opposite")}, pair=pair)
    no = o.check(line(move.table_home(), model.HOME), 0.0)
    assert len(no) == 1 and "arm 3" in no[0] and "it keeps 60" in no[0]


def test_away_is_fine_and_nearer_is_not(pair):
    """As on 29 Dec: the four switched on with their hands 2 to 7 cm apart over the middle."""
    o = others.Others({3: seen(OVER, "on its left", "opposite", "on its right", grip=0.0)}, pair=pair)
    now = o.nearest(OVER, 1.0)[3][0]
    assert now < 0.03
    assert o.check(line(TUCK, OVER), 1.0) and "comes" in o.check(line(TUCK, OVER), 1.0)[0]
    away = OVER.copy()
    away[1] += 30 * DEG                                                      # leaning back takes the hand up and home
    way = [x for x in np.linspace(0, 1, 40)]
    g = [o.nearest(OVER + s * (away - OVER), 1.0)[3][0] for s in way]
    assert (o.check(line(OVER, away), 1.0) == []) == (min(g) >= g[0] - others.SLACK)


def test_what_isnt_worked_out_is_far(pair):
    """Far from the other arm, poses are skipped: only those that can't be too near. The rest are as if none was."""
    rng, skipped = np.random.default_rng(5), 0
    for _ in range(12):
        it = seen(rng.uniform(-1, 1, 6) * model.LIMIT, ["on its left", "opposite", "on its right"][int(rng.integers(3))])
        o = others.Others({2: it}, pair=pair)
        p = line(rng.uniform(-1, 1, 6) * model.LIMIT, rng.uniform(-1, 1, 6) * model.LIMIT)
        gone = np.r_[0.0, np.cumsum(np.abs(np.diff(p.q, axis=0)) @ others.LEVER)]
        rows = np.unique(np.linspace(0, len(p.q) - 1, 60).astype(int))
        poses = [(p.q[i], 1.0, "") for i in rows]
        every, some = (np.array([x[0] for x in o._gaps(it, it.where[0], poses, g, others.KEEP_OFF)]) for g in (None, gone[rows]))
        far = np.isinf(some)
        assert np.allclose(every[~far], some[~far], atol=1e-4)
        assert (every[far] >= min(every[0] - others.SLACK, others.KEEP_OFF)).all()
        skipped += far.sum()
    assert skipped > 100


def test_one_that_is_off_is_given_more_room(pair):
    back = TUCK + np.array([0, 25, 0, 0, 0, 0]) * DEG                       # leaning back: farther from the table's middle
    for d in np.linspace(0, 90, 60):                                       # an arm across the table that leans over more and more
        it = np.r_[0.0, 52.4 - d, 128.9 - 0.6 * d, 0, -60, 0] * DEG
        o = others.Others({1: seen(it, "opposite")}, pair=pair)
        if others.KEEP + 0.005 < o.nearest(TUCK, 1.0)[1][0] < others.KEEP_OFF - 0.005:
            break
    else:
        pytest.fail("no such pose")
    assert o.check(line(back, TUCK), 1.0) == []
    o.arms[1].off, o.arms[1].when = True, "2026-12-29 23:48"
    no = o.check(line(back, TUCK), 1.0)
    assert no and "it keeps 100" in no[0] and "doesn't answer: that's where it was 2026-12-29 23:48" in no[0]


def test_the_guards_ask(pair):
    g = guards.make()
    p = pace(line(TUCK, OVER), Caps.slow(1.0))
    assert g.check(p) == []
    g.others = others.Others({3: seen(OVER, "opposite")}, pair=pair)
    assert len(g.check(p)) == 1 and "arm 3" in g.check(p)[0]


def test_fingers_that_open_beside_another_arm(pair):
    o = others.Others({3: seen(TUCK, "opposite")}, pair=pair)
    assert o.gripper(TUCK, 1.0, 0.0) == []
    near = others.Others({3: seen(OVER, "on its right", grip=1.0)}, pair=pair)
    assert near.gripper(OVER, 0.0, 0.0) == []                               # nothing opens or closes: as near as it was


def test_the_planner_sees_every_arm_that_is_near(pair):
    """What the check would refuse, the planner must not propose. MuJoCo alone misses one in seven: see ``move._planner_class``."""
    at = {a: P.nominal(a) for a in (1, 2, 3, 4)}
    pl, G = move.planner(at[1], {a: p for a, p in at.items() if a != 1}, TUCK, others.KEEP_MARKS), move._sim()[0]
    pl.air = min(pl.airs)
    o = others.Others({a: others.Seen(TUCK, 1.0, [("", at[a].pos, at[a].yaw)], others.KEEP_MARKS) for a in (2, 3, 4)}, (at[1].pos, at[1].yaw), pair)
    rng, near = np.random.default_rng(3), 0
    while near < 60:
        q = rng.uniform([-1.7, -0.5, 0.3, -2.4, -2.0, -2.5], [1.7, 1.6, 2.4, 2.4, 2.4, 2.5])
        if 0.001 < min(x for x, _ in o.nearest(q, 1.0).values()) < others.KEEP_MARKS:
            near += 1
            assert any("arm " in h for h in pl.hits(q, G.GRIP_CLOSED)), np.round(q, 3).tolist()


# ---- where they stand ------------------------------------------------------------------------------------------------
def test_where_somebody_said_they_stand(tmp_path, monkeypatch):
    """As on 30 Dec: at the corners of a square of 64 cm, two on each side of the table, facing each other."""
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    said = {"4": [-320, 320, 0], "3": [320, 320, 180], "2": [-320, -320, 0], "1": [320, -320, 180]}
    (tmp_path / "table.json").write_text(json.dumps({"arms": said}))
    me, them = others.standing(4, [1, 2, 3])
    assert np.allclose(me[0], [-0.32, 0.32, 0]) and me[1] == 0.0
    assert all(len(v) == 1 for v in them.values()) and np.allclose(them[3][0][1], [0.32, 0.32, 0]) and np.isclose(them[3][0][2], np.pi)
    assert np.allclose(P.nominal(3).to_table([0.32, 0, 0]), [0, 0.32, 0]) and np.allclose(P.nominal(3, 0.03).pos, [0.32, 0.32, 0.03])
    del said["1"]                                                              # one nobody spoke of: at any place, seen from this arm
    (tmp_path / "table.json").write_text(json.dumps({"arms": said}))
    me, them = others.standing(4, [1, 2, 3])
    assert np.allclose(me[0], [-0.32, 0.32, 0]) and len(them[3]) == len(them[2]) == 1 and len(them[1]) == 3
    assert sorted(np.round(p[:2], 6).tolist() for _, p, _ in them[1]) == [[0.0, 0.0], [0.0, 0.64], [0.32, 0.32]]
    assert np.allclose(P.nominal(1).pos, others._sim_place(1)[0])


def test_marks_and_what_somebody_said(tmp_path, monkeypatch):
    """Three arms by one sheet, the fourth broken and never touched. The marks count, until table.json says that arm was moved."""
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    said = {"4": [0, -320, 90], "2": [-320, 0, 0], "3": [0, 320, -90], "1": [640, 320, -90]}
    (tmp_path / "table.json").write_text(json.dumps({"arms": said}))
    p = P.nominal(4)
    p.pos, p.marks, p.check, p.lean = p.pos + [0.02, -0.01, 0.03], {1: np.zeros(3)}, 0.0, 0.0
    p.save(str(tmp_path / "place_4.json"))
    me, them = others.standing(4, [1, 2, 3])
    assert np.allclose(me[0], [0.02, -0.33, 0.03]) and all(len(v) == 1 for v in them.values()) and np.allclose(them[1][0][1], [0.64, 0.32, 0])
    assert np.allclose(others.standing(2, [1, 3, 4])[1][4][0][1], [0.02, -0.33, 0.03])                  # arm 2 has no marks yet, arm 4 has
    said["4"] = [0, -640, 90]
    (tmp_path / "table.json").write_text(json.dumps({"arms": said}))
    assert P.kept(4) is None and np.allclose(others.standing(4, [1, 2, 3])[0][0], [0, -0.64, 0])
    said["4"] = [0, -320, 130]
    (tmp_path / "table.json").write_text(json.dumps({"arms": said}))
    assert P.kept(4) is None


def test_where_they_stand(tmp_path, monkeypatch):
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    me, them = others.standing(2, [1, 3])
    assert np.allclose(me[0], others._sim_place(1)[0]) and [len(them[k]) for k in (1, 3)] == [3, 3]

    def marks(n):
        p = P.nominal(n)
        p.marks, p.check, p.lean = {1: np.zeros(3)}, 0.0, 0.0
        p.save(str(tmp_path / f"place_{n}.json"))

    marks(2)
    me, them = others.standing(2, [1, 3])                                     # mine is known, theirs not
    assert np.allclose(me[0], P.nominal(2).pos)
    got = sorted(np.round(p, 6).tolist() for _, p, _ in them[1])
    assert np.allclose(got, sorted(P.nominal(n).pos.tolist() for n in (1, 3, 4)), atol=1e-4)
    marks(3)
    me, them = others.standing(2, [1, 3])
    assert len(them[1]) == 3 and len(them[3]) == 1 and np.allclose(them[3][0][1], P.nominal(3).pos, atol=1e-4)


class State:
    def __init__(self, q, still=True):
        self.q, self.grip, self.still = np.asarray(q, float), 1.0, still


def test_looking_around(tmp_path, monkeypatch):
    from edwin_real import seats

    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    assert others.around(("u", "p"), 2) is None                                # no other arm has a seat
    for n, s in ((1, "A"), (2, "B"), (3, "C")):
        seats.give("gen3_lite", s, n)
    there = {"A": State(TUCK), "C": State(TUCK)}
    monkeypatch.setattr(others, "_read", lambda login, s: there.get(s))
    o = others.around(("u", "p"), 2)
    assert set(o.arms) == {1, 3} and not o.arms[1].off
    del there["A"]
    o = others.around(("u", "p"), 2)                                           # switched off since: where it was
    assert o.arms[1].off and np.allclose(o.arms[1].q, TUCK, atol=0.1 * DEG) and o.arms[1].when
    there["C"] = State(TUCK, still=False)
    with pytest.raises(guards.Refused, match="arm 3 is moving"):
        others.around(("u", "p"), 2)
    there["C"] = State(TUCK)
    seats.give("gen3_lite", "D", 4)
    with pytest.raises(guards.Refused, match="arm 4 has a seat, doesn't answer and was never seen"):
        others.around(("u", "p"), 2)
    others.saw("D", State(TUCK), "2026-12-29 23:48")
    assert others.around(("u", "p"), 2).arms[4].when == "2026-12-29 23:48"
    assert json.load(open(tmp_path / "last_seen.json"))["D"]["grip"] == 1.0


def test_one_taken_off_the_table_doesnt_count(tmp_path, monkeypatch):
    """Broken arm 1: at its corner it's something to keep away from; its line gone from table.json, nobody speaks of it."""
    from edwin_real import seats

    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    for n, s in ((1, "A"), (2, "B"), (3, "C"), (4, "D")):
        seats.give("gen3_lite", s, n)
    others.saw("A", State(TUCK), "2026-12-29 23:48")
    there = {"B": State(TUCK), "C": State(TUCK), "D": State(TUCK)}
    monkeypatch.setattr(others, "_read", lambda login, s: there.get(s))
    said = {"4": [0, -320, 90], "2": [-320, 0, 0], "3": [0, 320, -90], "1": [640, 320, -90]}
    (tmp_path / "table.json").write_text(json.dumps({"arms": said}))
    o = others.around(("u", "p"), 3)
    assert set(o.arms) == {1, 2, 4} and o.arms[1].off and len(o.arms[1].where) == 1
    del said["1"]
    (tmp_path / "table.json").write_text(json.dumps({"arms": said}))
    assert set(others.around(("u", "p"), 3).arms) == {2, 4}
    there["A"] = State(TUCK)                                                   # it answers: it's there, whatever the file says
    o = others.around(("u", "p"), 3)
    assert set(o.arms) == {1, 2, 4} and len(o.arms[1].where) == 3
    del there["A"]
    os.remove(tmp_path / "table.json")                                         # nobody said anything: it counts
    assert set(others.around(("u", "p"), 3).arms) == {1, 2, 4}


def test_the_planner_goes_around_an_arm_that_isnt_in_the_game(pair):
    """Broken arm 1 beside arm 3, as boxes: whatever the planner lets through is as far from it as the guards want, in the game's axes
    too, which may be turned from the sheet's."""
    from dataclasses import replace

    from edwin_real import tables
    from edwin_sim import gen3lite as G

    three, one = P.Place(3, np.array([0, 0.32, 0.03]), -90 * DEG), (np.array([0.45, 0.32, 0.0]), -90 * DEG)
    o = others.Others({1: others.Seen(OVER, 0.3, [("", *one)], off=True), 2: others.Seen(TUCK, 1.0, [("", *others._sim_place(2))], others.KEEP_MARKS)},
                      (three.pos, three.yaw), pair)
    assert o.keeps() == others.KEEP_OFF and o.keeps([2, 3, 4]) == others.KEEP_MARKS
    for here in (three, replace(tables.turn(three, 1), pos=tables.turn(three, 1).pos + [0.01, 0, 0])):
        beside = boxes, apart = o.boxes(here, [2, 3, 4])
        assert boxes and apart == others.KEEP_OFF and all(k.startswith("arm 1 ") for k in boxes)
        pl = move.planner(here, {}, move.table_home(), others.KEEP_MARKS, beside)
        rng, free, near = np.random.default_rng(0), 0, 0
        for _ in range(400):
            q = rng.uniform(pl.lo, pl.hi)
            gap = o.nearest(q, 1.0)[1][0]
            seen = any("arm 1" in h for h in pl.hits(q, G.GRIP_CLOSED))
            free, near = free + (not seen), near + (gap < others.KEEP_OFF)
            assert seen or gap >= others.KEEP_OFF, (gap, np.round(q, 3).tolist())
        assert free > 80 and near > 25, (free, near)


def test_all_connected_together(tmp_path, monkeypatch):
    """Two pretend arms at once, a third one off: each one's guards know the two others, and read the connected one again."""
    from edwin_real import doctor, driver, seats
    from edwin_real.standin import StandIn

    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    for n, s in ((1, "A"), (3, "C"), (4, "D")):
        seats.give("gen3_lite", s, n)
    others.saw("D", State(TUCK), "2026-12-29 23:48")
    monkeypatch.setattr(doctor, "gen3_serials", lambda login: {"A": "arm0", "C": "arm1"})
    q = move.table_home()
    with StandIn(q=q, rate=10, serial="A") as a, StandIn(q=q, rate=10, serial="C") as c:
        port, real = {"A": a.port, "C": c.port}, driver.Arm
        for x in (a, c):
            x.grip = x._grip_to = 1.0
        monkeypatch.setattr(driver, "Arm", lambda ip, login, g, plug, expect, **kw: real("127.0.0.1", login, g, port=port[expect], expect=expect, **kw))
        with others.together(("u", "p"), go=True, say=lambda *_: None, logs=str(tmp_path)) as links:
            assert set(links) == {1, 3} and set(links[1].guards.others.arms) == {3, 4} and links[1].guards.others.arms[4].off
            assert links[1].joint(6, 5).sent
            c.q = np.degrees(OVER)                                              # somebody put arm 3 over the middle since
            assert not links[1].guards.others.check(line(q, q + [0, 0, 0, 0, 0, 0.1]), 1.0)
            assert np.allclose(links[1].guards.others.arms[3].q, OVER, atol=1e-3)
            c.path = (np.array([0.0, 40.0]), np.vstack([c.q, c.q + [40, 0, 0, 0, 0, 0]]), 0.0)                 # and now it turns
            time.sleep(0.2)
            with pytest.raises(guards.Refused, match="arm 3 is moving"):
                links[1].joint(6, 5)
            c.path = None
        assert json.load(open(tmp_path / "last_seen.json"))["A"]["q_deg"][5] == pytest.approx(np.degrees(q[5]) + 5, abs=0.2)
