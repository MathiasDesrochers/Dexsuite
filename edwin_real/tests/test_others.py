"""A path that comes near another arm of the table is refused; one that goes away from it isn't."""

import json
import os
import time

import numpy as np
import pytest

from edwin_real import guards, model, move, others, shape
from edwin_real import place as P
from edwin_real.paths import Caps, line, pace
from fourarms import arm as A
from fourarms import plan

DEG = model.DEG
TUCK = np.array([4.8, 31.9, 115.2, -90.0, -84.7, -89.3]) * DEG
OVER = np.array([4.8, 21.8, 140.7, -90.0, -13.6, -89.3]) * DEG          # folded, the hand over the table's middle


@pytest.fixture(scope="module")
def pair():
    return others.Pair(True)


# the arm this file moves stands at the near end of a square of 64 cm, facing its middle
ME = (np.array([0.0, -0.32, 0.0]), 90 * DEG)
AT = {"on its left": (np.array([-0.32, 0.0, 0.0]), 0.0), "opposite": (np.array([0.0, 0.32, 0.0]), -90 * DEG), "on its right": (np.array([0.32, 0.0, 0.0]), 180 * DEG)}
KEEP = 0.060


def seen(q, side, grip=1.0, keep=KEEP, **kw):
    return others.Seen(np.asarray(q, float), grip, ("told", *AT[side]), keep, **kw)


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
    pair.put("me ", *ME, grip=1.0)
    checked = 0
    for _ in range(12):
        pair.put("me ", q=rng.uniform(-top, top))
        pair.put("it ", *list(AT.values())[int(rng.integers(3))], q=rng.uniform(-top, top), grip=float(rng.random()))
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
    pair.put("me ", *ME, q=TUCK, grip=1.0)
    pair.put("it ", *AT["on its right"], q=TUCK, grip=1.0)
    x = pair.gap()[0]
    monkeypatch.setattr(pair.mj, "mj_geomDistance", lambda *a: 0.0)
    assert x > 0.1 and x - 0.03 < pair.gap()[0] <= x + 0.001


def test_far_apart_where_they_wait_and_marks_before_anything_nearer(pair):
    """Where they wait, over the board, two arms are 20 cm apart: that's enough before their marks too, and so is the way there. Two hands 67 mm apart
    are fine once it's known where both stand, and refused before."""
    at, deg = {a: P.nominal(a) for a in (2, 3, 4)}, np.pi / 180
    close = {a: np.array([32.2 - 90 * (a == 4), -8.1, 36.0, 96.1, 109.6, 80.6]) * deg for a in at}
    for me in at:
        rest = lambda q, grip, how, keep: others.Others({a: others.Seen(q[a], grip, (how, p.pos, p.yaw), keep)                                 # noqa: E731
                                                         for a, p in at.items() if a != me}, (at[me].pos, at[me].yaw), pair)
        aside, home = ({a: plan.pose(what, a) for a in at} for what in ("aside", "look"))
        o = rest(aside, 1.0, "told", others.KEEP_TOLD)
        assert min(o.nearest(aside[me], 1.0).values()) > 0.2 and o.check(line(TUCK, aside[me]), 1.0) == []
        o = rest(home, 0.0, "told", others.KEEP_TOLD)
        assert min(o.nearest(home[me], g)[a] for a in o.arms for g in (0.0, 0.5, 1.0)) > 0.190 and o.check(line(aside[me], home[me]), 1.0) == [] and o.gripper(home[me], 1.0, 0.0) == []
        o = rest(close, 0.0, "marks", others.KEEP_MARKS)
        assert min(o.nearest(close[me], g)[a] for a in o.arms for g in (0.0, 0.5, 1.0)) > 0.060 and o.check(line(aside[me], close[me]), 1.0) == [] and o.gripper(close[me], 1.0, 0.0) == []
        o = rest(close, 0.0, "told", others.KEEP_TOLD)
        no = o.check(line(aside[me], close[me]), 1.0) + o.gripper(close[me], 1.0, 0.0)                     # open, its fingers come nearer
        assert no and all("hasn't touched its marks" in x for x in no)


def test_how_its_camera_leans(pair):
    """The same arm with its camera leaning and straight: the distances are those of the solid it has, whichever was asked before."""
    q, o = move.table_home(4), {}
    for tilt in (A.LEANING, A.STRAIGHT, A.LEANING):
        s = seen(q, "opposite", tilt=tilt)
        o.setdefault(tilt, []).append(others.Others({3: s}, ME, pair).nearest(move.table_home(2), 0.0)[3])
        for k in model.camera_solids(tilt):
            g = pair.m.geom("it " + k["name"]).id
            assert np.allclose(pair.m.geom_pos[g], k["pos"]) and abs(abs(pair.m.geom_quat[g] @ A.quat(k["R"])) - 1) < 1e-9
    assert o[A.LEANING][0] == o[A.LEANING][1]
    me = model.camera_solids()
    assert all(np.allclose(pair.m.geom_pos[pair.m.geom("me " + k["name"]).id], k["pos"]) for k in me)


def test_two_that_reach_for_the_middle(pair):
    """Kinova's Home holds the hand out over the middle: two arms there meet."""
    o = others.Others({3: seen(model.HOME, "opposite")}, ME, pair)
    no = o.check(line(TUCK, model.HOME), 0.0)
    assert len(no) == 1 and "arm 3" in no[0] and "it keeps 60" in no[0]


def test_away_is_fine_and_nearer_is_not(pair):
    """As on 29 Dec: the four switched on with their hands 2 to 7 cm apart over the middle."""
    o = others.Others({k: seen(OVER, s, grip=0.0) for k, s in zip((2, 3, 4), AT)}, ME, pair)
    now = min(o.nearest(OVER, 1.0).values())
    assert now < 0.03
    assert o.check(line(TUCK, OVER), 1.0) and "comes" in o.check(line(TUCK, OVER), 1.0)[0]
    away = OVER.copy()
    away[1] += 30 * DEG                                                      # leaning back takes the hand up and home
    way = [x for x in np.linspace(0, 1, 40)]
    g = [min(o.nearest(OVER + s * (away - OVER), 1.0).values()) for s in way]
    assert (o.check(line(OVER, away), 1.0) == []) == (min(g) >= g[0] - others.SLACK)


def test_what_isnt_worked_out_is_far(pair):
    """Far from the other arm, poses are skipped: only those that can't be too near. The rest are as if none was."""
    rng, skipped = np.random.default_rng(5), 0
    for _ in range(12):
        it = seen(rng.uniform(-1, 1, 6) * model.LIMIT, ["on its left", "opposite", "on its right"][int(rng.integers(3))])
        o = others.Others({2: it}, ME, pair)
        p = line(rng.uniform(-1, 1, 6) * model.LIMIT, rng.uniform(-1, 1, 6) * model.LIMIT)
        gone = np.r_[0.0, np.cumsum(np.abs(np.diff(p.q, axis=0)) @ others.LEVER)]
        rows = np.unique(np.linspace(0, len(p.q) - 1, 60).astype(int))
        poses = [(p.q[i], 1.0, "") for i in rows]
        every, some = (np.array([x[0] for x in o._gaps(it, poses, g, others.KEEP_OFF)]) for g in (None, gone[rows]))
        far = np.isinf(some)
        assert np.allclose(every[~far], some[~far], atol=1e-4)
        assert (every[far] >= min(every[0] - others.SLACK, others.KEEP_OFF)).all()
        skipped += far.sum()
    assert skipped > 100


def test_one_that_is_off_is_given_more_room(pair):
    back = TUCK + np.array([0, 25, 0, 0, 0, 0]) * DEG                       # leaning back: farther from the table's middle
    for d in np.linspace(0, 90, 60):                                       # an arm across the table that leans over more and more
        it = np.r_[0.0, 52.4 - d, 128.9 - 0.6 * d, 0, -60, 0] * DEG
        o = others.Others({1: seen(it, "opposite")}, ME, pair)
        if KEEP + 0.005 < o.nearest(TUCK, 1.0)[1] < others.KEEP_OFF - 0.005:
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
    g.others = others.Others({3: seen(OVER, "opposite")}, ME, pair)
    assert len(g.check(p)) == 1 and "arm 3" in g.check(p)[0]


def test_fingers_that_open_beside_another_arm(pair):
    o = others.Others({3: seen(TUCK, "opposite")}, ME, pair)
    assert o.gripper(TUCK, 1.0, 0.0) == []
    near = others.Others({3: seen(OVER, "on its right", grip=1.0)}, ME, pair)
    assert near.gripper(OVER, 0.0, 0.0) == []                               # nothing opens or closes: as near as it was


def test_the_planner_sees_every_arm_that_is_near(pair):
    """What the check would refuse, the planner must not propose: no pose it lets through is nearer to another arm than the guards want."""
    at = {a: P.nominal(a) for a in (1, 2, 3, 4)}
    q = {a: move.table_home(a) if a > 1 else plan.pose("still", 1) for a in at}
    keep = {1: others.KEEP_OFF, 3: others.KEEP_MARKS, 4: others.KEEP_MARKS}
    how = {1: (1.0, A.GRIP_CLOSED, A.STRAIGHT), 3: (0.0, A.GRIP_OPEN, A.LEANING), 4: (0.0, A.GRIP_OPEN, A.LEANING)}
    o = others.Others({a: others.Seen(q[a], how[a][0], ("marks", at[a].pos, at[a].yaw), k, a == 1, "", how[a][2]) for a, k in keep.items()},
                      (at[2].pos, at[2].yaw), pair)
    pl = plan.Planner(2, {a: (p.pos, p.yaw) for a, p in at.items()}, {a: plan.Standing(q[a], k, *how[a][1:]) for a, k in keep.items()})
    pl.hold(None)
    rng, near, free = np.random.default_rng(3), 0, 0
    while near < 60:
        x = rng.uniform(pl.lo, pl.hi)
        short = any(v < keep[a] for a, v in o.nearest(x, 1.0).items())
        said = bool(pl.hits(x, plan.A.GRIP_CLOSED))
        near, free = near + short, free + (not said)
        assert said or not short, np.round(x, 3).tolist()
    assert free > 20


# ---- where they stand ------------------------------------------------------------------------------------------------
def test_where_they_stand(tmp_path, monkeypatch):
    """Each one's own marks count, until table.json says that arm was moved since; without them, where the board has it."""
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    assert others.stands(4)[0] == "told" and np.allclose(others.stands(4)[1], P.nominal(4).pos)
    p = P.nominal(4)
    p.pos, p.marks, p.check, p.lean = p.pos + [0.02, -0.01, 0.003], {1: np.zeros(3)}, 0.0, 0.0
    p.save(str(tmp_path / "place_4.json"))
    how, pos, yaw = others.stands(4)
    assert how == "marks" and np.allclose(pos, p.pos, atol=1e-4) and yaw == pytest.approx(p.yaw, abs=1e-4)
    said = {"1": [452, 0, -135], "2": [0, -452, 45], "3": [0, 452, -135], "4": [-800, 0, 45]}
    (tmp_path / "table.json").write_text(json.dumps({"table": "grid", "arms": said}))
    assert P.kept(4) is None and others.stands(4)[0] == "told" and np.allclose(others.stands(4)[1][:2], [-0.8, 0])
    said["4"] = [-452, 0, 90]
    (tmp_path / "table.json").write_text(json.dumps({"table": "grid", "arms": said}))
    assert P.kept(4) is None


def test_how_far_from_which(tmp_path, monkeypatch, pair):
    """25 mm once both have done their marks; 100 as long as one hasn't, and from one that doesn't answer."""
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    for n in (2, 3):
        p = P.nominal(n)
        p.marks, p.check, p.lean = {1: np.zeros(3)}, 0.0, 0.0
        p.save(str(tmp_path / f"place_{n}.json"))
    others.saw("A", State(TUCK), "2026-12-31 15:00")
    o = others._as_they_are(2, {1: "A", 3: "C", 4: "D"}, {3: State(TUCK), 4: State(TUCK)}, pair)
    assert {k: o.keep(k) for k in (1, 3, 4)} == {1: 0.100, 3: 0.025, 4: 0.100} and o.arms[1].off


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
    said = {"1": [452.5, 0, -135], "2": [0, -452.5, 45], "3": [0, 452.5, -135], "4": [-452.5, 0, 45]}
    (tmp_path / "table.json").write_text(json.dumps({"table": "grid", "arms": said}))
    o = others.around(("u", "p"), 3)
    assert set(o.arms) == {1, 2, 4} and o.arms[1].off
    del said["1"]
    (tmp_path / "table.json").write_text(json.dumps({"table": "grid", "arms": said}))
    assert set(others.around(("u", "p"), 3).arms) == {2, 4}
    there["A"] = State(TUCK)                                                   # it answers: it's there, whatever the file says
    assert set(others.around(("u", "p"), 3).arms) == {1, 2, 4}
    del there["A"]
    os.remove(tmp_path / "table.json")                                         # nobody said anything: it counts
    assert set(others.around(("u", "p"), 3).arms) == {1, 2, 4}


def test_all_connected_together(tmp_path, monkeypatch):
    """Two pretend arms at once, a third one off: each one's guards know the two others, and read the connected one again."""
    from edwin_real import doctor, driver, seats
    from edwin_real.standin import StandIn

    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    for n, s in ((1, "A"), (3, "C"), (4, "D")):
        seats.give("gen3_lite", s, n)
    others.saw("D", State(TUCK), "2026-12-29 23:48")
    monkeypatch.setattr(doctor, "gen3_serials", lambda login: {"A": "arm0", "C": "arm1"})
    q = plan.pose("aside", 4)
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
