"""The table as it was built (``table: square``): from where each player's arm looks. On paper: the real arms' own planner, its
distances to the other arms and to the broken one, and the camera's numbers. No physics, no picture, no robot.

    python -m edwin_sim.squarelooks --scene tictactoe4 --jobs 2 --out looks.json

Words, fixed before the first run (S22):
- A camera place is said in the board's axes, for a player who sits at -y: ``across`` (x), ``back`` (how far behind the board's
  middle), ``up``, ``pitch`` and ``turn``. Players 3 and 4 sit at +y: the same, mirrored. So players 1 and 2 can have one view, held
  by two different arms, and players 3 and 4 its mirror image.
- A look counts when the whole board (the outline of its cells on the table, all along, a cube on every cell) and a cube on each of the
  player's own waiting places are in the picture, ``KEEP`` of each half side at most, nothing of the arm in front, its fingers
  open; at most 65 deg steep; the joints 5 deg inside Kinova's limits; the camera 10 mm off the arm's own links; the real arms'
  planner, with a cube on every place, finds nothing nearer than it allows, and a way there from home. The other arms are ``ROOM``
  away (the arms never stand quite where they were said to), ``WAY`` on the way there.
- Room before size: a cable, a camera's screws and an arm's own error take some of it. Among the looks that count and whose board fills
  ``SHARE`` of the picture, the one that stays farthest from every other arm wins, in the look and on the way there; from ``ENOUGH`` on
  more room buys nothing, and the bigger board wins. One place for all four players if it leaves ``ALL_FOUR``, else one for
  players 1 and 3 and one for the shared arm's two.

Where the broken arm looks for player 4 (``--table square_eye``, S24), arm 2 has one look, from its own side: a camera place is then said
for a player who sits at -x, the view of player 1 turned a quarter. ``--like 1``: not the roomiest look but the one nearest to player 1's,
so that the players see alike.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time

import numpy as np

from edwin_sim import lookfind as F
from edwin_sim import lookpose as P
from edwin_sim import three_arms as T
from edwin_sim.gen3lite import GRIP_OPEN, rotz
from edwin_sim.twolooks import Side

KEEP = 0.93          # of each half side: the collar may sit 1.5 deg off
ROOM = 0.080, 0.130  # m: in its look the arm stays that far from one that plays, and from the broken one: a base may stand 5 cm and
SHARE, ENOUGH, ALL_FOUR = 0.30, 0.200, 0.150
WAY = 0.055          # 8 deg off (``tables``); on the way there, from one that plays
TABLE = "square"
LIKE = 0.02, 0.02, 0.02, 2.5, 3.0            # what counts as one step away, for --like


def stand(scene):
    from edwin_game.board import stand_in

    return stand_in(scene, {"robot": "gen3_lite", "arms": 3, "table": TABLE})


def real_planner(arm):
    """(the planner of this table arm as the real arms make it, its safety check, its home, its place)."""
    from edwin_real import move, others
    from edwin_real import place as Pl

    H = move.table_home()
    at = {a: Pl.Place(a, *T.stands(a, TABLE)) for a in T.ARMS}
    seen = {a: others.Seen(H, 1.0, [("", p.pos, p.yaw)], others.KEEP_MARKS) for a, p in at.items() if a != arm}
    for k, (pos, yaw, q, keep) in T.still(TABLE).items():
        seen[k] = others.Seen(q, T.fingers(k, TABLE), [("", pos, yaw)], keep, True, "then")
    o = others.Others(seen, (at[arm].pos, at[arm].yaw), others.Pair(True))
    known = {a: p for a, p in at.items() if a != arm}
    return move.planner(at[arm], known, H, o.keeps(known), o.boxes(at[arm], known), T.leans(TABLE, arm)), o, H, at[arm]


def cubes(t):
    """{place: a cube on it, as the planner's solid}."""
    from edwin_real import move

    spots = {k: tuple(p.xy) for k, p in t.places.items()}
    return {f"on {k}": move.solid(move.Block(k), 0.0, spots) for k in t.places}


class Eye(Side):
    """One player's look."""

    def __init__(self, scene, player):
        from scipy.spatial import cKDTree

        from edwin_real import model as M

        self.t = t = stand(scene)
        self.player, self.arm = player, T.arm_of(player)
        self.pl, self.others, self.home, self.at = real_planner(self.arm)
        self.pl.hold(None)
        self.pl.set_pieces(cubes(t))
        self.pl.air = min(self.pl.airs)
        self.one = P.Arm()
        self.R = rotz(self.at.yaw)
        size = next(p.size for p in t.pieces.values() if p.movable)
        half = size[0] / 2
        cube = np.array([[a * half, b * half, c * size[2]] for a in (-1, 1) for b in (-1, 1) for c in (0, 1)])
        cells = [p for p in t.places.values() if p.kind == "cell"]
        xy = np.array([p.xy for p in cells])
        n = round(math.sqrt(len(cells)))
        w = (xy[:, 0].max() - xy[:, 0].min()) / (n - 1) * n / 2
        out = np.array([[a * w, b * w, 0.0] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        s = np.linspace(-1, 1, 5)
        rim = np.array([[a * half, b * half, c * size[2]] for a in s for b in s for c in (0, 1)])
        own = [p for p in t.places.values() if p.kind == "slot" and p.owner == player]
        edge = np.linspace(-w, w, 13)
        line = np.array([[x, y, 0.0] for e in edge for x, y in ((e, -w), (e, w), (-w, e), (w, e))])           # a finger may stand between two corners
        self.need = np.concatenate([out, line, *[np.r_[p.xy, 0.0] + cube for p in cells], *[np.r_[p.xy, 0.0] + rim for p in own]])
        self.board = (self.need - self.at.pos) @ self.R             # in the arm's frame, for ``refuse``
        self.face = out
        self.Tc, self.lens_h = self.one.cam["T"][:3, :3], np.asarray(self.one.cam["lens"], float)
        rng = np.random.default_rng(0)
        self.lim = P.LIMITS - P.LIMIT_KEEP
        Q = rng.uniform(-self.lim, self.lim, (700_000, 6))
        R, p = M.frames(Q)
        p, Rc = p[:, 5] + R[:, 5] @ self.lens_h, R[:, 5] @ self.Tc
        keep = (p[:, 2] > 0.25) & (p[:, 2] < 0.8) & (Rc[:, 2, 2] > 0.3) & (p[:, 0] > 0.0)
        self.Q = Q[keep]
        self.tree = cKDTree(np.hstack([p[keep] / 0.10, Rc[keep][:, :, 0] / 0.35, Rc[keep][:, :, 2] / 0.35]))

    def camera(self, at):
        """(lens, turn about the vertical) on the table."""
        across, back, up, _, turn = at
        seat = T.sees_as(self.player, TABLE)
        if seat == 2:                                            # at -x: the view from -y, a quarter turned
            return np.array([-back, -across, up]), rotz(math.radians(turn))
        s = 1.0 if seat == 1 else -1.0
        return np.array([across, -s * back, up]), rotz(s * (math.pi / 2 + math.radians(turn)))

    def view(self, at):
        lens, Rz = self.camera(at)
        if math.degrees(math.atan2(lens[2], math.hypot(*lens[:2]))) > F.STEEP:
            return None
        R = Rz @ P.camera_axes(at[3], False)
        if not P.in_picture(R, lens, self.need, KEEP).all():
            return None
        return F.size_in_picture(R, lens, self.face), lens, Rz

    def best(self, at):
        """[(q, upside down?)] that count, the way there not looked for yet; and why the others don't."""
        _, lens, Rz = self.view(at)
        out, why = [], []
        lens = (lens - self.at.pos) @ self.R
        for flip in (False, True):
            for q in self.joints(lens, self.R.T @ Rz @ P.camera_axes(at[3], flip)):
                bad = self.refuse(q, lens) or self.crowded(q)
                (why if bad else out).append(bad or (q, flip))
        return out, why or ["no joint angles reach it"]

    def crowded(self, q) -> str:
        for k, (x, _) in self.others.nearest(np.asarray(q, float), 0.0).items():
            if x < ROOM[k not in T.ARMS]:
                return f"too near {f'arm {k}' if k in T.ARMS else k}"
        return ""

    def trip(self, q):
        """What the real look does before it moves (``edwin_real.look.plan``), and the safety check's own measure on the way:
        ({"s", "near": {arm: mm}, "at": who is nearest in the look}, "") or (None, why)."""
        from edwin_real import look, others
        from edwin_real.guards import Refused
        from edwin_real.paths import Caps, pace

        class Now:
            def read(self):
                return self

        now = Now()
        now.q = np.asarray(self.home, float)
        try:
            there, back = look.plan(self.pl, now, np.asarray(q, float), cubes(self.t))
        except Refused as e:
            return None, str(e)
        fine = pace(there, Caps.slow(1.0), True)
        bad = self.others.check(fine, 1.0) + self.others.check(pace(back, Caps.slow(1.0), True), 1.0)
        if bad:
            return None, str(bad[0])
        Qs = np.asarray(fine.q)
        gone = np.r_[0.0, np.cumsum(np.abs(np.diff(Qs, axis=0)) @ others.LEVER)]
        near = {}
        for i in np.unique(np.searchsorted(gone, np.arange(0, gone[-1], 0.006))):
            for k, (x, _) in self.others.nearest(Qs[min(i, len(Qs) - 1)], 1.0).items():
                near[k] = min(near.get(k, 9.0), x)
        close = [k for k, v in near.items() if k in T.ARMS and v < WAY]
        if close:
            return None, f"{1000 * near[close[0]]:.0f} mm from arm {close[0]} on the way"
        there_near = {str(k): round(1000 * x, 1) for k, (x, _) in self.others.nearest(np.asarray(q, float), 0.0).items()}
        return {"s": round(fine.seconds, 1), "near_mm": {str(k): round(1000 * v, 1) for k, v in near.items()}, "in_the_look_mm": there_near}, ""


STEP = 0.02, 0.02, 0.02, 2.5, 3.0            # of the finest grid: across, back, up, pitch, turn
SPAN = (-0.14, 0.06), (0.10, 0.42), (0.32, 0.66), (45.0, 85.0), (-9.0, 9.0)


def grid(k=(2, 2, 2, 2, 3)):
    """Every ``k``-th camera place."""
    ax = [np.arange(lo, hi + 1e-6, n * d) for (lo, hi), d, n in zip(SPAN, STEP, k)]
    return [tuple(round(float(v), 3) for v in p) for p in np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 5)]


def around(at):
    return [tuple(round(at[i] + s * STEP[i], 3) if i == j else at[i] for i in range(5)) for j in range(5) for s in (-1, 1)
            if SPAN[j][0] - 1e-6 <= at[j] + s * STEP[j] <= SPAN[j][1] + 1e-6]


def apart(at, like) -> float:
    """How many steps of the finest grid lie between two camera places."""
    return float(np.linalg.norm((np.asarray(at) - np.asarray(like)) / np.asarray(LIKE)))


def score(room, share):
    return min(room, ENOUGH) + 0.02 * share


def one(job):
    """One player: {place: (room, share, its joints, the roomiest first)} of those that count."""
    global TABLE
    scene, player, seconds, fine, TABLE, like = job
    e, t0 = Eye(scene, player), time.time()
    got, why, tried = {}, {}, set()

    def do(at):
        if at in tried:
            return
        tried.add(at)
        v = e.view(at)
        if not v or v[0] < SHARE:
            return
        ok, bad = e.best(at)
        for b in [] if ok else bad:
            why[b] = why.get(b, 0) + 1
        if ok:
            room = lambda q: min(x for x, _ in e.others.nearest(np.asarray(q, float), 0.0).values())
            ways = sorted(((room(q), q, flip) for q, flip in ok), key=lambda w: -w[0])
            got[at] = (float(ways[0][0]), float(v[0]), [(q, flip) for _, q, flip in ways])

    todo = grid((1,) * 5) if fine else grid()
    if like:                                                   # the nearest to that one first; a dozen that count will do
        todo = sorted({tuple(like), *around(tuple(like)), *todo}, key=lambda at: apart(at, like))
        for at in todo:
            if time.time() - t0 > seconds or len(got) >= 12:
                break
            do(at)
        return player, got, len(tried), sorted(why.items(), key=lambda v: -v[1])[:6]
    np.random.default_rng(0).shuffle(todo)                     # if the time runs out, no side was forgotten
    for at in map(tuple, todo):
        if time.time() - t0 > 0.7 * seconds:
            break
        do(tuple(float(v) for v in at))
    done = set()
    while time.time() - t0 < seconds:                          # then finer, around the best ones
        top = [at for at in sorted(got, key=lambda k: -score(*got[k][:2])) if at not in done][:1]
        if not top or len(done) > 40:
            break
        done.add(top[0])
        for at in around(top[0]):
            do(at)
    return player, got, len(tried), sorted(why.items(), key=lambda v: -v[1])[:6]


def finish(job):
    global TABLE
    scene, player, at, ways, TABLE = job
    e, last = Eye(scene, player), ""
    out = []
    for q, flip in ways[:4]:
        go, bad = e.trip(q)
        if go:
            go["room_mm"] = min(*go["near_mm"].values(), *go["in_the_look_mm"].values())
            out.append(dict(go, q_rad=[round(float(v), 4) for v in q], fingers="high" if flip else "low", at=at, share=round(float(e.view(at)[0]), 3)))
        last = bad or last
    return player, max(out, key=lambda k: min(k["room_mm"], 1000 * ENOUGH) - 0.5 * k["s"]) if out else None, last


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=240, help="for each player")
    ap.add_argument("--players", default="1,2,3,4")
    ap.add_argument("--tries", type=int, default=8, help="the best places whose way there is looked for")
    ap.add_argument("--fine", action="store_true", help="every camera place, not every second one: where few show the board big enough")
    ap.add_argument("--table", default="square", choices=[x for x in T.TABLES if x])
    ap.add_argument("--like", help="the look (its name in the table's file) this one should be nearest to; for one player")
    ap.add_argument("--out")
    a = ap.parse_args()
    global TABLE
    TABLE, like = a.table, None
    if a.like:
        k = T.data(a.table)["boards"][a.scene]["looks"][a.like]
        like = (*(v / 1000 for v in k["camera_mm"]), k["pitch_deg"], k["turn_deg"])
    players = [int(p) for p in a.players.split(",")]
    t0 = time.time()
    say = lambda s: print(f"[{time.time() - t0:4.0f} s] {s}", flush=True)
    looks = {}
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        got = {}
        for p, g, tried, why in pool.imap_unordered(one, [(a.scene, p, a.seconds, a.fine, TABLE, like) for p in players]):
            got[p] = g
            best = sorted(g, key=lambda k: apart(k, like) if like else -score(*g[k][:2]))[:3]
            say(f"player {p}: {tried} places tried, {len(g)} count; roomiest (mm, share, place) {[(round(1000 * g[k][0]), round(g[k][1], 3), k) for k in best]}; refused: {why}")

        def together(who, least):
            """The place that serves these players best, by the one with the least room, its way there found: {player: look} or {}."""
            at_all = set.intersection(*[set(got[p]) for p in who])
            worth = lambda at: -apart(at, like) if like else score(min(got[p][at][0] for p in who), got[who[0]][at][1])
            best = [at for at in sorted(at_all, key=lambda at: -worth(at)) if min(got[p][at][0] for p in who) >= least][:a.tries]
            say(f"players {who}: {len(at_all)} places serve them; best {[(round(1000 * min(got[p][at][0] for p in who)), round(got[who[0]][at][1], 3), at) for at in best[:3]]}")
            found = {}
            for p, k, w in pool.map(finish, [(a.scene, p, at, got[p][at][2], TABLE) for at in best for p in who], chunksize=1):
                if k:
                    found.setdefault(tuple(k["at"]), {})[p] = k
                else:
                    say(f"  player {p}: {w[:160]}")
            whole = [f for f in found.values() if len(f) == len(who) and min(k["room_mm"] for k in f.values()) >= 1000 * least]
            if like:
                return min(whole, key=lambda f: apart(f[who[0]]["at"], like), default={})
            return max(whole, key=lambda f: score(min(k["room_mm"] for k in f.values()) / 1000, f[who[0]]["share"]), default={})

        looks = together(players, ROOM[0] if like else ALL_FOUR)
        if not looks and not like:
            for who in ([p for p in players if not T.look_of(p)], [p for p in players if T.look_of(p)]):
                looks |= together(who, ROOM[0]) if who else {}
    for p, k in looks.items():
        say(f"player {p}: {json.dumps(k)}")
    if a.out:
        with open(a.out, "w", newline="\n") as f:
            json.dump({"scene": a.scene, "looks": looks}, f, indent=1)


if __name__ == "__main__":
    main()
