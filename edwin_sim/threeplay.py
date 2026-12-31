"""One whole game on the three-arm table, in the physics: scripted players, each looks and then moves, everything measured.

    python -m edwin_sim.threeplay --scene tictactoe --out <folder> [--pictures] [--no-looks] [--seed 0]

Players 1 to 4 in turn; 2 and 4 play through arm 2 (``three_arms.py``). Before its move a player's arm goes to its look
pose, takes its picture and comes home. The moves are fixed (``GAMES``), no rule is checked here: this asks the arms, not the
players. For each move: how far off its spot the piece ended, what the arm or its piece touched, whether anything else moved.
For each look: which cells of the board aren't seen (``armview``'s rule: half of the patch a piece stands on), which are cut by
the picture's edge (a corner of the cell is outside: "the whole board" means none), what was touched, and which way up the picture is for its
player (0 degrees: the seat it is told to see from is exactly at the bottom). ``result.json`` has it all, written after each move. ``--start 6``: the game goes on after its first 6 moves, the pieces put where they
belong (a run that was stopped by the launcher's time limit).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from edwin_sim import three_arms
from edwin_sim.armview import FOV_V, Views, to_pixels, where

# (player, place): a drawn game that fills the board, X for 1 and 3, O for 2 and 4; the shape game is 1 and 3 alone
GAMES = {
    "tictactoe": [(1, "A1"), (2, "B2"), (3, "A3"), (4, "A2"), (1, "C2"), (2, "C1"), (3, "B1"), (4, "B3"), (1, "C3")],
    "tictactoe4": [(1, "A1"), (2, "A3"), (3, "B3"), (4, "B2"), (1, "C2"), (2, "D1"), (3, "D4"), (4, "C3"),
                   (1, "A2"), (2, "B1"), (3, "C1"), (4, "C4"), (1, "B4"), (2, "D2"), (3, "D3"), (4, "A4")],
    "shape": [(1, "B2"), (3, "D4"), (1, "C2"), (3, "D3"), (1, "D2")],
    "connect4": [(1, "c4"), (2, "c4"), (3, "c3"), (4, "c5"), (1, "c3"), (2, "c3"), (3, "c5"), (4, "c4"),
                 (1, "c2"), (2, "c6"), (3, "c6"), (4, "c2")],
}
STILL = 0.001          # m: another piece moved more than this was touched
LINE = 0.003           # m: a piece ends at most this far off its spot


class Watch:
    """What an arm touches, and what its piece touches, every 5 steps of the sim."""

    def __init__(self, t, arm, piece=None, to=None):
        racked = to is not None and t.places[to].kind == "column"
        self.under = {k for k, pl in where(t).items() if racked and pl == to}       # a disc lands on those: no fault
        self.t, self.arm, self.piece, self.seen = t, t.arms[arm], piece, set()
        self.looked, self.held = 0, 0          # times looked, times its own piece was in the fingers (must not be 0)

    def _look(self, step):
        if step % 5:
            return
        w = self.t.world
        now = w.touching(self.arm.ent)
        self.looked += 1
        self.held += any(x.split(" - ", 1)[1].split(" (")[0] == self.piece for x in now)
        self.seen |= {x for x in now if x.split(" - ", 1)[1].split(" (")[0] != self.piece}
        for x in w.touching(self.t.pieces[self.piece].ent) if self.piece else ():
            if x.split(" - ", 1)[1].split(" (")[0] in set(self.t.pieces) - self.under:
                self.seen.add(f"{self.piece} - {x.split(' - ', 1)[1]}")

    def __enter__(self):
        self.p0 = {k: p.pose()[0] for k, p in self.t.pieces.items() if k != self.piece}
        self.q0 = {a: x.q() for a, x in self.t.arms.items()}
        self.t.world.recorders.append(self._look)
        return self

    def __exit__(self, *exc):
        self.t.world.recorders.remove(self._look)
        for k, p0 in self.p0.items():
            d = float(np.linalg.norm(self.t.pieces[k].pose()[0] - p0))
            if d > STILL:
                self.seen.add(f"{k} moved {1000 * d:.1f} mm")
        for a, q0 in self.q0.items():
            if self.t.arms[a] is not self.arm and float(np.max(np.abs(self.t.arms[a].q() - q0))) > 0.01:
                self.seen.add(f"arm {a} was pushed")


def turned(t, player, T) -> float:
    """How far the picture is turned (degrees) from upright for its player: 0 is the seat it sees from at the bottom."""
    from edwin_sim import layout_gen3_lite

    d = np.r_[np.array(layout_gen3_lite.ARM_DIRS[three_arms.sees_as(player, three_arms.table_of(t.config))], float), 0.0]
    uv, _ = to_pixels(T, np.array([0.05 * d, -0.05 * d]))            # nearer to that seat, farther from it
    x, y = uv[0] - uv[1]
    return math.degrees(math.atan2(x, y))                          # rows go down: the nearer point is lower, so y > 0


def board_cells(t):
    return [k for k, p in t.places.items() if p.kind in ("spot", "cell", "column")]


def cut(t, views, T, fov=FOV_V) -> dict:
    """{cell cut by the picture's edge: how far outside its worst corner is, px}. A column: the rack's face, as the camera sees it."""
    from edwin_sim.armview import rack_cells

    S = t.L.SIZES
    n = round(math.sqrt(len(board_cells(t))))
    half = (S["cell_mark"][n] if t.name.startswith("tictactoe") else S["spot_mark"]) / 2
    out = {}
    racks = rack_cells(t, T[:3, 3]) if t.name == "connect4" else {}
    for k in board_cells(t):
        x, y = t.places[k].xy
        pts = racks[k].reshape(-1, 3) if racks else [(x + a * half, y + b * half, 0.0) for a in (-1, 1) for b in (-1, 1)]
        uv, z = to_pixels(T, pts, views.res, fov)
        far = float(max(np.max(-uv), np.max(uv - np.array(views.res)))) if np.all(z > 0) else math.inf
        if far > 0:
            out[k] = round(far, 1)
    return out


def look(t, views, player, out, pictures):
    with Watch(t, t.arm_of(player)) as w:
        s = views.look(player)
    miss = [k for k in board_cells(t) if k not in s.seen]
    r = {"player": player, "arm": t.arm_of(player), "seconds": s.seconds, "board_not_seen": miss, "cut_px": cut(t, views, s.T, s.fov),
         "touched": sorted(w.seen), "turned_deg": round(turned(t, player, s.T), 1), "home": t.arms[t.arm_of(player)].at_home()}
    if pictures:
        import imageio

        r["picture"] = f"look{len(out):02d}_player{player}.png"
        imageio.imwrite(os.path.join(pictures, r["picture"]), s.rgb)
    return r


def after(t, moves) -> dict:
    """{piece: place} once these moves of a game are played, each player's pieces taken in their order."""
    mine = {p: [k for k, q in t.pieces.items() if q.owner == p and q.movable] for p in t.players}
    return {mine[player].pop(0): to for player, to in moves}


def play(t, views, game, folder, looks=True, pictures=False, say=print, res=None, keep=lambda: None, start=0):
    res = {} if res is None else res
    res.update(looks=[], moves=[])
    pics = folder if pictures else None
    for player, to in game[start:]:
        if looks:
            res["looks"].append(look(t, views, player, res["looks"] + [None] * start, pics))
            say(json.dumps(res["looks"][-1]), flush=True)
        at = where(t)
        piece = next((p for p, q in t.pieces.items() if q.owner == player and str(at.get(p)).startswith("s")), None)
        if piece is None:
            res["moves"].append({"player": player, "arm": t.arm_of(player), "to": to, "ok": False, "reason": "no piece left"})
            continue
        with Watch(t, t.arm_of(player), piece, to) as w:
            r = t.do_move(player, piece, to)
        ended = where(t).get(piece)
        off = 1000 * float(np.linalg.norm(t.pieces[piece].pose()[0][:2] - t.places[to].xy))       # from the piece itself
        res["moves"].append({"player": player, "arm": r["arm"], "piece": piece, "from": at[piece], "to": to, "ok": r["ok"],
                             "reason": r["reason"], "ended": ended, "off_mm": round(off, 3),
                             "touched": sorted(w.seen), "looked": w.looked, "held": w.held, "sim_s": r["sim_s"]})
        say(json.dumps(res["moves"][-1]), flush=True)
        keep()
    return res


def verdict(res) -> dict:
    """The lines of the sheet's checks: every move lands within 3 mm and touches nothing; every look shows the whole board,
    touches nothing, and is upright for its player."""
    bad_moves = [m for m in res["moves"] if not m["ok"] or m["ended"] != m["to"] or m["off_mm"] is None
                 or m["off_mm"] > 1000 * LINE or m["touched"] or not m["held"]]
    looks = res.get("shared_looks", []) + res["looks"]
    bad_looks = [k for k in looks if k["board_not_seen"] or k["cut_px"] or k["touched"] or abs(k["turned_deg"]) > 45 or not k["home"]]
    offs = [m["off_mm"] for m in res["moves"] if m.get("off_mm") is not None]
    return {"moves": len(res["moves"]), "moves_ok": len(res["moves"]) - len(bad_moves), "worst_off_mm": max(offs, default=None),
            "looks": len(looks), "looks_ok": len(looks) - len(bad_looks),
            "each_player": {p: sum(m["player"] == p for m in res["moves"]) for p in three_arms.PLAYERS}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, choices=sorted(GAMES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--start", type=int, default=0, help="go on after this many moves of the game")
    ap.add_argument("--no-looks", action="store_true", help="moves only (no picture is drawn)")
    ap.add_argument("--pictures", action="store_true", help="keep every picture")
    a = ap.parse_args()
    from edwin_sim.scene import Table

    os.makedirs(a.out, exist_ok=True)
    t0, views = time.time(), Views()
    t = Table.build(a.scene, seed=a.seed, cameras=False, before_build=views.before_build, robot="gen3_lite", arms=3,
                    **json.loads(a.config))
    print(f"built, {time.time() - t0:.0f} s", flush=True)
    res = {"scene": a.scene, "seed": a.seed, "config": a.config, "numbers": three_arms.data()["boards"][a.scene].get("state")}
    file = os.path.join(a.out, f"result{f'_from{a.start}' if a.start else ''}.json")

    def keep():
        res["wall_s"] = round(time.time() - t0, 1)
        with open(file, "w") as f:
            json.dump(res, f, indent=1)

    try:
        if a.start:
            from edwin_sim.viewcheck import put

            put(t, after(t, GAMES[a.scene][:a.start]))
            t.world.step(40)
        elif not a.no_looks:        # both sides of the shared arm, on the board as built: each board, whoever plays it
            res["shared_looks"] = [look(t, views, p, [], None) for p in three_arms.PLAYERS if three_arms.look_of(p)]
            print(json.dumps(res["shared_looks"]), flush=True)
        play(t, views, GAMES[a.scene], a.out, not a.no_looks, a.pictures, res=res, keep=keep, start=a.start)
        res["verdict"] = verdict(res)
    finally:                      # what was measured is kept even if an arm gets stuck
        keep()
    print(json.dumps({"scene": a.scene, **res["verdict"], "wall_s": res["wall_s"]}))


if __name__ == "__main__":
    main()
