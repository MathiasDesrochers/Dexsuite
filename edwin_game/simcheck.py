"""Check 2: the text engine's legality equals the sim's, on random positions, without physics.

For each board game and each random position (half reached by random legal play, half random scatters of pieces on
free places and discs in columns), the stand-in table's pieces are put where the text board says, then for every
arm (1-4), every movable piece and every place of the scene the move is answered twice:
- by the text engine (``Board.refuse``), and
- by the sim's own code: ``edwin_sim.scene.Table._do_move``'s checks before moving, then ``edwin_sim.scenes.refuse``
  (which reads the reach tables in ``edwin_sim/reach/``), run unchanged on the stand-in.
Both the verdict and the reason text must match. Then each arm's game legal moves (all pieces) must be exactly the
moves that pass the game's rules and the sim's checks.

    python -m edwin_game.simcheck --positions 200 --seed 0 [--robot gen3_lite] [--out result.json]
"""

from __future__ import annotations

import argparse
import json
import random
import time

from edwin_sim import scenes

from edwin_game.board import ARMS
from edwin_game.games import make_game
from edwin_game.games.base import Move

GAMES = {
    "team_build": {"random_blocked": 3},
    "tictactoe": {"n": 3, "blocked": ["A3"]},
    "tictactoe4": {"n": 4, "blocked": ["B2", "D4"]},
    "connect4": {},
}


def sim_refuse(t, arm, piece, to) -> str:
    """edwin_sim's own answer before moving: Table._do_move's checks, then scenes.refuse."""
    if arm not in ARMS:
        return f"no {t.who(arm)}: {'players' if t.three else 'arms'} are 1 to 4"
    if piece not in t.pieces:
        return f"no piece {piece}"
    if not t.pieces[piece].movable:
        return f"{piece} is fixed (a blocking tile)"
    if scenes.target_kind(t, piece, to) is None:
        return f"no place {to}"
    return scenes.refuse(t, arm, piece, to)


def random_walk(game, rng, steps):
    for _ in range(steps):
        if game.over():
            break
        arm = game.to_move()
        legal = game.legal_moves(arm, all_pieces=True)
        if not legal:
            game.pass_turn(arm, "none")
            continue
        game.play(rng.choice(legal))


def scatter(board, rng):
    """A random position: movable cubes/discs on random free places they may rest on; some discs in columns."""
    t = board.t
    pids = [p for p in t.pieces if t.pieces[p].movable]
    rng.shuffle(pids)
    for pid in pids:
        p = t.pieces[pid]
        if p.kind == "disc":
            cols = [c for c, v in board.cols.items() if len(v) < t.places[c].extra.get("rows", 6)]
            if cols and rng.random() < 0.5:
                board.apply(pid, rng.choice(cols))
                continue
            free = [plid for plid, pl in t.places.items() if pl.kind == "slot" and plid not in board.at]
        else:
            free = [plid for plid, pl in t.places.items() if pl.kind in ("spot", "cell", "slot") and not pl.blocked
                    and plid not in board.at]
        if free and rng.random() < 0.6:
            board.apply(pid, rng.choice(free))


def check_game(key, settings, positions, seed):
    name = "tictactoe" if key.startswith("tictactoe") else key
    rng = random.Random(f"simcheck:{key}:{seed}")
    n_calls = n_legal = n_moves_compared = n_bad = n_bad_lists = 0
    mismatches, legal_mismatches = [], []
    t0 = time.time()
    n_lists = 0
    for k in range(positions):
        game = make_game(name, settings, seed * 100000 + k)
        if k % 2 == 0:
            random_walk(game, rng, rng.randrange(0, 12))
            kind = "walk"
        else:
            scatter(game.board, rng)
            kind = "scatter"
        b = game.board
        b.sync_stand_in()
        t = b.t
        movable = [p for p in t.pieces if t.pieces[p].movable]
        for arm in ARMS:
            for pid in movable:
                for plid in t.places:
                    mine = b.refuse(arm, pid, plid)
                    theirs = sim_refuse(t, arm, pid, plid)
                    n_calls += 1
                    n_legal += 0 if theirs else 1
                    n_bad += mine != theirs
                    if mine != theirs and len(mismatches) < 20:
                        mismatches.append({"position": k, "kind": kind, "arm": arm, "piece": pid, "to": plid,
                                           "text": mine, "sim": theirs})
            if arm in game.active_arms:
                n_lists += 1
                listed = set(game.legal_moves(arm, all_pieces=True))
                expect = {Move(arm, pid, plid) for pid in movable for plid in game.targets(b)
                          if not game.rule_refuse(arm, pid, plid, b, ignore_turn=True) and not sim_refuse(t, arm, pid, plid)}
                n_moves_compared += len(expect | listed)
                n_bad_lists += listed != expect
                if listed != expect and len(legal_mismatches) < 20:
                    legal_mismatches.append({"position": k, "arm": arm, "only_text": sorted(map(str, listed - expect)),
                                             "only_sim": sorted(map(str, expect - listed))})
    return {"game": key, "settings": settings, "positions": positions, "move_checks": n_calls,
            "sim_says_legal": n_legal, "n_mismatches": n_bad, "mismatches": mismatches,
            "legal_lists": n_lists, "legal_list_moves": n_moves_compared, "n_legal_list_mismatches": n_bad_lists,
            "legal_list_mismatches": legal_mismatches,
            "wall_s": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--games", default=",".join(GAMES))
    ap.add_argument("--robot", default=None, help="the scenes' robot (so_101 if not given)")
    ap.add_argument("--arms", type=int, default=None, help="3: two players share an arm (gen3_lite)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = []
    for key in a.games.split(","):
        r = check_game(key, dict(GAMES[key], **({"robot": a.robot} if a.robot else {}), **({"arms": a.arms} if a.arms else {})), a.positions, a.seed)
        print(json.dumps({k: v for k, v in r.items() if k not in ("mismatches", "legal_list_mismatches")}
                         | {"mismatches": len(r["mismatches"]), "legal_list_mismatches": len(r["legal_list_mismatches"])}),
              flush=True)
        res.append(r)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    if any(r["mismatches"] or r["legal_list_mismatches"] for r in res):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
