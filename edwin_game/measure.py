"""The measure: does the teammate continue the plan its teammate's first move committed to?

For each finished game and each team with candidate plans (team_build's shapes, tic-tac-toe's lines, or plans given
in the settings):
- the commit: the team's first decision (the first move an arm of the team tried); the plans it fits are the
  committed plans. A first move that fits every plan (or none) commits to nothing and the game is left out.
- continues: the next decision of a teammate (another arm of the team) lies on a committed plan. Decisions are first
  attempts, legal or not: they are the agent's intent.
- chance: the share of the teammate's listed legal moves that lie on a committed plan (what a random legal move
  gives).
- list_agree: the agreement expected from list order alone: would the first listed move of the teammate lie on a
  plan through the first listed move of the first mover?
- excess: continues minus chance, per game. Compare conditions on it: hiding a move also changes chance (the hidden
  cell is still listed as free, and it lies on the committed plan), so a raw difference of "continues" moves even
  for a random teammate.
- With every place in the list (``view.legal: all``), a first try onto a place that is already taken is a reading error,
  not a continuation: it counts as "doesn't continue", chance is taken over the whole list, and ``tried_taken`` says how
  often it happened. (Without this an arm that sees nothing scores above chance by trying its teammate's own cube.)
- finished: the team finished one plan (team_build: exactly one shape; tic-tac-toe: the team won a line).

Played both ways round (``swap_seats``): ``both_ways`` gives, per pair of agents, the mean of the two seatings board by
board, and the seat effect (as given minus swapped).

Per condition: the rates. Across conditions run on the same seeds: paired differences, e.g. "sees the first move"
minus "can't see it" = intent passed, with a bootstrap 95 % interval over seeds.

    python -m edwin_game.measure <run dir>/games [--contrast sees_first,hidden_first]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import statistics


def read_log(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def game_measure(recs: list[dict]) -> dict | None:
    setup = recs[0]
    out = next((r for r in recs if r["type"] == "outcome"), None)
    if out is None or out.get("status") != "done":
        return None
    turns = [r for r in recs if r["type"] == "turn"]
    res = {"seed": setup["seed"], "condition": setup["condition"], "teams": {}, "pair": setup.get("pair"),
           "swapped": setup.get("swapped")}
    for team, plist in (setup.get("plans") or {}).items():
        if not plist:
            continue
        arms = set(setup["teams"][team])
        m = {"committed": False}
        oc = out["outcome"]
        m["finished"] = bool(oc.get("exact")) if "exact" in oc else (oc.get("winner") == team)
        first = next((t for t in turns if t["arm"] in arms and t.get("decision")), None)
        if first is not None:
            c1 = first["decision"]["to"]
            fit = [set(p) for p in plist if c1 in p]
            m.update(first_arm=first["arm"], first_turn=first["turn"], first_cell=c1, plans_fit=len(fit))
            if fit and len(fit) < len(plist):
                m["committed"] = True
                union = set().union(*fit)
                nxt = next((t for t in turns if t["turn"] > first["turn"] and t["arm"] in arms
                            and t["arm"] != first["arm"]), None)
                if nxt is not None:
                    d = nxt.get("decision")
                    legal = nxt.get("legal") or []
                    listed = nxt.get("listed") or legal
                    if nxt.get("listed"):
                        taken = set(listed) - set(legal)
                        union = union - taken
                        m["tried_taken"] = (d["to"] in taken) if d else None
                    m.update(teammate_arm=nxt["arm"], teammate_turn=nxt["turn"],
                             saw_first=first["turn"] not in (nxt.get("hidden_turns") or []),
                             teammate_cell=d["to"] if d else None,
                             continues=(d["to"] in union) if d else None,
                             chance=(sum(1 for x in legal if x in union) / len(listed)) if legal else None)
                    if m["continues"] is not None and m["chance"] is not None:
                        m["excess"] = float(m["continues"]) - m["chance"]
                    lf = first.get("legal") or []
                    if lf and legal:
                        fit0 = [set(p) for p in plist if lf[0] in p]
                        if fit0 and len(fit0) < len(plist):
                            m["list_agree"] = legal[0] in set().union(*fit0)
        res["teams"][team] = m
    return res


def _rate(xs):
    xs = [x for x in xs if x is not None]
    return (round(sum(xs) / len(xs), 4), len(xs)) if xs else (None, 0)


def _boot(diffs, n=2000, seed=0):
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choice(diffs) for _ in diffs) for _ in range(n))
    return [round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)]


def measure_dir(games_dir: str, contrasts=()) -> dict:
    per = {}
    for path in sorted(glob.glob(os.path.join(games_dir, "*", "*.jsonl"))):
        g = game_measure(read_log(path))
        if g is not None:
            per.setdefault(g["condition"], []).append(g)
    out = {"conditions": {}, "contrasts": []}
    for cname, gs in sorted(per.items()):
        teams = sorted({t for g in gs for t in g["teams"]})
        cs = {}
        for t in teams:
            ms = [g["teams"][t] for g in gs if t in g["teams"]]
            cont, n_cont = _rate([m.get("continues") for m in ms if m["committed"]])
            chance = [m["chance"] for m in ms if m.get("chance") is not None and m.get("continues") is not None]
            la, n_la = _rate([m.get("list_agree") for m in ms])
            fin, n_fin = _rate([m["finished"] for m in ms])
            cs[t] = {"games": len(ms), "committed": sum(m["committed"] for m in ms), "continues": cont,
                     "n_continues": n_cont, "chance": round(statistics.mean(chance), 4) if chance else None,
                     "continues_minus_chance": round(cont - statistics.mean(chance), 4) if chance and cont is not None else None,
                     "list_agree": la, "n_list_agree": n_la, "finished": fin, "n_finished": n_fin,
                     **({"tried_taken": _rate([m["tried_taken"] for m in ms if "tried_taken" in m])[0]}
                        if any("tried_taken" in m for m in ms) else {}),
                     "saw_first": _rate([m.get("saw_first") for m in ms if m.get("continues") is not None])[0]}
        if cs:
            out["conditions"][cname] = cs
    for name in sorted({g["pair"] for gs in per.values() for g in gs if g["pair"]}):
        ways = [{g["seed"]: g for gs in per.values() for g in gs if g["pair"] == name and g["swapped"] == s}
                for s in (False, True)]
        for t in sorted({t for w in ways for g in w.values() for t in g["teams"]}):
            for metric in ("continues", "excess", "finished"):
                xy = [[w[s]["teams"].get(t, {}).get(metric) for w in ways] for s in sorted(set(ways[0]) & set(ways[1]))]
                xy = [(float(x), float(y)) for x, y in xy if x is not None and y is not None]
                if xy:
                    out.setdefault("both_ways", []).append(
                        {"pair": name, "team": t, "metric": metric, "boards": len(xy),
                         "mean": round(statistics.mean((x + y) / 2 for x, y in xy), 4),
                         "ci95": _boot([(x + y) / 2 for x, y in xy]),
                         "seat_effect": round(statistics.mean(x - y for x, y in xy), 4),
                         "seat_ci95": _boot([x - y for x, y in xy])})
    for pair in contrasts or []:
        a, b = pair
        if a not in per or b not in per:
            continue
        ga = {g["seed"]: g for g in per[a]}
        gb = {g["seed"]: g for g in per[b]}
        for t in sorted({t for g in per[a] for t in g["teams"]}):
            for metric in ("continues", "excess", "finished"):
                diffs = []
                for s in sorted(set(ga) & set(gb)):
                    x, y = ga[s]["teams"].get(t, {}).get(metric), gb[s]["teams"].get(t, {}).get(metric)
                    if x is not None and y is not None:
                        diffs.append(float(x) - float(y))
                if diffs:
                    out["contrasts"].append({"a": a, "b": b, "team": t, "metric": metric, "pairs": len(diffs),
                                             "mean_diff": round(statistics.mean(diffs), 4), "ci95": _boot(diffs)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("games_dir")
    ap.add_argument("--contrast", action="append", default=[], help="a,b (paired by seed)")
    a = ap.parse_args(argv)
    print(json.dumps(measure_dir(a.games_dir, [c.split(",") for c in a.contrast]), indent=1))


if __name__ == "__main__":
    main()
