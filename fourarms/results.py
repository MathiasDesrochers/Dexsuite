"""The table of numbers, from the logs alone: one line for each view and team, as in the paper.

Connect 5        Success    games that ended with a full line, of all that were finished
                 Attempts   tries a game, on average (everybody's, taken cells included)
                 Rejects    tries on a taken cell, a game
                 Optimal    games that made a line with its first five tries
Meeting point    Success    games where the four cubes met
                 Rounds     rounds a game, on average (the last one allowed when they never met)
                 At once    games where they met in the first round
                 Group      the biggest group after the last round, on average

The games of a dry run are in no number either: nobody was asked. A game that was stopped (a server down, no money left, a cube that fell) is in no number: it's listed under the table with its reason.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from statistics import mean

from fourarms.board import SEATS
from fourarms.log import games, read

VIEWS = {"whole": "Full", "nearest": "Nearest 10", "random": "Random 12", "blind": "Blind"}
MAY_DIFFER = ("table", "see", "cells", "plates", "labels", "arm1", "invalid", "tries", "rounds", "ask_again", "rules")      # what else can make two games different


def row(path: str) -> dict | None:
    """One game as one flat row; None if it has no end yet."""
    log = read(path)
    if not log or log[0]["kind"] != "scenario" or log[-1]["kind"] != "outcome":
        return None
    head, end, s = log[0], log[-1], log[0]["settings"]
    who = {x["seat"]: x["model"] for x in log if x["kind"] == "seat"}
    turns = [x for x in log if x["kind"] == "turn"]
    n = Counter(who.values())
    team = " + ".join(f"{k} {m}" for m, k in sorted(n.items(), key=lambda x: (-x[1], x[0])))
    calls = [c for t in turns for c in t["calls"]]
    out = {"file": path, "game": head["game"], "index": head["index"], "seed": head["seed"], "team": team, "dry": head.get("dry", False), "view": s["view"], "names": s["names"],
           **{k: s.get(k, head.get(k)) for k in MAY_DIFFER}, **{f"seat{k}": who[k] for k in SEATS},
           **{k: end.get(k) for k in ("status", "error", "reason", "success", "seconds", "usd", "tokens_in", "tokens_out")},
           "calls": len(calls), "asked_again": sum(len(t["calls"]) > 1 for t in turns), "no_answer": end.get("invalid", 0)}
    if s["see"] == "words" or s["view"] == "blind":
        out["labels"] = "-"                                 # no picture, so nothing was written on it
    out["plates" if head["game"] == "connect5" else "cells"] = "-"
    out["rounds" if head["game"] == "connect5" else "tries"] = "-"
    if head["game"] == "connect5":
        out |= {"attempts": end["tries"], "rejects": end["taken"], "cubes": end["cubes"], "outside": end["outside"], "optimal": end["perfect"]}
    else:
        out |= {"attempts": end["rounds"], "optimal": end["first_round"], "group": end["groups"][-1] if end["groups"] else 0}
    return out


def table(rows: list[dict], keys: list[tuple[str, str]]) -> list[list[str]]:
    """The lines of one table. ``keys``: [(its title, the field)] of what tells the lines apart."""
    c5 = rows[0]["game"] == "connect5"
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(str(r[k]) for _, k in keys)].append(r)
    order = {v: i for i, v in enumerate(VIEWS)}
    out = [[t for t, _ in keys] + (["Success", "Attempts", "Rejects", "Optimal"] if c5 else ["Success", "Rounds", "At once", "Group"]) + ["No answer"]]
    for k, g in sorted(groups.items(), key=lambda x: [(order.get(v, 99), v) for v in x[0]]):
        n = len(g)
        out.append([VIEWS.get(v, v) if f == "view" else v for v, (_, f) in zip(k, keys)]
                   + [f"{sum(bool(r['success']) for r in g)}/{n}", f"{mean(r['attempts'] for r in g):.2f}"]
                   + ([f"{mean(r['rejects'] for r in g):.2f}", f"{sum(bool(r['optimal']) for r in g)}/{n}"] if c5 else
                      [f"{sum(bool(r['optimal']) for r in g)}/{n}", f"{mean(r['group'] for r in g):.2f}"])
                   + [f"{mean(r['no_answer'] for r in g):.2f}"])
    return out


def text(lines: list[list[str]], left: int) -> str:
    """A table for people and for Markdown alike. ``left``: how many columns are words."""
    wide = [max(len(r[i]) for r in lines) for i in range(len(lines[0]))]
    say = lambda r: "| " + " | ".join(v.ljust(w) if i < left else v.rjust(w) for i, (v, w) in enumerate(zip(r, wide))) + " |"
    rule = "|" + "|".join("-" * (w + 1) + ("-" if i < left else ":") for i, w in enumerate(wide)) + "|"
    return "\n".join([say(lines[0]), rule, *map(say, lines[1:])])


def results(folders: list[str], csv_path: str = "", say=print) -> dict[str, list[dict]]:
    """Prints the tables of every game under these folders. Returns {game: its finished rows}."""
    paths = sorted({p for f in folders for p in games(f)})
    all_ = [row(p) for p in paths]
    rows, running = [r for r in all_ if r], sum(r is None for r in all_)
    dry, rows = [r for r in rows if r["dry"]], [r for r in rows if not r["dry"]]
    done = {g: [r for r in rows if r["game"] == g and r["status"] == "finished"] for g in ("connect5", "meeting")}
    for g, title in (("connect5", "Connect 5"), ("meeting", "Meeting point")):
        if not (some := done[g]):
            continue
        differ = [k for k in MAY_DIFFER if len({str(r[k]) for r in some}) > 1]
        fixed = ", ".join(f"{k} {some[0][k]}" for k in MAY_DIFFER if k not in differ and some[0][k] != "-")
        say(f"\n{title}, {len(some)} game{'s' * (len(some) != 1)} ({fixed})\n")
        more = [(k.replace("_", " ").capitalize(), k) for k in differ]
        if len({r["team"] for r in some}) > 1 or len({r["names"] for r in some}) > 1:
            say("All teams together:\n")
            keys = [("View", "view"), *more]
            say(text(table(some, keys), len(keys)) + "\n\nTeam by team:\n")
        keys = [("View", "view"), ("Team", "team"), ("Names", "names"), *more]
        say(text(table(some, keys), len(keys)))
    stopped = [r for r in rows if r["status"] != "finished"]
    if stopped:
        say(f"\n{len(stopped)} game{'s' * (len(stopped) != 1)} stopped before the end, in none of these numbers:")
        for why, k in Counter((r["error"], r["reason"]) for r in stopped).most_common(8):
            say(f"  {k} x {why[0]}: {why[1]}")
    if running:
        say(f"\n{running} game{'s' * (running != 1)} without an end: still running, or the run was killed.")
    if dry:
        say(f"\n{len(dry)} game{'s' * (len(dry) != 1)} of a dry run: no LLM was asked, a free player answered. They count for nothing.")
    elif not rows:
        say("No finished game there.")
    usd = sum(r["usd"] or 0 for r in rows)
    if usd:
        say(f"\n{sum(r['calls'] for r in rows)} calls, ${usd:.4f} in all.")
    if csv_path and rows:
        names = list(dict.fromkeys(k for r in rows for k in r))
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, names)
            w.writeheader()
            w.writerows(rows)
        say(f"\nOne line a game: {csv_path}")
    return done


__all__ = ["results", "row"]
