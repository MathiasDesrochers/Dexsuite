"""A game played again from its log alone: the same choices through the same rules must give the same outcomes, the same views, the same
end. ``check`` returns what doesn't match, nothing if all does."""

from __future__ import annotations

from fourarms import views
from fourarms.board import HOME, PLATES
from fourarms.log import clean, read
from fourarms.rules import GAMES, INVALID, PLACED


def check(path: str) -> list[str]:
    rows = read(path)
    head, end = rows[0], rows[-1]
    if head["kind"] != "scenario" or end["kind"] != "outcome":
        return ["the game has no end: it was killed, or it still runs"]
    s, bad = head["settings"], []
    g = GAMES["connect5"](s["tries"], s["invalid"] == "turn") if head["game"] == "connect5" else GAMES["meeting"](s["rounds"])
    turns = [r for r in rows if r["kind"] == "turn"]
    at = dict(HOME)
    masks = {k: frozenset(v) for k, v in head["masks"].items()}

    def same(what, a, b):
        if clean(a) != clean(b):
            bad.append(f"turn {t['n']}: {what}: the log says {b}, the replay {a}")

    def moved(t):
        m = t.get("moved")
        if isinstance(m, dict) and "cube" in m:
            same("where the cube was", at[m["cube"]], m["start"])
            if m["end"] in at.values():
                bad.append(f"turn {t['n']}: {m['end']} had a cube already")
            at[m["cube"]] = m["end"]

    if head["game"] == "connect5":
        for t in turns:
            same("who plays", g.seat, t["seat"])
            if t["visible"] is not None:
                same("what it saw", views.seen(at, masks[str(t["seat"])]), t["visible"])
            same("the outcome", g.play(t["seat"], t["choice"]), t["outcome"])
            moved(t)
            if t["outcome"] == PLACED and isinstance(t.get("moved"), dict) and "cube" in t["moved"]:
                same("where the cube went", t["choice"], t["moved"]["end"])
    else:
        for i in range(0, len(turns) - 3, 4):
            four = turns[i:i + 4]
            for t in four:
                if t["visible"] is not None:
                    same("what it saw", views.on_plates(at), t["visible"])
            goes = {k: p for k, _, p in g.play({t["seat"]: t["choice"] for t in four})}
            for t in four:
                same("the outcome", INVALID if t["choice"] is None else PLACED, t["outcome"])
                same("a move", t["seat"] in goes, isinstance(t.get("moved"), dict))
                moved(t)
                if t["seat"] in goes and isinstance(t["moved"], dict) and "end" in t["moved"]:
                    same("where the cube went", PLATES[t["choice"]][t["seat"]], t["moved"]["end"])
    t = {"n": "the end"}
    for k, v in g.score().items():
        same(k, v, end[k])
    if end["status"] == "finished" and not g.over:
        bad.append("the log says finished, the replay isn't")
    return bad


