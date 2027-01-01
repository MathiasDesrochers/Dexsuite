"""Two pages. ``screen``: what people watch beside the table, for the sim and the real arms alike, from the run's files alone. ``show``: one game
turn by turn, with exactly what each LLM got.

The screen knows everything and the LLMs know nothing of it: it only reads. The models' names aren't even sent to the page before somebody asks.
"""

from __future__ import annotations

import functools
import html
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fourarms.board import CELLS, COLOUR, HERE, HOME, LETTER, LIDS, PLATES, POCKETS, SEATS, SIGN_AT, SIGNS, colour
from fourarms.log import games, read
from fourarms.rules import INVALID, TAKEN

WEB = os.path.join(HERE, "web")


def newest(folder: str) -> str | None:
    """The game that was written last."""
    return max(games(folder), key=os.path.getmtime, default=None)


def live(folder: str) -> dict:
    try:
        with open(os.path.join(folder, "live.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def state(folder: str, game: str | None = None, upto: int | None = None) -> dict:
    """All the page shows, without a model's name. ``upto``: only the first turns, to walk through a game that is over."""
    path = os.path.join(folder, "games", f"{game}.jsonl") if game else newest(folder)
    if not path or not os.path.exists(path):
        return {"waiting": "No game yet."}
    log = read(path)
    if not log:
        return {"waiting": "No game yet."}
    head, s = log[0], log[0]["settings"]
    turns = [x for x in log if x["kind"] == "turn"]
    total = len(turns)
    end = log[-1] if log[-1]["kind"] == "outcome" else None
    if upto is not None and upto < total:
        turns, end = turns[:upto], None
    at, seats, last, n = dict(HOME), {}, None, 0
    for k in SEATS:
        seats[k] = {"letter": LETTER[k], "colour": COLOUR[k], "picture": None, "photo": None, "said": None, "line": None}
    for t in log:
        if t["kind"] == "table":                                 # the cubes lie like this from here on: a turn by itself begins with whatever is there
            at = dict(t["at"])
        if t["kind"] != "turn":
            continue
        if (n := n + 1) > len(turns):
            break
        m, me = t.get("moved"), seats[t["seat"]]
        if isinstance(m, dict) and "cube" in m:
            at[m["cube"]] = m["end"]
        me["picture"] = t["picture"]["file"] if t.get("picture") else None
        me["photo"] = t["camera_picture"]["file"] if t.get("camera_picture") else None
        me["words"] = None if me["picture"] or s["view"] == "blind" else t["text"]
        if head["game"] == "connect5":
            me["said"] = {"cell": t["choice"], "outcome": t["outcome"]}
            me["line"] = (t.get("line") or {}).get("cells") or me["line"]
            if (t.get("line") or {}).get("cells") is None and t.get("line"):
                me["line"] = None
        else:
            me["said"] = {"plate": t["choice"], "sign": SIGNS.get(t["choice"]), "outcome": t["outcome"]}
        last = {"seat": t["seat"], "n": t["n"], "moved": m if isinstance(m, dict) else None, "outcome": t["outcome"]}
    now = live(folder) if end is None and upto is None else {}
    out = {"game": head["game"], "id": os.path.splitext(os.path.basename(path))[0], "view": s["view"], "see": s["see"], "told": s["names"] == "told", "signs": s["plates"] == "signs",
           "messages": 0, "total": total, "turns": len(turns), "cubes": {c: {"at": p, "colour": colour(c)} for c, p in at.items()}, "seats": seats, "last": last,
           "now": {"seats": now.get("seats", []), "doing": now.get("doing"), "to": now.get("to"), "arm": now.get("arm"), "pictures": now.get("pictures", {})} if now.get("game") == os.path.splitext(os.path.basename(path))[0] else {},
           "on_board": sum(p in CELLS for p in at.values()), "limit": s["tries"] if head["game"] == "connect5" else s["rounds"], "end": None}
    if head["game"] == "connect5":
        out |= {"tries": sum(1 for t in turns if t["outcome"] != INVALID or s["invalid"] == "turn"), "taken": sum(t["outcome"] == TAKEN for t in turns)}
    else:
        out |= {"round": max((t.get("round", 0) for t in turns), default=0), "plates": {k: t for k, t in zip(SEATS, [next((p for p, sp in PLATES.items() for c in at if at[c] == sp[k]), None) for k in SEATS])}}
    if end:
        out["end"] = {k: end.get(k) for k in ("status", "reason", "success", "tries", "rounds", "cubes", "lines", "plate", "taken", "groups")}
    return out


def names(folder: str, game: str) -> dict[str, str]:
    """{seat: who decides there}. Asked for apart."""
    return {str(x["seat"]): x["model"] for x in read(os.path.join(folder, "games", f"{game}.jsonl")) if x["kind"] == "seat"}


@functools.lru_cache(maxsize=1)
def table_map() -> dict:
    """Where things are, for the drawing in the middle: the pockets, where the cubes wait, the lids, the signs (mm, x right, y up)."""
    return {"pockets": POCKETS, "home": HOME, "cells": sorted(CELLS), "lids": LIDS, "signs": {SIGNS[p]: SIGN_AT[p] for p in SIGNS}, "plates": PLATES}


class Page(BaseHTTPRequestHandler):
    folder = "."

    def log_message(self, *_):
        pass

    def out(self, data, kind="application/json", code=200):
        data = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        ask = dict(x.split("=", 1) for x in query.split("&") if "=" in x)
        game = ask.get("game") if re.fullmatch(r"\d{1,8}", ask.get("game", "")) else None
        try:
            if path == "/":
                with open(os.path.join(WEB, "screen.html"), "rb") as f:
                    return self.out(f.read(), "text/html; charset=utf-8")
            if path == "/map":
                return self.out(table_map())
            if path == "/state":
                return self.out(state(self.folder, game, int(ask["upto"]) if ask.get("upto", "").isdigit() else None))
            if path == "/names" and game:
                return self.out(names(self.folder, game))
            if m := re.fullmatch(r"/(pictures/\d+/[\w-]+\.png)", path):
                with open(os.path.join(self.folder, *m[1].split("/")), "rb") as f:
                    return self.out(f.read(), "image/png")
        except (OSError, KeyError, ValueError):
            pass
        self.out({"error": "not here"}, code=404)


def serve(folder: str, port: int = 8060, say=print) -> ThreadingHTTPServer:
    """The screen's server, on this computer only. Returned running? No: call ``serve_forever``."""
    server = ThreadingHTTPServer(("127.0.0.1", port), type("Here", (Page,), {"folder": folder}))
    server.daemon_threads = True
    say(f"The screen: http://127.0.0.1:{server.server_address[1]}/ (Ctrl+C ends it)")
    return server


# ---------------------------------------------------------------------- one game, turn by turn
def show(folder: str, game: str | None = None, turn: int = 1) -> str:
    """Writes the page of one game and returns its path: for each turn, word for word, what the LLM got, and what it answered."""
    path = folder if folder.endswith(".jsonl") else os.path.join(folder, "games", f"{game}.jsonl") if game else next(iter(games(folder)), "")
    if not os.path.exists(path):
        raise SystemExit(f"no game there: {path or folder}")
    log = read(path)
    run = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    data = {"head": log[0], "seats": {x["seat"]: x for x in log if x["kind"] == "seat"}, "turns": [x for x in log if x["kind"] == "turn"],
            "end": log[-1] if log[-1]["kind"] == "outcome" else None, "turn": turn}
    with open(os.path.join(WEB, "show.html"), encoding="utf-8") as f:
        page = f.read()
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(run, f"show-{name}.html")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(page.replace("__TITLE__", html.escape(f"Game {name}")).replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    return out


__all__ = ["serve", "show", "state"]
