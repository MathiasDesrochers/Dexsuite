"""Checks of the pictures the LLMs get, on the logs of finished runs.

    python -m edwin_game.picturecheck read <run folder> ... [--out read.json]
        Every picture against its own game: the log is played again in text, and the board read back from the picture's
        colours (``picread``: seen from that arm's seat) has to be the game's board at that turn. Also: the file is the
        one logged, no two turns share a file, and the fingerprint in the LLM's request is that file's.
    python -m edwin_game.picturecheck same <live run folder> ... --work <folder> [--out same.json]
        The live pictures against the fast way's for the same game, turn and arm: the mean difference in grey levels
        (of 255), and whether both show the same places and pieces.
    python -m edwin_game.picturecheck leaks <run folder> ... [--out leaks.json]
        Every message of the own views (system, text, tool, refusals, the picture file's name) searched for a name the arms
        share. World views are counted beside it, to show the search finds them.

    python -m edwin_game.picturecheck live <live run folder> ... [--out live.json]
        The live games counted: finished, moves done, moves tried twice, refused answers, touches, seconds a turn (looking,
        moving), and whether the table was the game's board after every move.

Nothing here calls a model."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

from edwin_game import seats
from edwin_game.games import make_game
from edwin_game.games.base import Move
from edwin_game.measure import read_log
from edwin_game.pictures import FastPictures, fingerprint, played


def logs(folders) -> list[str]:
    return sorted(p for f in folders for p in glob.glob(os.path.join(f, "games", "*", "*.jsonl")))


def turns(path: str):
    """(setup, game as it stands before the turn, the turn's record) for every turn of a log, played again in text."""
    recs = read_log(path)
    setup = recs[0]
    g = make_game(setup["game"], setup["settings"], setup["seed"])
    g.tag = setup["game_id"]
    for r in recs:
        if r["type"] != "turn":
            continue
        assert (r["turn"], r["arm"]) == (g.turn, g.to_move()), path
        yield setup, g, r
        if r["result"] == "moved":
            g.play(Move(**r["move"]))
        elif r["result"] == "passed":
            g.pass_turn(r["arm"], r.get("why", ""))


def kind_of(setup) -> str:
    return setup["view"].get("kind", "world_text")


def sent(turn) -> list[dict]:
    return [a["llm"]["request"] for a in turn["attempts"] if (a.get("llm") or {}).get("request")]


# ---------------------------------------------------------------------- read
def check_read(folders) -> dict:
    from edwin_game.picread import colours_of, read

    out, files, bad = {}, {}, []
    for path in logs(folders):
        n = None
        for setup, g, r in turns(path):
            pic = r.get("picture")
            if not pic:
                continue
            kind = kind_of(setup)
            row = out.setdefault(f"{setup['scene']} {kind}", {"games": 0, "swapped": 0, "pictures": 0, "wrong": 0, "requests": 0,
                                                             "arms": {}})
            if n is None:
                n = 1
                row["games"] += 1
                row["swapped"] += bool(setup.get("swapped"))
            row["pictures"] += 1
            row["arms"][str(r["arm"])] = row["arms"].get(str(r["arm"]), 0) + 1
            why = []
            if fingerprint(pic["path"]) != pic["sha256"]:
                why.append("the file isn't the one logged")
            if files.setdefault(os.path.realpath(pic["path"]), (path, r["turn"])) != (path, r["turn"]):
                why.append("another turn has the same file")
            if pic.get("board") is not None and pic["board"] != played(g.board):
                why.append("logged with another board")
            if (pic.get("arm", r["arm"]), pic.get("turn", r["turn"]), pic.get("game", g.tag)) != (r["arm"], r["turn"], g.tag):
                why.append("logged for another turn, arm or game")
            for q in sent(r):
                row["requests"] += 1
                if f"sha256 {pic['sha256']}>" not in json.dumps(q):
                    why.append("the request has another picture")
            want, got = colours_of(g.board, kind), read(pic["path"], setup["scene"], setup["scene_config"], r["arm"], kind)
            if want != got:
                why.append("read: " + str({p: [want[p], got[p]] for p in want if want[p] != got[p]}))
            if why:
                row["wrong"] += 1
                bad.append({"log": path, "turn": r["turn"], "arm": r["arm"], "why": why})
    return {"boards": out, "pictures": sum(v["pictures"] for v in out.values()), "wrong": len(bad), "bad": bad[:40]}


# ---------------------------------------------------------------------- same
def check_same(folders, work: str) -> dict:
    from PIL import Image

    fast, out, bad = FastPictures(work), {}, []
    pix = lambda p: np.asarray(Image.open(p).convert("RGB")).astype(np.int16)                             # noqa: E731
    for path in logs(folders):
        for setup, g, r in turns(path):
            live = r.get("picture")
            if not live:
                continue
            assert live["way"] == "live", path
            kind = kind_of(setup)
            mine = fast.info[fast(g, r["arm"], kind)]
            a, b = pix(live["path"]), pix(mine["path"])
            d = np.abs(a - b)
            row = out.setdefault(f"{setup['scene']} {kind}", {"pictures": 0, "grey_levels": [], "share_over_30": [], "seen_differs": 0})
            row["pictures"] += 1
            row["grey_levels"].append(float(d.mean()))
            row["share_over_30"].append(float((d.max(-1) > 30).mean()))
            seen = sorted(set(live["seen"]) ^ set(mine["seen"]))
            if seen:
                row["seen_differs"] += 1
            if seen or d.mean() > 3:
                bad.append({"log": path, "turn": r["turn"], "arm": r["arm"], "seen_differs": seen, "grey_levels": round(float(d.mean()), 2),
                            "live": live["path"], "fast": mine["path"]})
    for row in out.values():
        g, s = row.pop("grey_levels"), row.pop("share_over_30")
        row.update(grey_mean=round(float(np.mean(g)), 3), grey_max=round(max(g), 3), pct_pixels_over_30=round(100 * float(np.mean(s)), 3))
    return {"boards": out, "bad": bad[:40], "n_bad": len(bad)}


# ---------------------------------------------------------------------- live
def check_live(folders) -> dict:
    out, bad = {}, []
    for path in logs(folders):
        recs = read_log(path)
        setup, end = recs[0], recs[-1]
        assert setup["backend"] != "text", path
        row = out.setdefault(f"{setup['scene']} {kind_of(setup)}", {
            "games": 0, "finished": 0, "turns": 0, "moves": 0, "moves_done": 0, "tried_twice": 0, "refused": 0, "table_differs": 0,
            "touches_moving": 0, "touches_looking": 0, "touched": {}, "look_arm_s": [], "look_wall_s": [], "move_arm_s": [],
            "game_wall_s": []})
        row["games"] += 1
        row["finished"] += end.get("status") == "done"
        row["game_wall_s"].append(end.get("wall_s") or 0)
        if end.get("status") != "done" or not (end.get("table") or {}).get("agrees"):
            bad.append({"log": path, "status": end.get("status"), "table": end.get("table"),
                        "why": [r.get("why") for r in recs if r["type"] == "stopped"]})
        for r in recs:
            if r["type"] != "turn":
                continue
            row["turns"] += 1
            row["refused"] += sum(a.get("engine") != "ok" for a in r["attempts"])
            pic, sim = r.get("picture") or {}, r.get("sim")
            if pic:
                row["look_arm_s"].append(pic["look_s"])
                row["look_wall_s"].append(pic["wall_s"])
            touched = [("looking", x) for x in pic.get("touches") or []]
            if sim:
                row["moves"] += 1
                row["moves_done"] += bool(sim["ok"])
                row["tried_twice"] += len(sim["tries"]) > 1
                row["table_differs"] += not sim["agrees"]
                row["move_arm_s"].append(sum(t["sim_s"] or 0 for t in sim["tries"]))
                touched += [("moving", x) for t in sim["tries"] for x in t.get("touches") or []]
                if not (sim["ok"] and sim["agrees"]):
                    bad.append({"log": path, "turn": r["turn"], "asked": sim["asked"], "reason": sim["reason"],
                                "differences": sim["differences"]})
            for when in ("looking", "moving"):
                row[f"touches_{when}"] += any(w == when for w, _ in touched)       # turns with at least one
            for _, x in touched:
                row["touched"][x] = row["touched"].get(x, 0) + 1
    for row in out.values():
        for k in ("look_arm_s", "look_wall_s", "move_arm_s", "game_wall_s"):
            v = [float(x) for x in row.pop(k)]
            row[k] = {"mean": round(sum(v) / len(v), 1), "max": round(max(v), 1)} if v else None
    return {"boards": out, "bad": bad[:40], "n_bad": len(bad)}


# ---------------------------------------------------------------------- leaks
def texts(request: dict, own_file: str | None) -> list[str]:
    """Every word of a request (its pictures' bytes are only a path and a fingerprint in the log)."""
    out = [request["system"], json.dumps(request["tools"])]
    for m in request["messages"]:
        for b in m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]:
            if b["type"] in ("text", "tool_result"):
                out.append(b.get("text") or b.get("content"))
    return out + ([os.path.basename(own_file)] if own_file else [])


def check_leaks(folders) -> dict:
    out, bad = {}, []
    for path in logs(folders):
        for setup, _, r in turns(path):
            kind = kind_of(setup)
            row = out.setdefault(f"{setup['scene']} {kind}", {"messages": 0, "refusals": 0, "with_a_shared_name": 0})
            for k, q in enumerate(sent(r)):
                said = texts(q, (r.get("picture") or {}).get("path"))
                found = sorted({x for s in said for x in seats.shared_names(s) + re.findall(r"(?:arm|player)_?\d", s)})
                row["messages"] += 1
                row["refusals"] += any(b.get("type") == "tool_result" for m in q["messages"] if isinstance(m["content"], list)
                                       for b in m["content"])
                row["with_a_shared_name"] += bool(found)
                if found and kind.startswith("own"):
                    bad.append({"log": path, "turn": r["turn"], "attempt": k, "found": found})
    return {"boards": out, "own_views_with_a_shared_name": len(bad), "bad": bad[:40]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("read", "same", "live", "leaks"))
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--work", default=None, help="same: a folder for the fast way's pictures")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.what == "same" and not a.work:
        ap.error("same needs --work")
    res = check_same(a.folders, a.work) if a.what == "same" else {"read": check_read, "live": check_live, "leaks": check_leaks}[a.what](a.folders)
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
