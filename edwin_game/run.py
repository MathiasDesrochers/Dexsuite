"""Run games: a config names the game, its settings, the agents (kind and model per arm) and the conditions.

    python -m edwin_game.run --config edwin_game/configs/team_build_scripted.yaml --games 100 --seed 0 \
        --backend text --out ~/edwin-coord/runs/agents --budget-usd 0 --concurrency 8

Every condition plays the same seeds (the same setups), so conditions compare game by game. Each game writes one
JSONL log (setup, every turn, outcome); the run writes ``summary.json`` / ``summary.md`` and the measure.
Text games run concurrently (``--concurrency``); ``--backend sim`` also plays each accepted move on the sim arms,
one game after another in this process. Paid agents need ``--budget-usd``: the run stops cleanly (no new game; a
game cut by the budget is logged as stopped) when the next call could pass it, or pass ``--ledger-cap-usd`` on the
ledger's total.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import statistics
import threading
import time

from edwin_game import measure as M
from edwin_game import players
from edwin_game.agents import make_agent
from edwin_game.agents.claude import FatalAPIError
from edwin_game.games import deep_merge, make_game
from edwin_game.games.base import Move
from edwin_game.board import natural
from edwin_game.pictures import Album, FastPictures, PictureError, fingerprint, in_order, wait_for
from edwin_game.spend import LEDGER, BudgetExceeded, Spender, key_file_exists, ledger_total, make_client
from edwin_game.views import build_view, is_own, real_move, refusal_for

PAID_KINDS = {"claude"}
BACKENDS = ("text", "sim", "real")  # who makes the moves: nobody (the game in text), the sim's arms, the real ones (``open_table``)


def load_config(path: str) -> dict:
    text = open(path).read()
    if path.endswith((".yaml", ".yml")):
        import yaml

        cfg = yaml.safe_load(text)
    else:
        cfg = json.loads(text)
    cfg.setdefault("settings", {})
    cfg.setdefault("view", {})
    cfg.setdefault("conditions", {"default": {}})
    cfg["agents"] = {int(k): v for k, v in cfg["agents"].items()}
    for c in cfg["conditions"].values():
        if c and "agents" in c:
            c["agents"] = {int(k): v for k, v in c["agents"].items()}
    return swap_seats(cfg) if cfg.get("swap_seats") else cfg


def swap_seats(cfg: dict) -> dict:
    """``swap_seats: true``: each condition is also played as ``<name>_swapped``, on the same boards, with the agents of
    each team changing seats. A condition whose teams hold the same agent in every seat is played once: swapping would
    change nothing."""
    out = {}
    for name, c in cfg["conditions"].items():
        out[name] = c
        full = condition(cfg, name)
        agents = dict(full["agents"])
        for arms in make_game(cfg["game"], full["settings"], 0).teams.values():
            agents.update({a: full["agents"].get(b) for a, b in zip(arms, reversed(arms)) if b in full["agents"]})
        if agents != full["agents"]:
            out[name] = {**(c or {}), "pair": name}
            out[name + "_swapped"] = {**(c or {}), "pair": name, "seats": agents}
    return {**cfg, "conditions": out}


def condition(cfg: dict, name: str) -> dict:
    c = cfg["conditions"][name] or {}
    agents = c.get("seats") or {a: deep_merge(cfg["agents"].get(a, {}), c.get("agents", {}).get(a)) for a in
                                set(cfg["agents"]) | set(c.get("agents", {}))}
    return {"name": name, "settings": deep_merge(cfg["settings"], c.get("settings")),
            "view": deep_merge(cfg["view"], c.get("view")), "agents": agents,
            "live": deep_merge(cfg.get("live", {}), c.get("live")),
            "retries": int(c.get("retries", cfg.get("retries", 1))),
            **({"pair": c["pair"], "swapped": "seats" in c} if "pair" in c else {})}


class Ctx:
    def __init__(self, run_id, spender=None, client=None, log_mode="full"):
        self.run_id, self.spender, self.client, self.log_mode = run_id, spender, client, log_mode
        self.fatal = None
        self.lock = threading.Lock()


def open_table(backend: str, game, seed: int, cond: dict, record: str | None = None, pictures: Album | None = None, real=None):
    """The one place that picks who makes the moves. None: nobody, a text game. Else a table with ``sim.SimMirror``'s
    calls: ``differences``, ``play``, ``home``, ``occupancy``, ``close``, and ``picture(game, arm, kind) -> path`` if the
    LLMs decide from pictures (``pictures``: where to keep them). ``real``: f(game, pictures) -> the real arms' table
    (``edwin_real.game.opener``)."""
    if backend == "text":
        return None
    if backend == "sim":
        from edwin_game.sim import VIEW_FOR_SCENE, SimMirror, live_settings

        live = live_settings(cond["live"])
        return SimMirror(game.scene, game.scene_config(), seed, record=record, record_every=int(live["every"]),
                         fps=live["fps"], view=live["view"] or VIEW_FOR_SCENE.get(game.scene, "show"),
                         res=live["res"] if record else None, pictures=pictures, watch_touches=live["watch_touches"])
    if backend == "real":
        game.view_kind = cond.get("view", {}).get("kind", "world_text")
        return real(game, pictures)
    raise ValueError(f"backend {backend}: {' | '.join(BACKENDS)}")


def wants_pictures(cond: dict) -> bool:
    """A picture kind whose pictures have to be taken (``view.picture`` names ones that exist)."""
    return str(cond["view"].get("kind", "world_text")).endswith("picture") and not cond["view"].get("picture")


def _lean_llm(llm):
    if not llm:
        return llm
    return {k: v for k, v in llm.items() if k not in ("request", "response")}


def play_game(cfg: dict, cond: dict, seed: int, ctx: Ctx, path: str, backend: str = "text", record: str | None = None):
    t0 = time.time()
    game = make_game(cfg["game"], cond["settings"], seed)
    game_id = game.tag = f"{cond['name']}/{seed}"
    agents = {}
    for arm in game.active_arms:
        if arm not in cond["agents"]:
            raise ValueError(f"no agent for arm {arm} in condition {cond['name']}")
        agents[arm] = make_agent(cond["agents"][arm], arm, f"{seed}", ctx)
    setup = game.setup_record()
    setup.update(type="setup", run=ctx.run_id, game_id=game_id, condition=cond["name"], view=cond["view"],
                 retries=cond["retries"], agents={a: ag.describe() for a, ag in agents.items()}, backend=backend,
                 **{k: cond[k] for k in ("pair", "swapped") if k in cond})
    sim = None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, "w")

    def w(rec):                     # flushed: a job stopped from outside keeps every turn it played
        f.write(json.dumps(rec, default=str) + "\n")
        f.flush()

    w(setup)
    for ag in agents.values():
        ag.start_game(setup)
    summ = {"condition": cond["name"], "seed": seed, "game_id": game_id, "status": "done", "moves": 0, "passes": 0,
            "attempts": 0, "illegal": 0, "failures": {}, "llm_calls": 0, "llm_moves": 0, "input_tokens": 0,
            "output_tokens": 0, "cost_usd": 0.0, "latencies": [], "sim_fail": 0,
            "choices": [],          # per decision: [arm, the place chosen (None: no answer), the places listed]
            "landed": []}           # per accepted move: [arm, place]
    try:
        show, album = getattr(ctx, "pictures", None), None      # f(game, arm, kind) -> the path of a picture
        if backend != "text":
            from edwin_game.sim import live_settings

            live = live_settings(cond["live"])
            if wants_pictures(cond) and show is None:
                album = Album(getattr(ctx, "picture_dir", None) or os.path.join(os.path.dirname(path), "pictures"))
            sim = open_table(backend, game, seed, cond, record, album, getattr(ctx, "real", None))
            show = show or (sim.picture if album else None)
            table = game.board0.copy()
            diffs = sim.differences(in_order(table))
            if diffs:
                summ["status"] = "stopped: arm"
                w({"type": "stopped", "why": "the table as built differs from the game's", "differences": diffs})
            for k, m in enumerate(game.setup_moves if not diffs else []):
                table.apply(m.piece, m.to)
                r = sim.play(m.arm, m.piece, m.to, in_order(table), retries=live["arm_retries"], key=f"setup:{k}")
                w({"type": "setup_sim", "move": m.call(), "sim": r})
                summ["sim_fail"] += 0 if r["ok"] else 1
                if not r["agrees"]:
                    summ["status"] = "stopped: arm"
                    w({"type": "stopped", "why": "a setup move didn't get there", "differences": r["differences"]})
                    break
        while summ["status"] == "done" and not game.over():
            if ctx.fatal:
                summ["status"] = "stopped: fatal"
                break
            arm = game.to_move()
            kind = cond["view"].get("kind", "world_text")
            picture = None
            if show and kind.endswith("picture"):       # taken now: after the last move, for this turn and this arm
                try:
                    picture = show(game, arm, kind) if game.legal_moves(arm) else "none taken: the arm has no move"
                except PictureError as e:
                    summ["status"] = "stopped: arm" if sim is not None else "stopped: picture"
                    w({"type": "stopped", "why": str(e), "arm": arm, "turn": game.turn,
                       "differences": getattr(e, "differences", {})})
                    break
            view = build_view(game, arm, cond["view"], picture=picture)
            own = is_own(view)
            view["_game_id"] = game_id
            listed = view["_meta"]["legal"] if own else [m["to"] for m in view["legal_moves"]]
            rec = {"type": "turn", "turn": game.turn, "arm": arm, "agent": agents[arm].kind,
                   "legal": listed if view["legal"] == "free" else [p for p in listed if p in view["_meta"]["free"]],
                   "hidden_turns": view["_meta"]["hidden_turns"],
                   "attempts": []}
            if players.shared(game.settings):   # ``arm`` is the player: here, the arm that moves for it and the way it looks
                rec.update(robot_arm=game.arm_of(arm), look=players.look_of(arm, game.settings))
                if players.eye_of(arm, game.settings):          # one arm looks and another moves: said on its every turn, for people
                    rec.update(looks_through=players.eye_of(arm, game.settings), who=players.who_does_what(arm, game.settings))
            if view["legal"] != "free":         # the list as the agent got it, the taken places in it
                rec["listed"] = listed
            if view["picture"] and os.path.isfile(view["picture"]):
                rec["picture"] = dict(getattr(album or show, "info", {}).get(picture)
                                      or {"path": view["picture"], "sha256": fingerprint(view["picture"])})
            if ctx.log_mode == "full":
                rec["view"] = {k: v for k, v in view.items() if k != "_game_id"}
            blind = view["blind"]
            # blind, the listed places never run out: an arm with no real move left is passed without a call
            if not view["legal_moves"] or ((blind or view["legal"] == "all") and not game.legal_moves(arm)):
                game.pass_turn(arm, "no legal move")
                rec.update(result="passed", why="no legal move", decision=None)
                summ["passes"] += 1
                w(rec)
                continue
            agent = agents[arm]
            act = agent.act(view)
            reason, piece, to = "", None, None
            for k in range(cond["retries"] + 1):
                piece, to, unknown = act.piece, act.to, ""
                if act.piece is not None:
                    piece, to, unknown = real_move(game, view, act.piece, act.to)
                if blind and piece is not None:
                    piece = game.supply(arm)[0]     # "next": whatever it is called, the arm's next piece
                reason = act.failure if act.piece is None else unknown or game.check(arm, piece, to)
                att = {"action": act.record(), "engine": reason or "ok"}
                if own and act.piece is not None:   # the action is in the arm's own words: the real names beside it
                    att["real"] = {"piece": piece, "to": to}
                if act.llm:
                    att["llm"] = act.llm if ctx.log_mode == "full" else _lean_llm(act.llm)
                    summ["llm_calls"] += 1 if "usage" in act.llm else 0
                    u = act.llm.get("usage") or {}
                    summ["input_tokens"] += int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0) \
                        + int(u.get("cache_creation_input_tokens") or 0)
                    summ["output_tokens"] += int(u.get("output_tokens") or 0)
                    summ["cost_usd"] += float(act.llm.get("cost_usd") or 0.0)
                    if act.llm.get("latency_s") is not None:
                        summ["latencies"].append(act.llm["latency_s"])
                rec["attempts"].append(att)
                summ["attempts"] += 1
                if act.piece is None:
                    key = act.failure.split(":")[0]
                    summ["failures"][key] = summ["failures"].get(key, 0) + 1
                elif reason:
                    summ["illegal"] += 1
                if not reason or k == cond["retries"] or act.final:
                    break
                told = reason if act.piece is None or unknown else refusal_for(game, view, reason, piece, to)
                if blind and act.piece is not None:     # the sim's refusal text would say where a piece is
                    if blind["refusal"] == "lose":
                        break
                    told = blind["refused_text"]
                act = agent.retry(view, act, told)
            first = rec["attempts"][0]["action"]
            answered, words = first["piece"] is not None, first["to"]
            if own and answered:
                first = rec["attempts"][0]["real"]
            rec["decision"] = {"piece": first["piece"], "to": first["to"]} if answered else None
            summ["choices"].append([arm, (first["to"] or words) if answered else None, listed])
            if not reason:
                mv = Move(arm, piece, to)
                if sim is not None:
                    after = game.board.copy()
                    after.apply(piece, to)
                    broken = live["fail_move"] or {}
                    r = sim.play(arm, piece, to, in_order(after), retries=live["arm_retries"],
                                 fail_tries=int(broken.get("tries", 0)) if broken.get("at") == game.turn else 0,
                                 key=f"turn:{game.turn}")
                    rec["sim"] = r
                    summ["sim_fail"] += 0 if r["ok"] else 1
                    if not r["agrees"]:              # the move is not made in the game: stop, say where things are
                        summ["status"] = "stopped: arm"
                        rec.update(result="arm_failed", move=mv.call())
                        w(rec)
                        w({"type": "stopped", "why": f"arm {arm} didn't get {piece} to {to}: {r['reason']}",
                           "asked": r["asked"], "ended": r["ended"], "pos": r["pos"], "differences": r["differences"]})
                        break
                summ["landed"].append([arm, to])
                game.play(mv)
                rec.update(result="moved", move=mv.call())
                summ["moves"] += 1
                summ["llm_moves"] += 1 if agent.kind in PAID_KINDS else 0
            else:
                game.pass_turn(arm, reason)
                rec.update(result="passed", why=reason)
                summ["passes"] += 1
            w(rec)
    except BudgetExceeded as e:
        summ["status"] = "stopped: budget"
        w({"type": "stopped", "why": str(e)})
    except FatalAPIError as e:
        summ["status"] = "stopped: fatal"
        with ctx.lock:
            ctx.fatal = str(e)
        w({"type": "stopped", "why": str(e)})
    except BaseException:
        if sim is not None:
            sim.close()        # the clip still plays up to the crash
        raise
    out = {"type": "outcome", "status": summ["status"], "turns": game.turn, "final_on": game.board.on,
           "final_columns": game.board.cols, "board_text": game.render(game.board)}
    if summ["status"] == "done":
        out["outcome"] = game.outcome()
        summ["outcome"] = out["outcome"]
    if sim is not None:
        diffs = sim.differences(in_order(game.board))
        out["table"] = {"agrees": not diffs, "differences": diffs, "arms_home": sim.home()}
        out["sim_occupancy"] = sim.occupancy()
        sim.close()
    summ["wall_s"] = round(time.time() - t0, 3)
    out["wall_s"] = summ["wall_s"]
    w(out)
    f.close()
    if sim is not None and record:
        try:
            from edwin_game import clip

            clip.compose(path, record, record[: -len("_raw.mp4")] + ".mp4")
        except Exception as e:               # the game and the raw clip are kept either way
            print(f"captions failed for {record}: {type(e).__name__}: {e}", flush=True)
    return summ


# ---------------------------------------------------------------------- summaries
def _pct(x, n):
    return round(100.0 * x / n, 1) if n else None


def where_pieces_went(games: list[dict]) -> dict:
    """A plain count of the places chosen (each turn's first answer) and of where pieces landed, next to an even
    spread: what picking evenly among the places listed would have given."""
    def count(rows, landed):
        chosen, even, got = {}, {}, {}
        answered = 0
        for _, to, listed in rows:
            if to is None:
                continue
            answered += 1
            chosen[to] = chosen.get(to, 0) + 1
            for p in listed:
                even[p] = even.get(p, 0.0) + 1.0 / len(listed)
        for _, to in landed:
            got[to] = got.get(to, 0) + 1
        return {"decisions": answered, "no_answer": len(rows) - answered,
                "places": {p: {"chosen": chosen.get(p, 0), "even": round(even.get(p, 0.0), 1), "landed": got.get(p, 0)}
                           for p in sorted(set(chosen) | set(even) | set(got), key=natural)}}

    rows = [c for g in games for c in g["choices"]]
    landed = [x for g in games for x in g["landed"]]
    out = count(rows, landed)
    out["by_arm"] = {a: count([c for c in rows if c[0] == a], [x for x in landed if x[0] == a])["places"]
                     for a in sorted({c[0] for c in rows})}
    return out


def summarize(game_name: str, games: list[dict]) -> dict:
    out = {}
    for cname in sorted({g["condition"] for g in games}):
        gs = [g for g in games if g["condition"] == cname]
        done = [g for g in gs if g["status"] == "done"]
        s = {"games": len(gs), "done": len(done),
             "stopped": {st: sum(1 for g in gs if g["status"] == st) for st in {g["status"] for g in gs} if st != "done"}}
        oc = [g["outcome"] for g in done]
        if game_name == "team_build" and oc:
            s.update(exact_pct=_pct(sum(o["exact"] for o in oc), len(oc)), mixed_pct=_pct(sum(o["mixed"] for o in oc), len(oc)),
                     mean_score=round(statistics.mean(o["score"] for o in oc), 3),
                     mean_off_plan=round(statistics.mean(o["off_plan"] for o in oc), 3))
        elif oc:
            s.update(wins={t: sum(1 for o in oc if o["winner"] == t) for t in sorted({o["winner"] for o in oc if o["winner"]})},
                     draws=sum(1 for o in oc if o["draw"]), mean_turns=round(statistics.mean(o["turns"] for o in oc), 2))
        att = sum(g["attempts"] for g in gs)
        fails = {}
        for g in gs:
            for k, v in g["failures"].items():
                fails[k] = fails.get(k, 0) + v
        s.update(moves=sum(g["moves"] for g in gs), passes=sum(g["passes"] for g in gs), attempts=att,
                 illegal_attempts=sum(g["illegal"] for g in gs), illegal_pct=_pct(sum(g["illegal"] for g in gs), att),
                 failures=fails, sim_failures=sum(g["sim_fail"] for g in gs))
        calls = sum(g["llm_calls"] for g in gs)
        if calls:
            lat = sorted(x for g in gs for x in g["latencies"])
            cost = sum(g["cost_usd"] for g in gs)
            lm = sum(g["llm_moves"] for g in gs)
            s.update(llm_calls=calls, llm_moves=lm, input_tokens=sum(g["input_tokens"] for g in gs),
                     output_tokens=sum(g["output_tokens"] for g in gs), cost_usd=round(cost, 6),
                     usd_per_call=round(cost / calls, 6), usd_per_llm_move=round(cost / lm, 6) if lm else None,
                     usd_per_game=round(cost / len(gs), 6),
                     tokens_per_call={"input": round(sum(g["input_tokens"] for g in gs) / calls, 1),
                                      "output": round(sum(g["output_tokens"] for g in gs) / calls, 1)},
                     latency_s={"mean": round(statistics.mean(lat), 2), "median": round(statistics.median(lat), 2),
                                "p90": round(lat[int(0.9 * (len(lat) - 1))], 2), "max": round(lat[-1], 2)})
        s["wall_s_per_game"] = round(statistics.mean(g["wall_s"] for g in gs), 4) if gs else None
        s["where"] = where_pieces_went(gs)
        out[cname] = s
    return out


def where_table(name: str, where: dict) -> list[str]:
    places = where["places"]
    out = [f"`{name}`: {where['decisions']} choices, {where['no_answer']} turns with no answer.", "",
           "| | " + " | ".join(places) + " |", "|---|" + "---|" * len(places)]
    for label, key in (("chosen", "chosen"), ("even spread", "even"), ("landed", "landed")):
        out.append(f"| {label} | " + " | ".join(str(v[key]) for v in places.values()) + " |")
    return out + [""]


def write_md(path, run):
    lines = [f"# Run {run['run_id']}", "", f"- config: `{run['config_path']}` (game `{run['game']}`)",
             (f"- seeds {run['seeds'][0]}..{run['seeds'][-1]} ({len(run['seeds'])} per condition)" if run["seeds"] else
              "- no games: the reading check alone") + f", backend {run['backend']}, "
             f"concurrency {run['concurrency']}", f"- wall time {run['wall_s']} s",
             f"- {'DRY RUN, nothing sent or paid; it would cost' if run.get('dry_run') else 'spend this run'} ${run['spend']['run_usd']:.4f} (budget ${run['spend']['budget_usd']}), "
             f"ledger ${run['spend']['ledger_after_usd']:.4f} (cap ${run['spend']['ledger_cap_usd']})", "",
             "## Where the pieces went", ""]
    if run.get("who_does_what"):
        lines[-2:-2] = [*(f"**{w[0].upper()}{w[1:]}.**" for w in run["who_does_what"]), ""]
    for name, c in run["conditions"].items():
        lines += where_table(name, c["where"])
    if run.get("read_check"):
        from edwin_game.readcheck import table

        lines += ["## Can each model read its board?", "", *table(run["read_check"]), ""]
    lines += ["## Per condition", "", "```json",
             json.dumps({n: {k: v for k, v in c.items() if k != "where"} for n, c in run["conditions"].items()},
                        indent=1), "```", "", "## Measure", "",
             "```json", json.dumps(run["measure"], indent=1), "```"]
    open(path, "w").write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--games", type=int, default=10, help="games per condition")
    ap.add_argument("--seed", type=int, default=0, help="first seed; seeds S..S+N-1 in every condition")
    ap.add_argument("--backend", choices=BACKENDS, default="text",
                    help="real: the real arms' own code, on pretend arms unless --real-arms (edwin_real/game.py)")
    ap.add_argument("--real-arms", action="store_true", help="real backend: the four real Gen3 lite of this PC. Needs --go")
    ap.add_argument("--go", action="store_true", help="real backend: somebody is next to the arms and said go")
    ap.add_argument("--cameras", nargs="?", const="yes", default=None, metavar="http://...",
                    help="real backend: the cameras are on the arms and over the table, also when no agent asks for a picture; "
                         "with an address: ask the cameras' program there")
    ap.add_argument("--seats", metavar="4,2,3", help="real backend, a table with three arms (arms: 3): the real arms that are the table's arm 1, "
                                                     "its shared arm 2 and its arm 3, in that order (edwin_real/tables.py)")
    ap.add_argument("--film", action="store_true", help="real backend: every camera films the run, into <run>/film")
    ap.add_argument("--arm-speed", type=float, default=1.0, help="real backend: how fast the arms go, 1 (slow) to 4 (right under "
                                                                 "what they accept)")
    ap.add_argument("--out", default=os.path.expanduser("~/edwin-coord/runs/agents"))
    ap.add_argument("--budget-usd", type=float, default=0.0)
    ap.add_argument("--ledger-cap-usd", type=float, default=5.0, help="cap on the ledger's total (S2: $5)")
    ap.add_argument("--ledger", default=LEDGER)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--conditions", default=None, help="comma-separated subset")
    ap.add_argument("--log", choices=("full", "lean"), default="full",
                    help="lean: no views, prompts or responses in the logs (usage and cost kept)")
    ap.add_argument("--record-dir", default=None,
                    help="sim backend: per game here, <name>_raw.mp4 (the arms) and <name>.mp4 (with captions)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="everything up to the call: a stand-in answers inside this process, nothing is sent or paid, no "
                         "key is needed, and the summary's dollars and tokens are what the run would cost (dryrun.py)")
    ap.add_argument("--dry-answers", default="", help="with --dry-run: what the first calls get, e.g. ok,taken,ok,silent,garbled,"
                                                      "empty,cut,timeout (dryrun.ODD); use --concurrency 1")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    names = a.conditions.split(",") if a.conditions else list(cfg["conditions"])
    conds = {n: condition(cfg, n) for n in names}
    if a.seats:
        from edwin_real.tables import BadSeats, parse

        try:
            seats = parse(a.seats)
        except BadSeats as e:
            raise SystemExit(str(e)) from None
        for c in conds.values():
            c["settings"] = {**c["settings"], "seats": seats}
    paid = any(spec.get("kind") in PAID_KINDS for c in conds.values() for spec in c["agents"].values())
    run_id = a.run_id or f"{cfg.get('name', cfg['game'])}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = os.path.join(os.path.expanduser(a.out), run_id)
    os.makedirs(out_dir, exist_ok=True)
    spender, client = None, None
    if a.dry_run:
        from edwin_game.dryrun import make_client as pretend

        a.ledger = os.path.join(out_dir, "dry_ledger.jsonl")            # never the real one
        spender, client = Spender(run_id, a.budget_usd or 1e6, 1e6, a.ledger), pretend(answers=[x for x in a.dry_answers.split(",") if x])
    elif paid:
        if a.budget_usd <= 0:
            raise SystemExit("this config has paid agents: give --budget-usd")
        if not key_file_exists():
            raise SystemExit("no API key file (~/edwin-coord/secrets/anthropic.env): no paid call made")
        spender = Spender(run_id, a.budget_usd, a.ledger_cap_usd, a.ledger)
        client = make_client()
    ctx = Ctx(run_id, spender, client, a.log)
    ctx.picture_dir = os.path.join(out_dir, "pictures")
    camera = None
    if a.backend == "real":
        from edwin_real.game import opener

        ctx.real = opener(a.real_arms, a.go, out_dir, a.cameras or "", a.film, a.arm_speed)
    if any(wants_pictures(c) for c in conds.values()):
        if a.backend == "text":
            camera = ctx.pictures = FastPictures(ctx.picture_dir)
        elif cfg.get("read_check"):
            raise SystemExit("read_check with pictures: run it with --backend text (--games 0 for the check alone)")
    json.dump({"config_path": a.config, "config": cfg, "args": vars(a)}, open(os.path.join(out_dir, "config.json"), "w"),
              indent=1, default=str)
    seeds = list(range(a.seed, a.seed + a.games))
    jobs = [(conds[n], s) for s in seeds for n in names]       # seed-major: a budget stop leaves whole seeds
    t0 = time.time()
    results = []
    read = None
    if cfg.get("read_check"):               # before any game: can each model read its board?
        from edwin_game import readcheck

        read = readcheck.run(cfg["game"], conds, cfg["read_check"], ctx, os.path.join(out_dir, "read_check.jsonl"), a.seed)

    def job(cond, seed):
        path = os.path.join(out_dir, "games", cond["name"], f"{seed:06d}.jsonl")
        rec = None
        if a.backend == "sim" and a.record_dir:
            rec = os.path.join(os.path.expanduser(a.record_dir), f"{run_id}_{cond['name']}_{seed}_raw.mp4")
        return play_game(cfg, cond, seed, ctx, path, a.backend, rec)

    def stop_now():
        return ctx.fatal or (spender is not None and spender.stopped)

    if a.backend != "text" or a.concurrency <= 1:
        for cond, seed in jobs:
            if stop_now():
                break
            results.append(job(cond, seed))
    else:
        with cf.ThreadPoolExecutor(a.concurrency) as ex:
            pending, it = set(), iter(jobs)
            try:
                while True:
                    while len(pending) < a.concurrency and not stop_now():
                        nxt = next(it, None)
                        if nxt is None:
                            break
                        pending.add(ex.submit(job, *nxt))
                    if not pending:
                        break
                    done, pending = wait_for(pending, camera)
                    for d in done:
                        results.append(d.result())
            finally:
                if camera is not None:          # a game still waiting for a picture would keep the run from ending
                    camera.stop()
    wall = round(time.time() - t0, 2)
    started = {(r["condition"], r["seed"]) for r in results}
    not_started = [f"{c['name']}/{s}" for c, s in jobs if (c["name"], s) not in started]
    meas = M.measure_dir(os.path.join(out_dir, "games"), cfg.get("contrasts", []))
    run = {"run_id": run_id, "config_path": a.config, "game": cfg["game"], "seeds": seeds, "backend": a.backend,
           "concurrency": a.concurrency, "wall_s": wall, "games_played": len(results), "not_started": not_started,
           "fatal": ctx.fatal, "conditions": summarize(cfg["game"], results), "measure": meas,
           **({"who_does_what": said} if (said := players.all_who(condition(cfg, n)["settings"] for n in cfg["conditions"])) else {}),
           **({"read_check": read} if read is not None else {}),
           **({"dry_run": "nothing was sent or paid: the dollars and tokens are estimates (dryrun.py)"} if a.dry_run else {}),
           **({"pictures": {"taken": len(camera.seconds), "tables_built": camera.builds,
                            "s_each": round(statistics.mean(camera.seconds), 3)}} if camera and camera.seconds else {}),
           "spend": {"run_usd": round(spender.spent, 6) if spender else 0.0, "calls": spender.calls if spender else 0,
                     "budget_usd": a.budget_usd, "ledger_cap_usd": a.ledger_cap_usd,
                     "ledger_after_usd": round(ledger_total(a.ledger), 6),
                     "budget_stop": bool(spender and spender.stopped)}}
    json.dump(run, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=str)
    write_md(os.path.join(out_dir, "summary.md"), run)
    print(json.dumps({"run_id": run_id, "out": out_dir, "games": len(results), "wall_s": wall,
                      "not_started": len(not_started), "fatal": ctx.fatal,
                      ("would_cost_usd" if a.dry_run else "spend_usd"): run["spend"]["run_usd"]}))
    return run


if __name__ == "__main__":
    main()
