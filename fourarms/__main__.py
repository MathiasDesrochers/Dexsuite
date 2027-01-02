"""python -m fourarms <command>: play, panel, results, show, screen, film, replay, models, stand-in. ``<command> --help`` says more."""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields

from fourarms.settings import CHOICES, HELP, OUTSIDE, Settings


def settings_parser(p: argparse.ArgumentParser) -> None:
    for f in fields(Settings):
        if f.name == "game":
            continue
        kind = {"int": int, "float": float}.get(f.type, str)
        p.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=kind, default=f.default, choices=CHOICES.get(f.name), help=f"{HELP[f.name]} (default: {f.default or 'none'})",
                       metavar=f.name.upper() if f.name not in CHOICES else None)


def from_outside(s: Settings, args) -> list[dict]:
    """A run with players from outside: their way in is open for as long as it lasts."""
    import signal

    from fourarms.play import run
    from fourarms.receiver import Receiver, kept_ticket

    with Receiver(args.port, args.listen) as r, kept_ticket(r) as path:
        print(f"Players come in at {r.address}. Their ticket is in {path}", flush=True)
        was = signal.signal(signal.SIGINT, lambda *_: (signal.signal(signal.SIGINT, was), r.stop("Ctrl+C")))       # once: the game stops and is kept. Twice: everything stops
        try:
            return run(s, args.out, say=lambda x: print(x, flush=True), receiver=r)
        finally:
            signal.signal(signal.SIGINT, was)


def play(args) -> int:
    import glob
    import os
    import shutil

    from fourarms.play import run

    s = Settings(**{f.name: getattr(args, f.name) for f in fields(Settings)})
    if not args.out:                                         # no name given: the last such run goes
        args.out = "runs/dry" if args.dry_run else "runs/latest"
        for k in ("games", "pictures"):
            shutil.rmtree(os.path.join(args.out, k), ignore_errors=True)
        for k in glob.glob(os.path.join(args.out, "show-*.html")):
            os.remove(k)
    done = from_outside(s, args) if OUTSIDE in s.members and not args.dry_run else run(s, args.out, dry=args.dry_run)
    if args.dry_run:
        from fourarms.llm import dry_report

        dry_report(s, args.out)
    else:
        print(f"The games are in {args.out}")
    return 0 if len(done) == s.games else 1


def replay(args) -> int:
    from fourarms.log import games
    from fourarms.replay import check

    wrong = 0
    paths = games(args.runs)
    for p in paths:
        if bad := check(p):
            wrong += 1
            print(f"{p}: " + "; ".join(bad[:3]))
    print(f"{len(paths) - wrong} of {len(paths)} games play again to the same end")
    return 1 if wrong else 0


def results(args) -> int:
    from fourarms.results import results as tables

    return 0 if any(tables(args.runs, args.csv).values()) else 1


def show(args) -> int:
    import pathlib
    import webbrowser

    from fourarms.screen import show as page

    path = page(args.run, f"{args.game:04d}", args.turn)
    print(f"Turn by turn, all that each LLM got: {path}")
    if args.open:
        webbrowser.open(pathlib.Path(path).absolute().as_uri())
    return 0


def screen(args) -> int:
    from fourarms.screen import serve

    try:
        serve(args.run, args.port).serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def panel(args) -> int:
    import signal
    import webbrowser

    from fourarms.panel import Panel, serve

    signal.signal(signal.SIGTERM, signal.default_int_handler)            # ended from outside: as Ctrl+C, so that no arm goes on
    with Panel(args.out, args.models, args.players, args.listen, args.go, args.speed) as p:
        server = serve(p, args.port)
        url = f"http://127.0.0.1:{server.server_address[1]}/#{p.key}"
        print(f"The panel: {url}\n(only with the part behind the #: it's the key)\nPlayers come in at {p.receiver.address}. Ctrl+C closes both", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Closing: what moves is stopped", flush=True)
        server.server_close()
    return 0


def film(args) -> int:
    import os

    from fourarms.film import film as make

    path, _ = make(os.path.join(args.run, "games", f"{args.game:04d}.jsonl"), args.out or os.path.join(args.run, f"film-{args.game:04d}"), args.speed, args.turns)
    print(f"The film: {path}")
    return 0


def models(args) -> int:
    import os
    import shutil

    from fourarms import llm

    if args.new:
        if os.path.exists(args.file):
            raise SystemExit(f"{args.file} is there already")
        shutil.copyfile(llm.EXAMPLES, args.file)
        print(f"{args.file} is written, with examples. Put your own models in it")
        return 0
    found = llm.models(args.file)
    if not found:
        raise SystemExit(f"{args.file} has no model: python -m fourarms models --new")
    for m in found.values():
        key = "no key" if not m.key else f"key in {m.key}, " + ("set" if os.environ.get(m.key) else "NOT SET")
        price = "free" if m.is_free else f"${m.price[0]:g} in, ${m.price[1]:g} out a million tokens"
        print(f"{m.id}: {m.called}. {m.name} at {m.address} ({m.server}), {key}, {price}, gets {m.see}{'s' if m.see == 'picture' else ''}, at most {m.limit} tokens"
              + (f", sent too: {m.extra}" if m.extra else ""))
    if args.ask:
        from fourarms.play import Stop

        m = llm.model(args.ask, args.file)
        if not m.is_free:
            print(f"One call, ${m.cost(200, m.limit):.4f} at most")
        try:
            raw, _ = llm.send(m, llm.request(m, [{"role": "system", "text": "Answer in one word."}, {"role": "user", "text": "What colour is a ripe banana?"}]), 120)
            got = llm.understand(m, raw)
        except (llm.Busy, Stop) as e:
            print(f"It doesn't work yet. {e}")
            return 1
        print(f"It works: {got['model']} answered, {got['in']} tokens in, {got['out']} out")
    return 0


def stand_in(args) -> int:
    from fourarms.standin import serve

    serve(args.port, args.slow)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fourarms", description="Four robot arms, two games without a word. See README.md.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play", help="play games")
    p.add_argument("game", choices=CHOICES["game"])
    settings_parser(p)
    p.add_argument("--out", default="", help="the folder for the games (default: runs/latest, which the next run without a name takes over)")
    p.add_argument("--dry-run", action="store_true", help="call nobody: say what the run would send and cost")
    p.add_argument("--port", type=int, default=8070, help="with players from outside: where they come in (default: 8070)")
    p.add_argument("--listen", default="127.0.0.1", metavar="ADDRESS", help="the same: another address of this computer, for a player on the same private network "
                   "(default: 127.0.0.1, this computer and its tunnels)")
    p.set_defaults(do=play)
    p = sub.add_parser("results", help="the table of numbers of one run or of many")
    p.add_argument("runs", nargs="+", help="folders with runs in them")
    p.add_argument("--csv", default="", metavar="FILE", help="write one line a game there too")
    p.set_defaults(do=results)
    p = sub.add_parser("show", help="a page with exactly what each LLM got and answered, turn by turn")
    p.add_argument("run", help="a run's folder")
    p.add_argument("--game", type=int, default=0)
    p.add_argument("--turn", type=int, default=1)
    p.add_argument("--open", action="store_true", help="open it in the browser")
    p.set_defaults(do=show)
    p = sub.add_parser("screen", help="the page people watch beside the table, for the sim and the real arms")
    p.add_argument("run", help="the run's folder, also while it plays")
    p.add_argument("--port", type=int, default=8060)
    p.set_defaults(do=screen)
    p = sub.add_parser("panel", help="the control panel: a page to choose the table, the game and who plays, to start, pause and stop, and to let players from outside in")
    p.add_argument("--port", type=int, default=8061, help="the page's own (default: 8061). It's for this computer alone")
    p.add_argument("--players", type=int, default=8070, metavar="PORT", help="where players from outside come in (default: 8070)")
    p.add_argument("--listen", default="127.0.0.1", metavar="ADDRESS", help="for the players, not for the page: another address of this computer, on a private network (default: 127.0.0.1)")
    p.add_argument("--models", default="models.ini", help="the file that says what each model is")
    p.add_argument("--out", default="runs/panel", help="the folder for the games")
    p.add_argument("--open", action="store_true", help="open it in the browser")
    p.add_argument("--go", action="store_true", help="the real table is the real arms. Without it: pretend arms and cameras, the same code")
    p.add_argument("--speed", type=float, default=3.0, help="how fast the real table's arms go: 1, slow, to 4 (default: 3)")
    p.set_defaults(do=panel)
    p = sub.add_parser("replay", help="play logged games again from their files, and say if they end the same")
    p.add_argument("runs", help="a run's folder, or one game's file")
    p.set_defaults(do=replay)
    p = sub.add_parser("film", help="a film of a logged game with arms that move, and in a corner what the deciding LLM gets")
    p.add_argument("run", help="a run's folder")
    p.add_argument("--game", type=int, default=0)
    p.add_argument("--out", default="", metavar="FILE", help="default: beside the game's log")
    p.add_argument("--speed", type=float, default=8.0, help="times faster than the arms (default: 8)")
    p.add_argument("--turns", type=int, default=0, help="only the first ones (default: all)")
    p.set_defaults(do=film)
    p = sub.add_parser("models", help="list the models file, start one, try a model")
    p.add_argument("--file", default="models.ini")
    p.add_argument("--new", action="store_true", help="write the file, with examples")
    p.add_argument("--ask", metavar="MODEL", help="one short call to this model, to see that the address, the name and the key are right")
    p.set_defaults(do=models)
    p = sub.add_parser("stand-in", help="a server on this computer that answers like an LLM's, with nothing behind it")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--slow", type=float, default=5.0, help="seconds the model 'slow' takes")
    p.set_defaults(do=stand_in)
    args = ap.parse_args(argv)
    return args.do(args)


if __name__ == "__main__":
    sys.exit(main())
