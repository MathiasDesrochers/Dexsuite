"""python -m fourarms <command>: play, results, show, replay, screen, models, stand-in. ``<command> --help`` says more."""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields

from fourarms.settings import CHOICES, HELP, Settings


def settings_parser(p: argparse.ArgumentParser) -> None:
    for f in fields(Settings):
        if f.name == "game":
            continue
        kind = {"int": int, "float": float}.get(f.type, str)
        p.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=kind, default=f.default, choices=CHOICES.get(f.name), help=f"{HELP[f.name]} (default: {f.default or 'none'})",
                       metavar=f.name.upper() if f.name not in CHOICES else None)


def play(args) -> int:
    from fourarms.play import run

    s = Settings(**{f.name: getattr(args, f.name) for f in fields(Settings)})
    done = run(s, args.out, dry=args.dry_run)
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
    p.add_argument("--out", default="runs/latest", help="the folder for the games (default: runs/latest)")
    p.add_argument("--dry-run", action="store_true", help="call nobody: say what the run would send and cost")
    p.set_defaults(do=play)
    p = sub.add_parser("replay", help="play logged games again from their files, and say if they end the same")
    p.add_argument("runs", help="a run's folder, or one game's file")
    p.set_defaults(do=replay)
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
