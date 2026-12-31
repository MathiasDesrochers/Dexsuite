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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fourarms", description="Four robot arms, two games without a word. See README.md.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play", help="play games", formatter_class=argparse.ArgumentDefaultsHelpFormatter if False else argparse.HelpFormatter)
    p.add_argument("game", choices=CHOICES["game"])
    settings_parser(p)
    p.add_argument("--out", default="runs/latest", help="the folder for the games (default: runs/latest)")
    p.add_argument("--dry-run", action="store_true", help="call nobody: say what the run would send and cost")
    p.set_defaults(do=play)
    p = sub.add_parser("replay", help="play logged games again from their files, and say if they end the same")
    p.add_argument("runs", help="a run's folder, or one game's file")
    p.set_defaults(do=replay)
    args = ap.parse_args(argv)
    return args.do(args)


if __name__ == "__main__":
    sys.exit(main())
