"""The table of numbers is the runner's own count (G7), and every game can be played again from its log."""

import csv
import json

import pytest

from fourarms.log import games, read
from fourarms.play import run
from fourarms.replay import check
from fourarms.results import results
from fourarms.settings import Settings

# the paper's list of what a log must hold: {kind of line: its fields}
FIELDS = {"scenario": ("game", "rules", "roles", "order", "seed", "masks", "identification", "artifact"),
          "seat": ("actor", "model", "revision", "runtime", "tools", "prompt", "limits"),
          "turn": ("n", "actor", "options", "visible", "answer", "outcome"),
          "outcome": ("status", "error", "success", "calls", "tokens_in", "tokens_out", "usd", "seconds", "evaluator")}


def test_results_are_the_runners_own_count(tmp_path):
    outs, teams, n = {}, ("follower", "random", "follower,follower,follower,stubborn"), 0
    for view in ("whole", "nearest", "random", "blind"):
        for i, team in enumerate(teams):
            s = Settings(team=team, view=view, games=8, seed=i)
            outs[view, i] = run(s, str(tmp_path / f"{view}{i}"), say=lambda *_: None)
            n += 8
    for i, team in enumerate(teams):
        outs["meeting", i] = run(Settings(game="meeting", team=team, games=8), str(tmp_path / f"m{i}"), say=lambda *_: None)
        n += 8
    said = []
    done = results([str(tmp_path)], str(tmp_path / "all.csv"), said.append)
    text = "\n".join(said)
    c5 = [o for (v, _), some in outs.items() if v != "meeting" for o in some]
    assert len(done["connect5"]) == len(c5) == 96 and len(done["meeting"]) == 24
    for view, name in (("whole", "Full"), ("nearest", "Nearest 10"), ("random", "Random 12"), ("blind", "Blind")):
        some = [o for (v, _), x in outs.items() if v == view for o in x]
        line = next(x for x in text.splitlines() if x.startswith(f"| {name}"))
        cells = [c.strip() for c in line.strip("| ").split("|")]
        assert cells[1:5] == [f"{sum(o['success'] for o in some)}/24", f"{sum(o['tries'] for o in some) / 24:.2f}", f"{sum(o['taken'] for o in some) / 24:.2f}",
                              f"{sum(o['perfect'] for o in some)}/24"]
    with open(tmp_path / "all.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == n
    paths = games(str(tmp_path))
    assert len(paths) == n and not [b for p in paths for b in check(p)]


def test_every_field_of_the_papers_list_is_there(tmp_path):
    for game in ("connect5", "meeting"):
        run(Settings(game=game, games=1), str(tmp_path / game), say=lambda *_: None)
        log = read(games(str(tmp_path / game))[0])
        for kind, fields in FIELDS.items():
            for x in (x for x in log if x["kind"] == kind):
                assert not [f for f in fields if f not in x], (kind, [f for f in fields if f not in x])
        assert log[0]["settings"] and json.dumps(log)


def test_a_changed_log_is_noticed(tmp_path):
    run(Settings(games=1), str(tmp_path), say=lambda *_: None)
    path = games(str(tmp_path))[0]
    lines = open(path, encoding="utf-8").read().splitlines()
    t = json.loads(lines[6])
    t["choice"] = "A1" if t["choice"] != "A1" else "B1"
    open(path, "w", encoding="utf-8").write("\n".join([*lines[:6], json.dumps(t), *lines[7:]]))
    assert check(path)


def test_a_dry_run_counts_for_nothing_and_runs_dont_mix(tmp_path):
    (tmp_path / "m.ini").write_text("[x]\nserver = openai\naddress = http://localhost:1/v1\nname = x\nprice = free\n")
    quiet, out = lambda *_: None, str(tmp_path / "run")
    run(Settings(team="x", models=str(tmp_path / "m.ini"), games=2), str(tmp_path / "dry"), say=quiet, dry=True)
    said = []
    assert not any(results([str(tmp_path / "dry")], "", said.append).values()) and "2 games of a dry run" in said[-1]
    run(Settings(games=2), out, say=quiet)
    for s in (Settings(games=3), Settings(games=1, first=2, view="nearest")):                    # written over; put beside games of another kind
        with pytest.raises(SystemExit):
            run(s, out, say=quiet)
    run(Settings(games=1, first=2), out, say=quiet)
    assert len(results([out], "", quiet)["connect5"]) == 3
