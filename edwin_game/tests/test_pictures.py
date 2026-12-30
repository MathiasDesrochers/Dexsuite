"""An LLM's picture: the right one for its game, turn and arm, live and fast; the list of moves with every place in it; the dry
run. No Genesis here: the table is a stand-in and the cameras are fakes."""

from __future__ import annotations

import json
import os
import threading
import types

import numpy as np
import pytest

from edwin_game import run as R
from edwin_game import seats
from edwin_game.agents.claude import system_prompt
from edwin_game.games import make_game
from edwin_game.measure import read_log
from edwin_game.pictures import Album, FastPictures, PictureError, differs, fingerprint, in_order, played
from edwin_game.tests.test_live import FakeSim
from edwin_game.views import build_view, refusal_for, render_text

GREY = np.full((8, 8, 3), 128, np.uint8)
GEN3 = {"robot": "gen3_lite"}


def pic(tmp_path):
    from PIL import Image

    p = str(tmp_path / "still.png")
    Image.fromarray(GREY).save(p)
    return p


# ---------------------------------------------------------------------- the files
def test_a_picture_is_never_written_over_and_its_name_says_no_arm(tmp_path):
    g = make_game("tictactoe", {}, 4)
    g.tag = "own/4"
    al = Album(str(tmp_path))
    a, b = al.save(GREY, g, 1, "own_picture"), al.save(GREY + 1, g, 1, "own_picture")
    assert a != b and fingerprint(a) == al.info[a]["sha256"] != al.info[b]["sha256"] == fingerprint(b)
    assert os.path.basename(a) == "turn_00.png" and not seats.shared_names(os.path.basename(b))
    g.play(g.legal_moves(1)[0])
    c = al.info[al.save(GREY, g, 2, "own_picture")]
    assert (c["game"], c["turn"], c["arm"]) == ("own/4", 1, 2) and c["board"] == played(g.board) == {"A1": ["X1"]}


def test_two_discs_in_the_wrong_order_differ():
    want = {"X1": "c2", "O1": "c2", "X2": "s1_1"}
    assert differs(want, {"X2": "s1_1", "X1": "c2", "O1": "c2"}) == {}
    assert set(differs(want, {"X2": "s1_1", "O1": "c2", "X1": "c2"})) == {"X1", "O1"}
    assert differs(want, {**want, "O1": None}) == {"O1": ["c2", None]}
    g = make_game("connect4", {"start": [["c4", "A"], ["c4", "B"], ["c4", "A"]]}, 0)
    assert [p for p, c in in_order(g.board).items() if c == "c4"] == g.board.cols["c4"]


# ---------------------------------------------------------------------- the fast way, from many threads
class Camera(FastPictures):
    """The queue and the threads are real; the table isn't: a picture holds its game, turn and arm in its colours."""

    def take(self, game, arm, kind):
        assert threading.get_ident() == self.owner
        self.seconds.append(0.0)
        rgb = GREY.copy()
        rgb[0, 0] = (game.seed, game.turn, arm)
        return self.save(rgb, game, arm, kind)


def test_games_in_threads_each_get_their_own_picture(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(R, "FastPictures", Camera)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"game": "tictactoe", "name": "t", "view": {"kind": "own_picture"}, "swap_seats": True,
                               "agents": {a: {"kind": "claude", "effort": "low" if a < 3 else "medium"} for a in (1, 2, 3, 4)}}))
    run = R.main(["--config", str(cfg), "--games", "6", "--concurrency", "4", "--dry-run", "--out", str(tmp_path), "--run-id", "r"])
    n = 0
    for c in ("default", "default_swapped"):
        for seed in range(6):
            for r in read_log(tmp_path / "r" / "games" / c / f"{seed:06d}.jsonl"):
                if r["type"] == "turn":
                    n += 1
                    px = tuple(np.asarray(Image.open(r["picture"]["path"]))[0, 0])
                    assert px == (seed, r["turn"], r["arm"]) and r["picture"]["game"] == f"{c}/{seed}"
                    assert f"sha256 {r['picture']['sha256']}>" in json.dumps(r["attempts"][0]["llm"]["request"])
    assert n > 60 and run["pictures"]["taken"] == n and run["games_played"] == 12


def test_a_picture_that_fails_stops_its_game_and_not_the_run(tmp_path, monkeypatch):
    class Broken(Camera):
        def take(self, game, arm, kind):
            if game.turn == 2:
                raise PictureError("the pieces aren't where the game has them")
            return super().take(game, arm, kind)

    monkeypatch.setattr(R, "FastPictures", Broken)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"game": "tictactoe", "view": {"kind": "own_picture"},
                               "agents": {a: {"kind": "random"} for a in (1, 2, 3, 4)}}))
    run = R.main(["--config", str(cfg), "--games", "3", "--concurrency", "2", "--out", str(tmp_path)])
    assert run["conditions"]["default"]["stopped"] == {"stopped: picture": 3}


def test_a_crash_never_leaves_a_game_waiting(tmp_path, monkeypatch):
    class Crash(Camera):
        def take(self, game, arm, kind):
            raise MemoryError("gone")

    monkeypatch.setattr(R, "FastPictures", Crash)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"game": "tictactoe", "view": {"kind": "own_picture"},
                               "agents": {a: {"kind": "random"} for a in (1, 2, 3, 4)}}))
    with pytest.raises(MemoryError):
        R.main(["--config", str(cfg), "--games", "8", "--concurrency", "4", "--out", str(tmp_path)])


# ---------------------------------------------------------------------- live: look, answer, move
def live(tmp_path, monkeypatch, on_look=None, view=None, **sim_kw):
    """A live game on ``FakeSim`` whose arms look; returns (summary, log, what happened in order, the table)."""
    from edwin_sim import armview

    sim, did = FakeSim(monkeypatch, **sim_kw), []

    class Views:
        def __init__(self):
            self.t = types.SimpleNamespace(places={}, pieces={})

        before_build = staticmethod(lambda t, gs, sc: None)

        def look(self, arm, drive):
            assert drive
            did.append(("look", arm, sim.n))
            if on_look:
                on_look(sim, arm)
            return types.SimpleNamespace(rgb=GREY, seconds=6.0, pieces={}, places={}, seen=set())

    monkeypatch.setattr(armview, "Views", Views)
    monkeypatch.setattr(armview, "where", lambda t: {})
    load, do = sim.load, sim.do_move
    from edwin_sim import api

    monkeypatch.setattr(api, "load", lambda scene, before_build=None, **k: load(scene, **k))
    monkeypatch.setattr(api, "do_move", lambda *a: (did.append(("move", a[0], sim.n)), do(*a))[1])
    sim.tab.world.t = 0
    cfg = {"game": "tictactoe", "settings": {"max_turns": 4}, "retries": 1, "view": {"kind": "own_picture", **(view or {})},
           "live": {}, "conditions": {"live": {}}, "agents": {a: {"kind": "random"} for a in (1, 2, 3, 4)}}
    path = str(tmp_path / "g.jsonl")
    summ = R.play_game(cfg, R.condition(cfg, "live"), 0, R.Ctx("t"), path, "sim")
    return summ, read_log(path), did, sim


def test_live_each_arm_looks_then_moves(monkeypatch, tmp_path):
    summ, recs, did, _ = live(tmp_path, monkeypatch)
    assert summ["status"] == "done" and summ["moves"] == 4
    assert did == [x for k, a in enumerate((1, 2, 3, 4)) for x in (("look", a, k), ("move", a, k))]     # k moves were done before
    pics = [r["picture"] for r in recs if r["type"] == "turn"]
    assert [p["turn"] for p in pics] == [0, 1, 2, 3] and [len(p["board"]) for p in pics] == [0, 1, 2, 3]
    assert len({p["path"] for p in pics}) == 4 and all(p["way"] == "live" for p in pics)


def test_a_piece_knocked_while_looking_stops_the_game_before_the_answer(monkeypatch, tmp_path):
    def knock(sim, arm):
        if arm == 3:
            sim.board.on["X1"] = None

    summ, recs, did, _ = live(tmp_path, monkeypatch, on_look=knock)
    assert summ["status"] == "stopped: arm" and summ["moves"] == 2 and did[-1] == ("look", 3, 2)
    stop = next(r for r in recs if r["type"] == "stopped")
    assert stop["why"].startswith("after arm 3's picture") and stop["differences"]["X1"][1] is None


def test_an_arm_that_cant_look_stops_the_game(monkeypatch, tmp_path):
    def stuck(sim, arm):
        if arm == 2:
            raise RuntimeError("arm 2 can't get to its look pose: no way")

    summ, recs, _, _ = live(tmp_path, monkeypatch, on_look=stuck)
    assert summ["status"] == "stopped: arm" and "look pose" in next(r for r in recs if r["type"] == "stopped")["why"]


# ---------------------------------------------------------------------- the list of moves
@pytest.mark.parametrize("kind", ["world_text", "own_text", "world_picture", "own_picture"])
def test_legal_all_lists_every_place_and_says_only_that_one_is_taken(kind, tmp_path):
    g = make_game("tictactoe", {"blocked": ["A1"]}, 0)
    settings = {"kind": kind, "legal": "all", "picture": pic(tmp_path) if "picture" in kind else None}
    before = {m["to"] for m in build_view(g, 1, settings)["legal_moves"]}
    g.play(next(m for m in g.legal_moves(1) if m.to == "C3"))
    g.play(next(m for m in g.legal_moves(2) if m.to == "B2"))
    v = build_view(g, 3, settings)
    assert len(v["legal_moves"]) == 8 and v["_meta"]["free"] == [p for p in ("A2", "A3", "B1", "B3", "C1", "C2")]
    assert before == {m["to"] for m in build_view(g, 1, settings)["legal_moves"]}          # it never changes
    system, text = system_prompt(v, 3), render_text(v)
    assert "legal moves" not in system + text and "taken or not" in system and "taken or not" in text
    told = refusal_for(g, v, g.check(3, "X4", "B2"), "X4", "B2")
    assert told == ("row 2, column 2 is taken" if kind.startswith("own") else "B2 is taken")
    if kind.startswith("own"):
        assert not seats.shared_names(system + text + told)
    free = build_view(g, 3, {**settings, "legal": "free"})
    assert len(free["legal_moves"]) == 6 and "Your legal moves" in render_text(free)


def test_legal_all_needs_a_seen_board():
    g = make_game("connect4", {}, 0)
    for bad in ({"legal": "some"}, {"legal": "all", "board": "blind"}):
        with pytest.raises(ValueError):
            build_view(g, 1, bad)


def test_the_list_gives_the_teammates_place_away_unless_it_holds_every_place(tmp_path):
    cfg = {"game": "team_build", "settings": {**GEN3, "secret": "none"}, "view": {"kind": "own_text"}, "retries": 1,
           "conditions": {"free": {}, "all": {"view": {"legal": "all"}}},
           "agents": {1: {"kind": "random"}, 3: {"kind": "list_reader"}}}
    follows = {}
    for c in cfg["conditions"]:
        for seed in range(60):
            R.play_game(cfg, R.condition(cfg, c), seed, R.Ctx("t"), str(tmp_path / "games" / c / f"{seed}.jsonl"))
        from edwin_game.measure import measure_dir

    m = measure_dir(str(tmp_path / "games"))["conditions"]
    follows = {c: m[c]["A"] for c in ("free", "all")}
    assert follows["free"]["continues"] == 1.0 and follows["free"]["chance"] == pytest.approx(3 / 7, abs=1e-3)
    # the whole list: an arm that sees nothing is at chance; a try onto its teammate's cube is a reading error, not a follow
    assert abs(follows["all"]["continues"] - 3 / 8) < 0.2 and follows["all"]["chance"] == pytest.approx(3 / 8, abs=1e-3)
    assert follows["all"]["tried_taken"] > 0 and "tried_taken" not in follows["free"]


def test_the_real_arms_are_picked_in_open_table_with_their_pictures(tmp_path, monkeypatch):
    import sys
    import types

    asked = []

    class Table:
        def __init__(self, album):
            self.album = album

        def differences(self, expect):
            return {"cube": ["C2", "nowhere"]}                      # stops the game before anything is played

        home = occupancy = lambda self: None

        def picture(self, *_):
            pytest.fail("a picture was asked of a table that differs")

        def close(self):
            asked.append("closed")

    def opener(real, go, out, cameras="", film=False, speed=1.0):
        asked.append((real, go, cameras, film, speed))
        return lambda game, album: asked.append((game.scene, game.view_kind, type(album).__name__)) or Table(album)

    monkeypatch.setitem(sys.modules, "edwin_real", types.ModuleType("edwin_real"))
    monkeypatch.setitem(sys.modules, "edwin_real.game", types.SimpleNamespace(opener=opener))
    here = os.path.join(os.path.dirname(R.__file__), "configs")
    for config, kind, album in (("play_tictactoe_seer", "own_picture", "Album"), ("gen3_tictactoe_scripted", "world_text", "NoneType")):
        asked.clear()
        names = ["--conditions", "own"] if "seer" in config else []
        R.main(["--config", os.path.join(here, config + ".yaml"), "--games", "1", "--backend", "real", "--out", str(tmp_path), "--run-id",
                config, *names])
        assert asked == [(False, False, "", False, 1.0), ("tictactoe", kind, album), "closed"]


@pytest.mark.parametrize("kind", ["world_text", "own_text"])
def test_no_past_moves_told_is_not_told_as_none_played(kind):
    g = make_game("tictactoe", {}, 0)
    g.play(g.legal_moves(1)[0])
    v = build_view(g, 2, {"kind": kind, "history": "none"})
    assert "No moves" not in render_text(v) and "Moves played" not in render_text(v)
    assert "moves played so far" not in system_prompt(v, 2) and "you get the board and your legal moves" in system_prompt(v, 2)


# ---------------------------------------------------------------------- the picture read back
def test_read_finds_the_board_in_a_drawn_picture():
    from PIL import Image, ImageDraw

    from edwin_game import picread as P
    from edwin_sim import armview as V
    from edwin_sim.layout import COLORS

    g = make_game("tictactoe", GEN3, 1)
    for _ in range(5):
        g.play(g.legal_moves(g.to_move())[-1])
    t = g.board.t
    T, fov = P.camera(t, g.scene, 1, "world_picture")
    im = Image.new("RGB", V.WORLD_RES, (230, 230, 225))
    want = P.colours_of(g.board, "world_picture")
    for place, colours in want.items():
        if colours:
            pl = t.places[place]
            top = [[pl.xy[0] + a, pl.xy[1] + b, 0.04] for a, b in ((-.02, -.02), (.02, -.02), (.02, .02), (-.02, .02))]
            uv, _ = V.to_pixels(T, top, V.WORLD_RES, fov)
            ImageDraw.Draw(im).polygon([tuple(p) for p in uv], fill=tuple(int(255 * c) for c in COLORS[colours[0]]))
    assert sum(map(bool, want.values())) == 5
    assert P.read(np.asarray(im), g.scene, g.scene_config(), 1, "world_picture") == want
    turned = np.asarray(im)[::-1, ::-1]                                                  # the same table from across
    assert P.read(turned, g.scene, g.scene_config(), 1, "world_picture") != want


def test_camera_turns_upside_down_pose_right_way_up(monkeypatch):
    from edwin_game import picread as P

    g = make_game("tictactoe", GEN3, 0)
    up = np.eye(4)
    up[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.8, -0.6], [0.0, 0.6, 0.8]]
    up[:3, 3] = [0.0, 0.0, 0.5]
    down = up @ np.diag([-1.0, -1.0, 1.0, 1.0])
    assert up[2, 1] > 0 and down[2, 1] < 0
    monkeypatch.setattr(P, "_look_in_base", lambda robot, scene: tuple(map(tuple, up)))
    T_up, _ = P.camera(g.board.t, g.scene, 1, "own_picture")
    monkeypatch.setattr(P, "_look_in_base", lambda robot, scene: tuple(map(tuple, down)))
    T_down, _ = P.camera(g.board.t, g.scene, 1, "own_picture")
    assert np.allclose(T_down, T_up)


# ---------------------------------------------------------------------- the dry run
def test_a_dry_run_goes_through_the_real_client_and_pays_nothing(tmp_path, monkeypatch):
    from edwin_game import spend

    monkeypatch.setattr(spend, "make_client", lambda *a, **k: pytest.fail("the real client was asked for"))
    monkeypatch.setattr(R, "make_client", lambda *a, **k: pytest.fail("the real client was asked for"))
    monkeypatch.setattr(R, "key_file_exists", lambda *a: pytest.fail("the key was looked for"))
    monkeypatch.setattr(R, "FastPictures", Camera)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"game": "team_build", "settings": {**GEN3, "secret": "none"}, "view": {"legal": "all"},
                               "read_check": {"boards": 2}, "agents": {a: {"kind": "claude"} for a in (1, 3)},
                               "conditions": {k: {"view": {"kind": k}} for k in ("own_text", "own_picture")}}))
    real = tmp_path / "ledger.jsonl"
    run = R.main(["--config", str(cfg), "--games", "2", "--dry-run", "--out", str(tmp_path), "--run-id", "d", "--ledger", str(real)])
    assert not real.exists() and "nothing was sent" in run["dry_run"] and run["spend"]["run_usd"] > 0
    assert [r["boards"] for r in run["read_check"]] == [2] * 4
    own = run["conditions"]["own_picture"]
    assert own["llm_calls"] >= 8 and own["tokens_per_call"]["output"] == 1101
    alone = R.main(["--config", str(cfg), "--games", "0", "--dry-run", "--out", str(tmp_path), "--run-id", "e"])
    assert alone["games_played"] == 0 and "no games" in open(tmp_path / "e" / "summary.md").read()


@pytest.mark.parametrize("kind", ["world_text", "own_text"])
@pytest.mark.parametrize("legal", ["free", "all"])
def test_every_odd_answer_costs_a_retry_or_the_turn_never_the_game(tmp_path, kind, legal):
    import yaml

    haiku = {"kind": "claude", "model": "claude-haiku-5-5", "effort": "low", "max_tokens": 4000}
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"name": "odd", "game": "connect4", "settings": {**GEN3, "discs_per_arm": 3}, "retries": 1,
                                   "view": {"kind": kind, "legal": legal}, "agents": {a: haiku for a in (1, 2, 3, 4)},
                                   "conditions": {"odd": {}}}))
    run = R.main(["--config", str(cfg), "--games", "1", "--concurrency", "1", "--dry-run", "--out", str(tmp_path), "--run-id", "o",
                  "--dry-answers", "garbled,ok,silent,empty,cut,ok,timeout"])
    turns = [r for r in read_log(tmp_path / "o" / "games" / "odd" / "000000.jsonl") if r["type"] == "turn"]
    said = [[a["engine"] for a in t["attempts"]] for t in turns[:4]]
    assert len(said[0]) == len(said[1]) == len(said[2]) == 2 and len(said[3]) == 1
    assert said[0][0] != "ok" and said[0][1] == "ok" and turns[0]["result"] == "moved"      # garbled, then a good answer
    assert said[1][0] == "no tool call" and said[1][1] != "ok" and turns[1]["result"] != "moved"     # silent, empty: turn lost
    assert said[2] == ["max_tokens", "ok"] and said[3] == ["error: APITimeoutError"]
    assert run["fatal"] is None and run["conditions"]["odd"]["done"] == 1 and len(turns) > 4      # the game went on to its end


def test_a_taken_place_is_refused_and_asked_again(tmp_path):
    here = os.path.join(os.path.dirname(R.__file__), "configs", "gen3_four_views_haiku.yaml")
    R.main(["--config", here, "--games", "1", "--conditions", "own_text", "--concurrency", "1", "--dry-run", "--out", str(tmp_path),
            "--run-id", "t", "--dry-answers", "ok,ok,taken,taken"])
    turns = [r for r in read_log(tmp_path / "t" / "games" / "own_text" / "000000.jsonl") if r["type"] == "turn"]
    late = [t for t in turns if len(t["attempts"]) == 2]
    assert late and all("is occupied" in a["engine"] for a in late[-1]["attempts"]) and late[-1]["result"] != "moved"
    told = late[-1]["attempts"][1]["llm"]["request"]["messages"][-1]["content"][0]["content"]
    assert "is taken" in told and not seats.shared_names(told)


def test_the_dry_client_refuses_what_the_api_would(tmp_path):
    import base64

    import anthropic

    from edwin_game.dryrun import make_client, picture_tokens

    assert picture_tokens(1920, 1080) == 69 * 39 and picture_tokens(4000, 4000) == 4784
    ask = {"model": "claude-haiku-5-5", "max_tokens": 10, "tools": [{"name": "do_move", "input_schema": {
        "type": "object", "properties": {"piece": {"type": "string"}, "to": {"type": "string"}}}}]}
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(b"not a picture").decode()}}
    with pytest.raises(anthropic.BadRequestError):
        make_client().messages.create(messages=[{"role": "user", "content": [image, {"type": "text", "text": "- a -> b"}]}], **ask)
    r = make_client().messages.create(messages=[{"role": "user", "content": "- cube 1 -> row 1, column 2"}], **ask)
    assert r.content[0].input == {"piece": "cube 1", "to": "row 1, column 2"}
