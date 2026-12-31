"""Captions on a game's clip: per move the arm, its colour and the move, and one short line of that arm's own private
reasoning, in a panel under the video (nothing covers the board), beside a flat drawing of the board as the game has it
(the move under way ringed).

    python -m edwin_game.clip <game log.jsonl> --raw <clip>_raw.mp4 --out <clip>.mp4 [--sheet sheet.png]

The raw clip and its ``<raw>.marks.json`` (which frames are which turn) come from ``run --backend sim --record-dir``
or ``replay --record``. Frames are read and written one at a time, never kept in memory. A turn with no move gets a
still moment that says so; the end card gives the result.

    python -m edwin_game.clip <game log.jsonl> --film --out <clip>.mp4 [--view ...]

``--film`` plays the moves of a finished game again on the sim arms and films them, 1920 x 1080: before each move its arm
goes and looks (``edwin_sim.armview``), and a corner of the clip shows what that arm sees, with a ring on the place it
chose. The pictures are kept beside the raw clip (``<raw>.own/``). Where a run may not last long enough for a whole game:

    ... --film --part 1/3 --out <clip>.mp4      (then 2/3 and 3/3, each a run of its own)
    ... --join 3 --out <clip>.mp4               the parts one after the other, and the captions

The reason is the agent's ``why`` (agent setting ``say_why``), else one sentence of its summarized thinking, else
nothing. It is private: no arm ever sees another's.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import textwrap

from edwin_game.measure import read_log

PANEL_H = 216                       # px under a 1280-wide video
FILM = {"size": (1920, 1080), "video": (1280, 832), "every": 12, "fps": 25}      # the layout with the arm's own view
LOOK_HOLD_S = 1.0                   # the clip stands still this long on a new picture
FILM_VIEWS = {"so_101": {"connect4": "rack", "*": "show"},          # {robot: {scene: view}}, as edwin_sim.showcase's
              "gen3_lite": {"connect4": "0.80,-0.80,1.25,0,0,0.12", "*": "0.75,-0.81,1.42,0,0.02,0.10"}}
INTRO_S, NO_MOVE_S, END_S = 2.5, 2.0, 3.5
BG, INK, GREY = (18, 20, 24), (245, 245, 245), (165, 170, 180)
FONTS = {
    "bold": ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/segoeuib.ttf"],
    "plain": ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/segoeui.ttf"],
    "italic": ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf", "C:/Windows/Fonts/segoeuii.ttf"],
}
TITLES = {"connect4": "Connect Four, two against two", "tictactoe": "Tic-tac-toe, two against two",
          "team_build": "Team build: one shape, no talking"}
MODEL_NAMES = {"claude-haiku-5-5": "Claude Haiku 5.5"}


def font(style: str, size: float):
    from PIL import ImageFont

    for path in FONTS[style]:
        if os.path.exists(path):
            return ImageFont.truetype(path, int(round(size)))
    return ImageFont.load_default(size=int(round(size)))


# ---------------------------------------------------------------------- what to write
def arm_colors(setup: dict) -> dict:
    """{arm: (colour name, rgb)}: the colour of that arm's pieces."""
    from edwin_sim import layout as L

    out = {}
    for arm in (int(a) for a in setup["agents"]):
        team = next((k for k, v in setup["teams"].items() if arm in v), None)
        name = L.TEAM_COLORS[team] if setup["game"] != "team_build" and team else L.ARM_COLORS[arm]
        out[arm] = (name, tuple(int(255 * c) for c in L.COLORS[name]))
    return out


def seat(setup: dict) -> str:
    """What the clip calls who plays: an arm, or a player where two share one (``arms: 3``, ``edwin_sim.three_arms``)."""
    return "player" if (setup.get("scene_config") or {}).get("arms") == 3 else "arm"


def who_moves(setup: dict, arm: int) -> str:
    """"Arm 2", or "Player 2 (arm 2, turned right)" for the two players of a shared arm; "Player 4 (arm 1 looks, arm 4 moves)" where one arm
    looks and another moves."""
    word = f"{seat(setup).capitalize()} {arm}"
    if seat(setup) == "arm":
        return word
    from edwin_sim import three_arms

    from edwin_game import players

    config = setup.get("scene_config") or {}
    if players.eye_of(arm, config):
        looks, moves = re.findall(r"\barm (\d)", players.who_does_what(arm, config))
        return word + f" (arm {looks} looks, arm {moves} moves)"
    side = players.look_of(arm, config)
    return word + (f" (arm {three_arms.arm_of(arm)}, turned {side})" if side else "")


def place_words(game: str, to: str) -> str:
    if game == "connect4" and re.fullmatch(r"c\d", to or ""):
        return f"column {to[1:]}"
    return f"{'spot' if game == 'team_build' else 'cell'} {to}"


def who_plays(setup: dict) -> str:
    agents = list(setup["agents"].values())
    blind = (setup.get("view") or {}).get("board") == "blind"
    if all(a["kind"] == "claude" for a in agents):
        models = sorted({MODEL_NAMES.get(a.get("model", ""), a.get("model", "Claude")) for a in agents})
        s = seat(setup)
        line = f"Each {s} is its own {' or '.join(models)}. No messages between {s}s."
    elif any(a["kind"] == "claude" for a in agents):
        line = f"Language model agents and scripted ones. No messages between {seat(setup)}s."
    else:
        line = "Scripted agents (a test): no language model."
    return line + (f" Blind: no {seat(setup)} sees the board." if blind else "")


def one_line(text: str, to: str | None = None, limit: int = 170) -> str:
    """One sentence of a longer text: the last one naming the chosen place, else the last one."""
    text = re.sub(r"[*_`#>]+", "", text or "")
    parts = [s.strip(" -•\t") for s in re.split(r"(?<=[.!?])\s+|\n+", text)]
    parts = [s for s in parts if len(s) > 12]
    if not parts:
        return ""
    named = [s for s in parts if to and re.search(rf"\b{re.escape(to)}\b", s)]
    best = (named or parts)[-1]
    return best if len(best) <= limit else best[: limit - 1].rsplit(" ", 1)[0] + "…"


def reason_of(turn: dict) -> str:
    action = turn["attempts"][-1]["action"]
    if action.get("why"):
        return one_line(action["why"], limit=170) or action["why"][:170]
    return one_line(action.get("note", ""), action.get("to"))


def result_text(recs: list[dict]) -> tuple[str, str]:
    setup, out = recs[0], recs[-1]
    stopped = next((r for r in recs if r["type"] == "stopped"), None)
    if stopped and stopped.get("asked"):              # an arm's move failed: in plain words, the log has the sim's
        asked, ended = stopped["asked"], stopped.get("ended")
        fate = f"it ended on {place_words(setup['game'], ended)}" if ended else "it was left off its place"
        return "Game stopped", (f"{seat(setup).capitalize()} {asked['arm']}'s piece did not get to "
                                f"{place_words(setup['game'], asked['to'])}: {fate}.")
    if out.get("status") != "done" or "outcome" not in out:
        why = (stopped or {}).get("why", out.get("status", ""))
        return "Game stopped", one_line(why, limit=150) or why[:150]
    o = out["outcome"]
    if setup["game"] == "team_build":
        head = "The team built one shape exactly" if o["exact"] else "Not one shape"
        return head, f"Score {o['score']}: {' '.join(o['cells'])}"
    if o["winner"]:
        colour = arm_colors(setup)[setup["teams"][o["winner"]][0]][0]
        k = len(o["line"])
        return f"Team {o['winner']} ({colour}) wins", f"{k} in a row after {o['turns']} turns"
    return "Draw", f"Nobody lined up after {o['turns']} turns"


def segments(recs: list[dict], marks: list[dict]) -> list[dict]:
    """The clip's parts, in order: {"frames": [from, to] or None (a still moment), "hold_s", "turn", "title", ...}."""
    from edwin_game import players

    setup = recs[0]
    colors = arm_colors(setup)
    by_key = {m["key"]: m for m in marks}
    teams = " · ".join(f"Team {k} ({colors[v[0]][0]}): {seat(setup)}s {', '.join(map(str, v))}" for k, v in setup["teams"].items()
                       if v[0] in colors) if setup["game"] != "team_build" else \
        f"{seat(setup).capitalize()}s " + " and ".join(str(a) for a in sorted(int(x) for x in setup["agents"])) + " are one team"
    told = [int(a) for a, v in (setup.get("secret") or {}).items() if v is not None]
    if setup["game"] == "team_build" and len(told) == 1:
        teams += f". Only {seat(setup)} {told[0]} is told which shape to build"
    above = by_key.get("above", {})                      # the view from above at the start and at the end, for --film
    out = [{"frames": None, "hold_s": INTRO_S, "arm": None, "head": TITLES.get(setup["game"], setup["game"]),
            "line": teams, "count": "", "above": above.get("start")}]
    for k in range(len(setup.get("setup_moves", []))):
        m = by_key.get(f"setup:{k}")
        if m:
            out.append({"frames": [m["from"], m["to"]], "hold_s": 0, "arm": setup["setup_moves"][k]["arm"],
                        "to": setup["setup_moves"][k]["to"], "head": "Setting up the start position", "line": "",
                        "count": ""})
    turns = [r for r in recs if r["type"] == "turn"]
    while turns and turns[-1].get("result") == "passed" and not turns[-1].get("attempts"):
        turns = turns[:-1]           # arms with nothing left to play after the last move: no dead time before the end
    for r in turns:
        arm = r["arm"]
        name = colors.get(arm, ("", None))[0]
        head = f"{who_moves(setup, arm)} · {name}"
        count = f"turn {r['turn'] + 1}"
        if r.get("result") in ("moved", "arm_failed"):
            m = by_key.get(f"turn:{r['turn']}")
            if not m:
                continue
            look = by_key.get(f"look:{r['turn']}")
            said = players.who_does_what(arm, setup.get("scene_config"))         # where one arm looks and another moves, say so all along
            said = f"{said[0].upper()}{said[1:]}." if said else ""
            if look:
                out.append({"frames": [look["from"], look["to"]], "hold_s": 0, "arm": arm, "head": head + " looks",
                            "line": f"{said} Nobody moves for the picture." if said else
                            "It takes a picture of the board with the camera on its own hand.", "count": count,
                            "shot": look["shot"], "own": look["own"]})
            head += f" · {place_words(setup['game'], r['move']['to'])}"
            line = reason_of(r)
            quote = bool(line)
            if said and not line:
                line = said
            if r.get("result") == "arm_failed":
                head += " · the arm didn't make it"
            out.append({"frames": [m["from"], m["to"]], "hold_s": 0, "arm": arm, "head": head, "line": line,
                        "count": count, "quote": quote, **({"who": said} if said and quote else {}),
                        "to": r["move"]["to"] if r["result"] == "moved" else None})
            if look:
                out[-1].update(own=look["own"], pick=look.get("pick"))
        else:
            last = r["attempts"][-1] if r.get("attempts") else None
            asked = last and last["action"].get("to")
            why = re.sub(r"column c(\d)", r"column \1", r.get("why", ""))
            line = (f"chose {place_words(setup['game'], asked)}: {why}" if asked else why) or "no answer"
            out.append({"frames": None, "hold_s": NO_MOVE_S, "arm": arm, "head": head + " · no move", "line": line,
                        "count": count})
    head, line = result_text(recs)
    out.append({"frames": None, "hold_s": END_S, "arm": None, "head": head, "line": line, "count": "",
                "above": above.get("end")})
    return out


def board_shape(setup: dict) -> tuple[int, int]:
    """(columns, rows) of the flat drawing."""
    if setup["game"] == "connect4":
        return 7, 6
    n = int(setup["settings"].get("n", 3)) if setup["game"] == "tictactoe" else 5
    return n, n


def cell_of(game: str, place: str, taken: dict) -> tuple[int, int] | None:
    """(column, row from the bottom) of a place; a column's next free row. Row A and column 1 are the game's own:
    row A is nearest arm 1, so at the bottom, as in the clips' views."""
    if game == "connect4":
        m = re.fullmatch(r"c(\d)", place or "")
        if not m:
            return None
        c = int(m.group(1)) - 1
        return c, sum(1 for cc, _ in taken if cc == c)
    m = re.fullmatch(r"([A-Z])(\d)", place or "")
    return (int(m.group(2)) - 1, ord(m.group(1)) - ord("A")) if m else None


def with_boards(recs: list[dict], segs: list[dict]) -> list[dict]:
    """Each part gets ``board`` = {cells: {(c, r): arm}, ring: (c, r, arm) or None}: the board as it is while that part
    plays. A move's piece is ringed while the arm carries it and filled from the next part on."""
    setup = recs[0]
    taken: dict = {}
    pending = None
    for seg in segs:
        if pending is not None:
            taken[pending[:2]] = pending[2]
            pending = None
        to = seg.get("to")
        cell = cell_of(setup["game"], to, taken) if to else None
        if cell is not None:
            pending = (*cell, seg["arm"])
        seg["board"] = {"cells": dict(taken), "ring": pending if seg["frames"] else None}
    return segs


# ---------------------------------------------------------------------- drawing
def arm_spots(view: str, size: tuple[int, int], fov_deg: float = 40.0) -> dict:
    """Where each arm's riser shows in the picture: {arm: (x, y)}, from the camera's pose (z up, ``fov`` vertical)."""
    import numpy as np

    from edwin_sim import layout as L
    from edwin_sim.showcase import parse_view

    pos, look = (np.asarray(v, float) for v in parse_view(view))
    fwd = (look - pos) / np.linalg.norm(look - pos)
    right = np.cross(fwd, (0.0, 0.0, 1.0))
    if np.linalg.norm(right) < 1e-6:            # straight down: up is +y
        right = np.cross(fwd, (0.0, 1.0, 0.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    w, h = size
    f = (h / 2) / math.tan(math.radians(fov_deg) / 2)
    out = {}
    for a, d in L.ARM_DIRS.items():
        p = np.r_[np.asarray(d) * (L.D_ARM + L.PAN_OFFSET + 0.045), L.RISER_H * 0.5] - pos
        z = float(p @ fwd)
        x, y = w / 2 + f * float(p @ right) / z, h / 2 - f * float(p @ up) / z
        out[a] = (int(min(max(x, 24), w - 24)), int(min(max(y, 24), h - 24)))
    return out


class Painter:
    def __init__(self, width: int, height: int, colors: dict, spots: dict, title: str, subtitle: str, speed: float,
                 grid: tuple[int, int] | None = None, plans: list | None = None, blind: bool = False, blocked=()):
        self.w, self.h, self.colors, self.spots = width, height, colors, spots
        self.grid, self.plans, self.blind, self.blocked = grid, plans or [], blind, set(blocked)
        self.k = width / 1280.0
        self.panel = int(math.ceil(PANEL_H * self.k / 8.0)) * 8
        self.title, self.subtitle = title, subtitle
        self.speed = f"{speed:g}× speed" if abs(speed - 1) > 1e-6 else "real time"
        self.f = {"title": font("bold", 26 * self.k), "small": font("plain", 21 * self.k),
                  "head": font("bold", 38 * self.k), "line": font("italic", 27 * self.k),
                  "arm": font("bold", 24 * self.k), "tiny": font("plain", 15 * self.k)}

    tags: list = []                  # [x, y, words]: the arms' own names, where the players' numbers don't say which arm is which

    def names(self, d):
        for x, y, words in self.tags:
            a, b, c, e = d.textbbox((x, y), words, font=self.f["small"], anchor="mm")
            d.rounded_rectangle([a - 9, b - 5, c + 9, e + 5], radius=7, fill=BG)
            d.text((x, y), words, font=self.f["small"], fill=INK, anchor="mm")

    def frame(self, video, seg: dict):
        import numpy as np
        from PIL import Image, ImageDraw

        k = self.k
        img = Image.new("RGB", (self.w, self.h + self.panel), BG)
        img.paste(Image.fromarray(np.asarray(video)[:, :, :3]), (0, 0))
        d = ImageDraw.Draw(img)
        self.names(d)
        for arm, (x, y) in self.spots.items():                 # which arm is which, the moving one larger
            if arm not in self.colors:
                continue
            r = int((24 if arm == seg["arm"] else 17) * k)
            d.ellipse([x - r, y - r, x + r, y + r], fill=self.colors[arm][1],
                      outline=INK if arm == seg["arm"] else (60, 60, 60), width=max(2, int(4 * k)))
            d.text((x, y), str(arm), font=self.f["arm"], fill=INK if sum(self.colors[arm][1]) < 450 else BG, anchor="mm")
        y0, pad = self.h, int(24 * k)
        right = self.w - pad
        if self.grid:
            right = self.draw_board(d, seg.get("board") or {"cells": {}, "ring": None}) - pad
        d.text((pad, y0 + 14 * k), self.title, font=self.f["title"], fill=INK)
        d.text((right, y0 + 14 * k), f"{seg['count']}   {self.speed}".strip(), font=self.f["small"], fill=GREY,
               anchor="ra")
        d.text((pad, y0 + 50 * k), seg.get("who") or self.subtitle, font=self.f["small"], fill=INK if seg.get("who") else GREY)
        x = pad
        if seg["arm"] in self.colors:
            s = int(34 * k)
            d.rounded_rectangle([x, y0 + 93 * k, x + s, y0 + 93 * k + s], radius=int(7 * k),
                                fill=self.colors[seg["arm"]][1])
            x += s + int(16 * k)
        d.text((x, y0 + 88 * k), seg["head"], font=self.f["head"], fill=INK)
        line = f"“{seg['line']}”" if seg.get("quote") else seg["line"]
        chars = max(20, int((right - pad) / max(1.0, d.textlength("abcdefghij", font=self.f["line"]) / 10)))
        for i, part in enumerate(textwrap.wrap(line, chars, max_lines=2, placeholder=" …")):
            d.text((pad, y0 + (142 + 34 * i) * k), part, font=self.f["line"], fill=(215, 222, 235))
        return np.asarray(img)

    def cross(self, d, place: str, x: float, y: float, cell: float):
        """A blocked cell of the flat board: black, crossed out."""
        if place in self.blocked:
            d.rectangle([x + 1, y + 1, x + cell - 1, y + cell - 1], fill=(20, 21, 25))
            m = cell * 0.3
            for a, b in (((m, m), (cell - m, cell - m)), ((m, cell - m), (cell - m, m))):
                d.line([x + a[0], y + a[1], x + b[0], y + b[1]], fill=(120, 125, 135), width=max(2, int(cell * 0.04)))

    def draw_board(self, d, board: dict) -> int:
        """The flat board at the panel's right. Returns its left edge."""
        k = self.k
        cols, rows = self.grid
        caption_h = 20 * k
        cell = min((self.panel - 16 * k - caption_h) / rows, 260 * k / cols)
        x0, y0 = self.w - 16 * k - cell * cols, self.h + 8 * k
        ring = board.get("ring")
        for c in range(cols):
            for r in range(rows):
                x, y = x0 + c * cell, y0 + (rows - 1 - r) * cell
                box = [x + 1, y + 1, x + cell - 1, y + cell - 1]
                d.rectangle(box, fill=(44, 48, 58))
                place = f"{chr(ord('A') + r)}{c + 1}"
                self.cross(d, place, x, y, cell)
                in_plans = [i for i, p in enumerate(self.plans) if place in p]
                for i in in_plans:                   # the candidate shapes: a mark per shape
                    dx = x + cell * (0.2 if i == 0 else 0.62)
                    d.rectangle([dx, y + cell * 0.72, dx + cell * 0.18, y + cell * 0.86],
                                fill=((200, 205, 215), (120, 190, 160))[i % 2])
                m = cell * 0.13
                inner = [x + m, y + m, x + cell - m, y + cell - m]
                arm = board["cells"].get((c, r))
                if arm in self.colors:
                    d.ellipse(inner, fill=self.colors[arm][1])
                elif ring and ring[:2] == (c, r) and ring[2] in self.colors:
                    d.ellipse(inner, outline=self.colors[ring[2]][1], width=max(2, int(cell * 0.14)))
        note = "the board (no arm sees it)" if self.blind else "marks: the 2 shapes" if self.plans else "the board"
        d.text((self.w - 16 * k, y0 + rows * cell + 3 * k), note, font=self.f["tiny"], fill=GREY, anchor="ra")
        return int(x0)


class FilmPainter(Painter):
    """1920 x 1080: the video on the left, on its right what the deciding arm sees and the flat board, the words below."""

    def __init__(self, *a, folder: str = "", word: str = "arm", **k):
        super().__init__(*a, **k)
        self.word = word
        self.size, self.folder, self.k = FILM["size"], folder, 1.0
        self.panel = self.size[1] - self.h
        self.pics: dict = {}
        self.f.update(small=font("plain", 24), line=font("italic", 30), head=font("bold", 42), title=font("bold", 28),
                      bar=font("bold", 26), tiny=font("plain", 20))

    def own(self, name: str, size):
        from PIL import Image

        if name not in self.pics:                 # one turn's picture at a time
            with Image.open(os.path.join(self.folder, name)) as im:
                self.pics = {name: im.convert("RGB").resize(size, Image.LANCZOS)}
        return self.pics[name]

    def frame(self, video, seg: dict, index: int | None = None):
        import numpy as np
        from PIL import Image, ImageDraw

        W, H = self.size
        img = Image.new("RGB", (W, H), BG)
        img.paste(Image.fromarray(np.asarray(video)[:, :, :3]), (0, 0))
        d = ImageDraw.Draw(img)
        self.names(d)
        for arm, (x, y) in self.spots.items():
            if arm not in self.colors:
                continue
            r = 26 if arm == seg["arm"] else 19
            d.ellipse([x - r, y - r, x + r, y + r], fill=self.colors[arm][1],
                      outline=INK if arm == seg["arm"] else (60, 60, 60), width=4)
            d.text((x, y), str(arm), font=self.f["arm"], fill=INK if sum(self.colors[arm][1]) < 450 else BG, anchor="mm")
        # what the deciding arm sees
        x0, x1 = self.w + 16, W - 16
        size = (x1 - x0, round((x1 - x0) * 9 / 16))
        y0, bar = 14, 44
        rgb = self.colors[seg["arm"]][1] if seg["arm"] in self.colors else (60, 64, 74)
        d.rectangle([x0, y0, x1, y0 + bar], fill=rgb)
        d.text((x0 + 14, y0 + bar / 2), f"What {self.word} {seg['arm']} sees" if seg["arm"] else "The table from above",
               font=self.f["bar"], fill=INK if sum(rgb) < 450 else BG, anchor="lm")
        y0 += bar
        ready = seg.get("own") and (index is None or index >= seg.get("shot", -1))
        if ready:
            img.paste(self.own(seg["own"], size), (x0, y0))
            if seg.get("pick"):
                px, py = x0 + seg["pick"][0] * size[0], y0 + seg["pick"][1] * size[1]
                r = max(16, seg["pick"][2] * size[0])
                for q, c in ((r + 3, BG), (r, (255, 255, 255))):
                    d.ellipse([px - q, py - q, px + q, py + q], outline=c, width=5 if c != BG else 11)
        else:
            d.rectangle([x0, y0, x1, y0 + size[1]], fill=(34, 37, 44))
            if seg.get("above"):
                img.paste(self.own(seg["above"], (size[1], size[1])), ((x0 + x1 - size[1]) // 2, y0))
            d.text(((x0 + x1) / 2, y0 + size[1] / 2), "looking ..." if seg.get("own") else "", font=self.f["small"],
                   fill=GREY, anchor="mm")
        d.rectangle([x0, y0 - bar, x1, y0 + size[1]], outline=rgb, width=4)
        # the flat board
        if self.grid:
            self.flat(d, seg.get("board") or {"cells": {}, "ring": None}, (x0, y0 + size[1] + 18, x1, self.h - 6))
        # the words
        y, pad = self.h + 18, 28
        d.text((pad, y), self.title, font=self.f["title"], fill=INK)
        d.text((W - pad, y), f"{seg['count']}   {self.speed}".strip(), font=self.f["small"], fill=GREY, anchor="ra")
        d.text((pad, y + 40), seg.get("who") or self.subtitle, font=self.f["small"], fill=INK if seg.get("who") else GREY)
        x = pad
        if seg["arm"] in self.colors:
            d.rounded_rectangle([x, y + 90, x + 38, y + 128], radius=8, fill=self.colors[seg["arm"]][1])
            x += 54
        d.text((x, y + 84), seg["head"], font=self.f["head"], fill=INK)
        line = f"“{seg['line']}”" if seg.get("quote") else seg["line"]
        chars = max(20, int((W - 2 * pad) / max(1.0, d.textlength("abcdefghij", font=self.f["line"]) / 10)))
        for i, part in enumerate(textwrap.wrap(line, chars, max_lines=2, placeholder=" …")):
            d.text((pad, y + 144 + 38 * i), part, font=self.f["line"], fill=(215, 222, 235))
        return np.asarray(img)

    def flat(self, d, board: dict, box):
        """The flat board, centred in ``box``."""
        cols, rows = self.grid
        x0, y0, x1, y1 = box
        cell = min((y1 - y0 - 28) / rows, (x1 - x0) / cols)
        ox = (x0 + x1 - cell * cols) / 2
        ring = board.get("ring")
        for c in range(cols):
            for r in range(rows):
                x, y = ox + c * cell, y0 + (rows - 1 - r) * cell
                d.rectangle([x + 1, y + 1, x + cell - 1, y + cell - 1], fill=(44, 48, 58))
                self.cross(d, f"{chr(ord('A') + r)}{c + 1}", x, y, cell)
                in_plans = [i for i, p in enumerate(self.plans) if f"{chr(ord('A') + r)}{c + 1}" in p]
                for i in in_plans:
                    dx = x + cell * (0.2 if i == 0 else 0.62)
                    d.rectangle([dx, y + cell * 0.72, dx + cell * 0.18, y + cell * 0.86],
                                fill=((200, 205, 215), (120, 190, 160))[i % 2])
                m = cell * 0.13
                inner = [x + m, y + m, x + cell - m, y + cell - m]
                arm = board["cells"].get((c, r))
                if arm in self.colors:
                    d.ellipse(inner, fill=self.colors[arm][1])
                elif ring and ring[:2] == (c, r) and ring[2] in self.colors:
                    d.ellipse(inner, outline=self.colors[ring[2]][1], width=max(2, int(cell * 0.14)))
        note = f"the board from {self.word} 1's side" + (" (marks: the 2 shapes)" if self.plans else "") \
            + (f" (no {self.word} sees it)" if self.blind else "")
        d.text(((x0 + x1) / 2, y0 + rows * cell + 4), note, font=self.f["tiny"], fill=GREY, anchor="ma")


def part_of(raw: str, k: int) -> str:
    return f"{os.path.splitext(raw)[0]}.part{k}.mp4"


def film(log_path: str, raw: str, view: str | None = None, part: tuple[int, int] = (1, 1)) -> dict:
    """Play the moves of a finished game again on the sim arms and film them, each arm looking before it moves. Writes
    ``raw``, its marks and the arms' pictures (``<raw>.own/``). ``part`` (k, n): only the k-th of n runs of turns, into
    ``part_of(raw, k)``, the pieces put where the turns before left them."""
    import numpy as np

    from PIL import Image

    from edwin_game.sim import SimMirror
    from edwin_sim import three_arms
    from edwin_sim.armview import Views, disc_in_cell, to_pixels, where
    from edwin_sim.robots import robot_of
    from edwin_sim.showcase import parse_view

    recs = read_log(log_path)
    setup = recs[0]
    per = FILM_VIEWS.get(robot_of(setup["scene_config"]), {})
    view = view or per.get(setup["scene"], per.get("*", "show"))
    views = Views()
    folder = raw + ".own"
    os.makedirs(folder, exist_ok=True)
    moved = [r for r in recs if r["type"] == "turn" and r.get("result") == "moved"]
    k, n = part
    a, b = len(moved) * (k - 1) // n, len(moved) * k // n
    raw = raw if n == 1 else part_of(raw, k)
    rows, bad = [], []
    with SimMirror(setup["scene"], dict(setup["scene_config"], before_build=views.before_build), setup["seed"], record=raw,
                   record_every=FILM["every"], fps=FILM["fps"], view=view, res=FILM["video"]) as sim:
        def do(key, m):
            start = sim.n_frames
            r = sim.do(m["arm"], m["piece"], m["to"])
            sim.marks.append({"key": key, "from": start, "to": sim.n_frames})
            rows.append(dict(r, key=key, call=m))
            print(json.dumps(rows[-1]), flush=True)
            if not r["ok"]:
                bad.append(key)

        if k == 1:
            Image.fromarray(views.world_picture()).save(os.path.join(folder, "above_start.png"))
            for i, m in enumerate(setup.get("setup_moves", [])):
                do(f"setup:{i}", m)
        else:
            from edwin_sim.viewcheck import put

            put(sim.tab, {m["piece"]: m["to"] for m in setup.get("setup_moves", []) + [r["move"] for r in moved[:a]]})
        for r in moved[a:b]:
            m, start, shot = r["move"], sim.n_frames, []
            look = views.look(m["arm"], on_shot=lambda _: shot.append(sim.n_frames))
            name = f"turn_{r['turn']:02d}_{seat(setup)}{m['arm']}.png"
            Image.fromarray(look.rgb).save(os.path.join(folder, name))
            pl = sim.tab.places[m["to"]]
            w, h = look.rgb.shape[1], look.rgb.shape[0]
            if pl.kind == "column":                                         # the ring goes where the disc will lie
                ring, _ = to_pixels(look.T, disc_in_cell(sim.tab, pl.id, list(where(sim.tab).values()).count(pl.id)),
                                    (w, h), look.fov)
                uv = [ring.mean(0)]
                wide = float(np.linalg.norm(ring - uv[0], axis=1).max()) / w
            else:
                uv, _ = to_pixels(look.T, [[*pl.xy, pl.z], [pl.xy[0] + 0.02, pl.xy[1], pl.z], [pl.xy[0], pl.xy[1] + 0.02, pl.z]],
                                  (w, h), look.fov)
                wide = float(np.linalg.norm(uv[1:] - uv[0], axis=1).max()) / w
            sim.marks.append({"key": f"look:{r['turn']}", "from": start, "to": sim.n_frames, "shot": shot[0],
                              "own": name, "look_s": look.seconds,
                              "pick": [round(float(uv[0][0]) / w, 4), round(float(uv[0][1]) / h, 4), round(1.3 * wide, 4)]})
            do(f"turn:{r['turn']}", m)
        if k == n:
            Image.fromarray(views.world_picture()).save(os.path.join(folder, "above_end.png"))
        sim.marks.append({"key": "above", "start": "above_start.png", "end": "above_end.png"})
        # where each arm's base shows, for its number
        pos, at = (np.asarray(v, float) for v in parse_view(view))
        f = (at - pos) / np.linalg.norm(at - pos)
        side = np.cross(f, (0.0, 0.0, 1.0) if abs(f[2]) < 1 - 1e-9 else (0.0, 1.0, 0.0))
        side /= np.linalg.norm(side)
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = side, np.cross(side, f), -f, pos
        W, H = FILM["video"]
        spots, tags = {}, []
        table = three_arms.table_of(setup["scene_config"])
        still = {k: np.array(v[0], float) for k, v in three_arms.still(table).items()}
        base = {**{arm: np.array(x.base_pos, float) for arm, x in sim.tab.arms.items()}, **still}
        # an arm that two players share gets both numbers; a player whose picture an arm takes that never moves has its number there
        of = {p: sim.tab.eye_of(p) or sim.tab.arm_of(p) for p in sim.tab.players}
        for a, arm in of.items():
            p = base[arm].copy()
            p[:2] *= 1 + 0.07 / np.linalg.norm(p[:2])                   # just behind the base
            (u, v), _ = to_pixels(T, p, (W, H), float(sim.tab.cams["scene"].fov))
            shared = sorted(q for q, x in of.items() if x == arm)
            u += 60 * (shared.index(a) - (len(shared) - 1) / 2)
            edge = 30 + 60 * (len(shared) - 1 - shared.index(a))
            spots[a] = [int(min(max(u, 30 + 60 * shared.index(a)), W - edge)), int(min(max(v, 30), H - 30))]
        if any(sim.tab.eye_of(p) for p in sim.tab.players):             # who looks and who moves are two arms: say which is which
            for arm, p in base.items():
                x, y = next(spots[q] for q, w in of.items() if w == arm)
                words = f"arm {three_arms.real_number(arm, table)}" + (" (only looks)" if arm in still else "")
                tags.append([int(min(max(x, 90), W - 90)), y - 44 if y > H - 80 else y + 44, words])
    with open(raw + ".marks.json") as fh:
        meta = json.load(fh)
    with open(raw + ".marks.json", "w") as fh:
        json.dump(dict(meta, spots=spots, tags=tags, own_folder=os.path.basename(folder)), fh)
    return {"moves": len(rows), "failed": bad, "frames": meta["frames"]}


def join(raw: str, n: int) -> dict:
    """The ``n`` parts of a film one after the other: ``raw`` and its marks."""
    import imageio

    marks, meta, start = [], {}, 0
    writer = None
    try:
        for k in range(1, n + 1):
            with open(part_of(raw, k) + ".marks.json") as f:
                meta = json.load(f)
            writer = writer or imageio.get_writer(raw, fps=meta["fps"], codec="libx264", quality=9, macro_block_size=8,
                                                  ffmpeg_log_level="error")
            count = 0
            with imageio.get_reader(part_of(raw, k)) as reader:
                for pic in reader:
                    writer.append_data(pic)
                    count += 1
            if abs(count - meta["frames"]) > 1:
                raise RuntimeError(f"part {k} has {count} frames, its marks say {meta['frames']}")
            for m in meta["marks"]:
                if m["key"] == "above" and k < n:
                    continue
                marks.append({**m, **{x: m[x] + start for x in ("from", "to", "shot") if x in m}})
            start += count
    finally:
        if writer is not None:
            writer.close()
    with open(raw + ".marks.json", "w") as f:
        json.dump(dict(meta, marks=marks, frames=start), f)
    return {"parts": n, "frames": start}


def compose(log_path: str, raw: str, out: str, sheet: str | None = None) -> dict:
    """The captioned clip of one game log. Returns what was made."""
    import imageio
    import numpy as np
    from PIL import Image

    recs = read_log(log_path)
    setup = recs[0]
    with open(raw + ".marks.json") as f:
        meta = json.load(f)
    segs = with_boards(recs, segments(recs, meta["marks"]))
    fps, speed = meta["fps"], meta["speed"]
    reader = imageio.get_reader(raw)
    frames = iter(reader)
    try:
        current = next(frames)
    except StopIteration:
        raise RuntimeError(f"{raw} has no frame") from None
    index = 0
    h, w = current.shape[:2]
    if meta.get("spots"):
        spots = {int(a): tuple(p) for a, p in meta["spots"].items()}
    else:
        spots = arm_spots(meta["view"], (w, h)) if meta.get("view") else {}
    plans = next(iter((setup.get("plans") or {}).values()), []) if setup["game"] == "team_build" else []
    kind, more = (FilmPainter, {"folder": os.path.join(os.path.dirname(os.path.abspath(raw)), meta["own_folder"]),
                               "word": seat(setup)}) \
        if meta.get("own_folder") else (Painter, {})
    paint = kind(w, h, arm_colors(setup), spots, TITLES.get(setup["game"], setup["game"]), who_plays(setup), speed,
                 grid=board_shape(setup) if "settings" in setup else None, plans=plans,
                 blind=(setup.get("view") or {}).get("board") == "blind",
                 blocked=(setup.get("scene_config") or {}).get("blocked") or (), **more)
    paint.tags = meta.get("tags") or []
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=7, macro_block_size=8,
                                ffmpeg_log_level="error")
    n, thumbs = 0, []

    def read_to(i):
        nonlocal current, index
        while index < i:
            try:
                current = next(frames)
            except StopIteration:
                return
            index += 1

    try:
        for seg in segs:
            if seg["frames"] is None:
                pic = paint.frame(current, seg)
                for _ in range(max(1, int(round(seg["hold_s"] * fps)))):
                    writer.append_data(pic)
                    n += 1
            else:
                a, b = seg["frames"]
                pic = None
                for i in range(a, b):
                    read_to(i)
                    pic = paint.frame(current, seg, i) if "own" in seg else paint.frame(current, seg)
                    for _ in range(1 + (int(LOOK_HOLD_S * fps) if i == seg.get("shot") else 0)):
                        writer.append_data(pic)
                        n += 1
                    if i == (a + b) // 2 and sheet:
                        thumbs.append(Image.fromarray(pic).resize((pic.shape[1] // 3, pic.shape[0] // 3)))
            if sheet and seg["frames"] is None:
                thumbs.append(Image.fromarray(pic).resize((pic.shape[1] // 3, pic.shape[0] // 3)))
    finally:
        writer.close()
        reader.close()
    if sheet and thumbs:
        tw, th = thumbs[0].size
        cols = 4
        grid = Image.new("RGB", (cols * tw, th * ((len(thumbs) + cols - 1) // cols)), (255, 255, 255))
        for i, t in enumerate(thumbs):
            grid.paste(t, ((i % cols) * tw, (i // cols) * th))
        grid.save(sheet)
    return {"out": out, "frames": n, "video_s": round(n / fps, 1), "segments": len(segs),
            "no_move_turns": sum(1 for s in segs[1:-1] if s["frames"] is None)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--raw", default=None, help="the raw clip (default: <out>_raw.mp4)")
    ap.add_argument("--film", action="store_true", help="first play the game's moves again on the sim arms and film them")
    ap.add_argument("--part", default="1/1", help="with --film: only the k-th of n runs of turns, k/n; no captions yet")
    ap.add_argument("--join", type=int, default=0, help="put this many filmed parts together, then the captions")
    ap.add_argument("--view", default=None, help="with --film: a name from edwin_sim.showcase.VIEWS, or x,y,z,x,y,z")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default=None, help="a PNG with one frame per part of the clip, to check it")
    a = ap.parse_args(argv)
    raw = a.raw or os.path.splitext(a.out)[0] + "_raw.mp4"
    part = tuple(int(x) for x in a.part.split("/"))
    done = film(a.log, raw, a.view, part) if a.film else join(raw, a.join) if a.join else {}
    if done:
        print(json.dumps(done), flush=True)
    if part[1] == 1:
        print(json.dumps(compose(a.log, raw, a.out, a.sheet)))
    if done.get("failed"):                                    # the clip is written, to see why, but it isn't the game
        raise SystemExit(f"{len(done['failed'])} of {done['moves']} moves failed on the arms: {', '.join(done['failed'])}")


if __name__ == "__main__":
    main()
