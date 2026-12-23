"""Captions on a game's clip: per move the arm, its colour and the move, and one short line of that arm's own private
reasoning, in a panel under the video (nothing covers the board), beside a flat drawing of the board as the game has it
(the move under way ringed).

    python -m edwin_game.clip <game log.jsonl> --raw <clip>_raw.mp4 --out <clip>.mp4 [--sheet sheet.png]

The raw clip and its ``<raw>.marks.json`` (which frames are which turn) come from ``run --backend sim --record-dir``
or ``replay --record``. Frames are read and written one at a time, never kept in memory. A turn with no move gets a
still moment that says so; the end card gives the result.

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


def place_words(game: str, to: str) -> str:
    if game == "connect4" and re.fullmatch(r"c\d", to or ""):
        return f"column {to[1:]}"
    return f"{'spot' if game == 'team_build' else 'cell'} {to}"


def who_plays(setup: dict) -> str:
    agents = list(setup["agents"].values())
    blind = (setup.get("view") or {}).get("board") == "blind"
    if all(a["kind"] == "claude" for a in agents):
        models = sorted({MODEL_NAMES.get(a.get("model", ""), a.get("model", "Claude")) for a in agents})
        line = f"Each arm is its own {' or '.join(models)}. No messages between arms."
    elif any(a["kind"] == "claude" for a in agents):
        line = "Language model agents and scripted ones. No messages between arms."
    else:
        line = "Scripted agents (a test): no language model."
    return line + (" Blind: no arm sees the board." if blind else "")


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
        return "Game stopped", (f"Arm {asked['arm']}'s piece did not get to "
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
    setup = recs[0]
    colors = arm_colors(setup)
    by_key = {m["key"]: m for m in marks}
    teams = " · ".join(f"Team {k} ({colors[v[0]][0]}): arms {', '.join(map(str, v))}" for k, v in setup["teams"].items()
                       if v[0] in colors) if setup["game"] != "team_build" else \
        "Arms " + " and ".join(str(a) for a in sorted(int(x) for x in setup["agents"])) + " are one team"
    told = [int(a) for a, v in (setup.get("secret") or {}).items() if v is not None]
    if setup["game"] == "team_build" and len(told) == 1:
        teams += f". Only arm {told[0]} is told which shape to build"
    out = [{"frames": None, "hold_s": INTRO_S, "arm": None, "head": TITLES.get(setup["game"], setup["game"]),
            "line": teams, "count": ""}]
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
        head = f"Arm {arm} · {name}"
        count = f"turn {r['turn'] + 1}"
        if r.get("result") in ("moved", "arm_failed"):
            m = by_key.get(f"turn:{r['turn']}")
            if not m:
                continue
            head += f" · {place_words(setup['game'], r['move']['to'])}"
            line = reason_of(r)
            if r.get("result") == "arm_failed":
                head += " · the arm didn't make it"
            out.append({"frames": [m["from"], m["to"]], "hold_s": 0, "arm": arm, "head": head, "line": line,
                        "count": count, "quote": bool(line),
                        "to": r["move"]["to"] if r["result"] == "moved" else None})
        else:
            last = r["attempts"][-1] if r.get("attempts") else None
            asked = last and last["action"].get("to")
            why = re.sub(r"column c(\d)", r"column \1", r.get("why", ""))
            line = (f"chose {place_words(setup['game'], asked)}: {why}" if asked else why) or "no answer"
            out.append({"frames": None, "hold_s": NO_MOVE_S, "arm": arm, "head": head + " · no move", "line": line,
                        "count": count})
    head, line = result_text(recs)
    out.append({"frames": None, "hold_s": END_S, "arm": None, "head": head, "line": line, "count": ""})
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
                 grid: tuple[int, int] | None = None, plans: list | None = None, blind: bool = False):
        self.w, self.h, self.colors, self.spots = width, height, colors, spots
        self.grid, self.plans, self.blind = grid, plans or [], blind
        self.k = width / 1280.0
        self.panel = int(math.ceil(PANEL_H * self.k / 8.0)) * 8
        self.title, self.subtitle = title, subtitle
        self.speed = f"{speed:g}× speed" if abs(speed - 1) > 1e-6 else "real time"
        self.f = {"title": font("bold", 26 * self.k), "small": font("plain", 21 * self.k),
                  "head": font("bold", 38 * self.k), "line": font("italic", 27 * self.k),
                  "arm": font("bold", 24 * self.k), "tiny": font("plain", 15 * self.k)}

    def frame(self, video, seg: dict):
        import numpy as np
        from PIL import Image, ImageDraw

        k = self.k
        img = Image.new("RGB", (self.w, self.h + self.panel), BG)
        img.paste(Image.fromarray(np.asarray(video)[:, :, :3]), (0, 0))
        d = ImageDraw.Draw(img)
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
        d.text((pad, y0 + 50 * k), self.subtitle, font=self.f["small"], fill=GREY)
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
    spots = arm_spots(meta["view"], (w, h)) if meta.get("view") else {}
    plans = next(iter((setup.get("plans") or {}).values()), []) if setup["game"] == "team_build" else []
    paint = Painter(w, h, arm_colors(setup), spots, TITLES.get(setup["game"], setup["game"]), who_plays(setup), speed,
                    grid=board_shape(setup) if "settings" in setup else None, plans=plans,
                    blind=(setup.get("view") or {}).get("board") == "blind")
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
                    pic = paint.frame(current, seg)
                    writer.append_data(pic)
                    n += 1
                    if i == (a + b) // 2 and sheet:
                        thumbs.append(Image.fromarray(pic).resize((w // 3, pic.shape[0] // 3)))
            if sheet and seg["frames"] is None:
                thumbs.append(Image.fromarray(pic).resize((w // 3, pic.shape[0] // 3)))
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
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default=None, help="a PNG with one frame per part of the clip, to check it")
    a = ap.parse_args(argv)
    print(json.dumps(compose(a.log, a.raw, a.out, a.sheet)))


if __name__ == "__main__":
    main()
