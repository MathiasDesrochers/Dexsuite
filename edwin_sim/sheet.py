"""One picture sheet of a board: the table from above in the middle, and around it what each arm sees from its seat.

    python -m edwin_sim.sheet --scene tictactoe --seed 3 --out sheet.png [--board '{"X1": "B2", ...}'] [--config '{...}']

Each arm's picture sits on that arm's side of the table: arm 3 on top, arm 1 at the bottom, 2 on the left, 4 on the
right, all of the same board. Each is as the camera took it, up is away from that arm. ``compose`` needs only the
pictures, so it also works on real ones.
"""

from __future__ import annotations

import argparse
import json
import os

TITLES = {"shape": "Shape game", "tictactoe": "Tic-tac-toe, 3 x 3", "tictactoe4": "Tic-tac-toe, 4 x 4",
          "connect4": "Connect Four", "jenga": "Jenga", "jenga_leaning": "Jenga, leaning tower"}
PIC, GAP, MARGIN, BAR = (1280, 720), 40, 48, 76          # px: one arm's picture, between things, the edge, a name bar
MID = 1280                                               # the view from above, square
BG, INK, GREY, LINE = (247, 247, 245), (28, 30, 34), (104, 108, 116), (206, 208, 212)
FONTS = {"bold": ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/segoeuib.ttf"],
         "plain": ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/segoeui.ttf"]}


def font(style, size):
    from PIL import ImageFont

    for p in FONTS[style]:
        if os.path.exists(p):
            return ImageFont.truetype(p, int(size))
    return ImageFont.load_default(size=int(size))


def size() -> tuple[int, int]:
    return (2 * MARGIN + 2 * PIC[0] + MID + 2 * GAP, 2 * MARGIN + 2 * (PIC[1] + BAR) + MID + BAR + 2 * GAP)


def compose(world, own: dict, colours: dict, teams: dict | None, title: str, note: str = ""):
    """The sheet. ``world``: the picture from above, ``own``: {arm: its picture}, ``colours``: {arm: (name, rgb)}."""
    from PIL import Image, ImageDraw

    W, H = size()
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    cx, cy = W // 2, H // 2
    top, bottom = MARGIN, H - MARGIN - PIC[1] - BAR
    mid_y = cy - (PIC[1] + BAR) // 2
    spot = {3: (cx - PIC[0] // 2, top), 1: (cx - PIC[0] // 2, bottom), 2: (MARGIN, mid_y), 4: (W - MARGIN - PIC[0], mid_y)}
    name, small, big = font("bold", 48), font("plain", 40), font("bold", 92)

    def bar(x, y, w, rgb, text, right):
        dark = sum(rgb) < 460
        d.rectangle([x, y, x + w, y + BAR], fill=rgb)
        d.text((x + 24, y + BAR // 2), text, font=name, fill=(255, 255, 255) if dark else INK, anchor="lm")
        d.text((x + w - 24, y + BAR // 2), right, font=small, fill=(255, 255, 255) if dark else INK, anchor="rm")

    team = {a: k for k, v in (teams or {}).items() for a in v}
    for a, (x, y) in spot.items():
        cname, rgb = colours[a]
        bar(x, y, PIC[0], rgb, f"What arm {a} sees", f"team {team[a]}, {cname}" if a in team else cname)
        im.paste(Image.fromarray(own[a]).convert("RGB").resize(PIC, Image.LANCZOS), (x, y + BAR))
        d.rectangle([x, y, x + PIC[0] - 1, y + BAR + PIC[1] - 1], outline=rgb, width=6)
    x, y = cx - MID // 2, cy - (MID + BAR) // 2
    bar(x, y, MID, (52, 56, 64), "The table from above", "no arm sees this")
    im.paste(Image.fromarray(world).convert("RGB").resize((MID, MID), Image.LANCZOS), (x, y + BAR))
    d.rectangle([x, y, x + MID - 1, y + BAR + MID - 1], outline=(52, 56, 64), width=6)
    r = 46                                                 # whose side is whose: the arm's number, in its colour
    mx, my, far = x + MID // 2, y + BAR + MID // 2, MID // 2 - r - 22
    for a, (ux, uy) in {1: (0, 1), 2: (-1, 0), 3: (0, -1), 4: (1, 0)}.items():
        rgb, (px, py) = colours[a][1], (mx + ux * far, my + uy * far)
        d.ellipse([px - r, py - r, px + r, py + r], fill=rgb, outline=(255, 255, 255), width=8)
        d.text((px, py), str(a), font=font("bold", 58), fill=INK if sum(rgb) > 450 else (255, 255, 255), anchor="mm")

    # the title and the key in the free corners
    d.text((MARGIN + 8, MARGIN + 4), title, font=big, fill=INK)
    room = cx - PIC[0] // 2 - MARGIN - GAP - 8
    paragraph(d, (MARGIN + 8, MARGIN + 136), "One moment of one game, seen five ways. Each arm has a camera on its hand and "
              "looks at the board from its own seat.", font("plain", 46), room, GREY)
    if note:
        paragraph(d, (MARGIN + 8, H - MARGIN - 330), note, font("plain", 46), room, GREY)
    return im


def paragraph(d, at, text, f, width, fill):
    x, y = at
    line = ""
    for w in text.split() + [None]:
        more = f"{line} {w}".strip() if w else None
        if w is None or d.textlength(more, font=f) > width:
            d.text((x, y), line, font=f, fill=fill)
            y += int(f.size * 1.36)
            line = w or ""
        else:
            line = more
    return y


def arm_colours(t) -> dict:
    """{arm: (colour name, rgb)}: the colour of that arm's own pieces."""
    L, out = t.L, {}
    for a in t.arms:
        c = next((p.color for p in t.pieces.values() if p.owner == a), None)
        if c is None:                                      # Jenga: nobody owns a block
            team = next((k for k, v in t.teams.items() if a in v), None)
            c = L.TEAM_COLORS.get(team, L.ARM_COLORS[a])
        out[a] = (c, tuple(int(255 * v) for v in L.COLORS[c]))
    return out


def sheet(views, title=None, note="", drive=False):
    """The sheet of the table as it stands. ``drive``: the arms really go to their look poses."""
    t = views.t
    own = {a: views.look(a, drive=drive).rgb for a in t.arms}
    c = arm_colours(t)
    team_game = any(p.team for p in t.pieces.values())
    return compose(views.world_picture(), own, c, t.teams if team_game else None, title or TITLES.get(t.name, t.name), note)


def moment(log: str, after: int):
    """A finished game's board after so many moves: (scene, its config, {piece: place}, a line saying which moment)."""
    with open(log, encoding="utf8") as f:
        recs = [json.loads(x) for x in f]
    setup = recs[0]
    turns = [r for r in recs if r["type"] == "turn" and r.get("result") == "moved"]
    moves = list(setup.get("setup_moves", [])) + [r["move"] for r in turns]
    board = {m["piece"]: m["to"] for m in moves[:len(moves) - len(turns) + after]}
    nxt = f", then it's arm {turns[after]['arm']}'s turn" if after < len(turns) else ": the end"
    more = {"connect4": " The rack's two clear walls aren't drawn."}.get(setup["scene"], "")
    if setup["game"] == "team_build":
        who = " and ".join(str(a) for a in sorted(int(a) for a in setup["agents"]))
        more = f" Arms {who} are one team. Violet: the two shapes they may build."
    n = len((setup["scene_config"] or {}).get("blocked") or ())
    if n:
        more += f" Dark: {'a blocked cell' if n == 1 else f'{n} blocked cells'}, nobody plays there."
    return setup["scene"], setup["scene_config"], board, f"A scripted game after {after} moves{nxt}.{more}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene")
    ap.add_argument("--log", default=None, help="a finished game's log (edwin_game) instead of --scene, with --after")
    ap.add_argument("--after", type=int, default=0, help="with --log: the board after so many moves")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="a random board")
    ap.add_argument("--board", default=None, help="this board instead: {piece: place}, a column from the bottom up")
    ap.add_argument("--config", default="{}")
    ap.add_argument("--robot", default="gen3_lite")
    ap.add_argument("--note", default="")
    ap.add_argument("--single", action="store_true", help="also save the five pictures alone, full size")
    a = ap.parse_args()
    import imageio

    from edwin_sim.armview import Views
    from edwin_sim.scene import Table
    from edwin_sim.viewcheck import put, put_tower, random_board, random_tower

    v, note = Views(), a.note
    if a.log:
        scene, config, board, when = moment(a.log, a.after)
        note = note or when
        t = Table.build(scene, before_build=v.before_build, **config)
    else:
        t = Table.build(a.scene, robot=a.robot, before_build=v.before_build, **json.loads(a.config))
        board = json.loads(a.board) if a.board else {} if "jenga" in t.config else random_board(t, a.seed)
    if "jenga" in t.config:
        _, moved = random_tower(t.config["jenga"], a.seed)
        put_tower(t, moved)
        note = note or f"A tower after {len(moved)} moves."
    else:
        put(t, board)
    im = sheet(v, note=note)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    im.save(a.out)
    if a.single:
        stem = os.path.splitext(a.out)[0]
        for n in t.arms:
            imageio.imwrite(f"{stem}_arm{n}.png", v.look(n, drive=False).rgb)
        imageio.imwrite(f"{stem}_world.png", v.world_picture())
    print(json.dumps({"out": a.out, "size": im.size}))


if __name__ == "__main__":
    main()
