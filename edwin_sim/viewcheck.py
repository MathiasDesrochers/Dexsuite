"""Checks of the arms' own views (``armview.py``), on boards put on the table without playing them.

    python -m edwin_sim.viewcheck --scene tictactoe --boards 50 --out check.json [--pictures DIR] [--config '{...}']

Per board, for each of the four arms (the others at home): a picture, what it shows, its text, and then
- **seen**: every board place, every piece on the board and the arm's own supply; and the other arms' supplies. A supply
  is the slots that hold a piece when the game starts, full or already emptied, and the pieces still in them. Slots the
  game never uses are listed apart (``unused_slots_not_seen``): written on 28 Dec before the real boards, after a
  rehearsal showed tables with 9 slots for 3 pieces;
- **the seats**: how big the board is in the picture, from seat to seat (the outline of the board's places);
- **the text against the picture**, read a second way that shares nothing with the first: the text's drawing is read
  back mark by mark, each mark's place found from the arm's own words, and the picture's COLOURS looked at there. A piece
  the text names must show its colour on at least 30 % of its outline; a place the text calls empty must have no piece,
  and be free of piece colours on at least half of its patch. In the rack the patch is a disc's outline in that cell,
  and colours seen through it from pieces that stand elsewhere don't count (corrected on 28 Dec, before the real
  boards' check: the first patch lay on the front wall, where a slanted view shows the disc of the row below);
- **the names**: every place in the arm's own words comes back to the same place.
- the view from above by the same rules, on every board;
- once, on the last board: the four arms really look. What each touches (every 5 steps of the sim), how near its joints
  come to Kinova's limits, and the time it adds.

**Jenga** (``--scene jenga``) has its own check, on towers part-way through a game: 0 to 12 blocks taken out below the top
and put on top, only where a layer still stands (its middle block, or both side ones). Per tower and arm: which blocks it
sees (at least half of one of a block's faces shows), which end of each, and how that differs from seat to seat. (Written
before the first picture of a tower.)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time

import numpy as np

from edwin_sim import armview as V

BOARD_KINDS = ("spot", "cell", "column")


# ====================================================================== boards without playing
def random_board(t, seed: int) -> dict:
    """{piece: place}: some of every arm's pieces anywhere they fit (reach and turns don't matter), the rest in supply."""
    rng = random.Random(f"{t.name}:{seed}")
    free = {p: (pl.extra.get("rows", 6) if pl.kind == "column" else 1) for p, pl in t.places.items()
            if pl.kind in BOARD_KINDS and not pl.blocked}
    pieces = [p for p in t.pieces if t.pieces[p].movable]
    rng.shuffle(pieces)
    out = {}
    for pid in pieces[: rng.randint(1, len(pieces))]:
        left = [p for p, n in free.items() if n > 0]
        if not left:
            break
        p = rng.choice(left)
        free[p] -= 1
        out[pid] = p
    return out


def put(t, board: dict):
    """The pieces of ``board`` on their places (a column fills from the bottom, in the order given), the others back
    where the scene was built. No time passes."""
    level, order = {}, {}                       # each piece's height in its column, from the board's own order
    for pid, pl in board.items():
        level[pid] = order[pl] = order.get(pl, -1) + 1
    for pid, (pos, quat) in t._initial.items():
        p = t.pieces[pid]
        if not p.movable:
            continue
        if pid in board:
            pl = t.places[board[pid]]
            if pl.kind == "column":
                g = t.config["c4"]
                a = math.radians(g["angle_deg"]) + math.pi / 2                  # the rack's normal: the disc's axis
                pos = np.r_[pl.xy, g["base_h"] + (level[pid] + 0.5) * g["disc_d"] + 2e-4]
                h = math.sqrt(0.5)                                              # z turned onto (cos a, sin a, 0)
                quat = np.array([h, -h * math.sin(a), h * math.cos(a), 0.0])
            else:
                pos = np.r_[pl.xy, pl.z + (p.size[0] if p.kind == "disc" else p.size[-1]) / 2 + 2e-4]
        p.ent.set_pos(np.asarray(pos))
        p.ent.set_quat(np.asarray(quat))
        p.ent.zero_all_dofs_velocity()


# ====================================================================== towers part-way through a game
def random_tower(j: dict, seed: int, moves: int | None = None) -> tuple[dict, dict]:
    """({(layer, slot): block}, {moved block: (layer, slot)}) after some moves, layers counted from 0."""
    rng = random.Random(f"jenga:{seed}")
    at = {(k, s): f"L{k + 1}{'abc'[s]}" for k in range(j["layers"]) for s in range(3)}
    moved: dict = {}
    for _ in range(rng.randint(0, 12) if moves is None else moves):
        top = max(k for k, _ in at)
        full = top if all((top, s) in at for s in range(3)) else top - 1              # the last whole layer
        can = []
        for (k, s) in at:
            left = {q for q in range(3) if (k, q) in at} - {s}
            if k < full and (1 in left or left == {0, 2}):
                can.append((k, s))
        spot = (top + 1, 0) if full == top else (top, min(q for q in range(3) if (top, q) not in at))
        if not can:
            break
        k = rng.choice(sorted(can))
        pid = at.pop(k)
        at[spot] = pid
        moved[pid] = spot
    return at, moved


def block_pose(j: dict, layer: int, slot: int, top: float):
    """Where a block put on the tower lies: (its middle, its turn). ``top``: how high the tower was built."""
    psi = j["yaw"] + (layer % 2) * math.pi / 2
    perp = np.array([-math.sin(psi), math.cos(psi)])
    xy = np.asarray(j["center"], float) + perp * (slot - 1) * (j["w"] + j["gap"])
    up = layer - j["layers"]                                                  # 0: the first layer above the built ones
    return np.r_[xy, top + (up + 0.5) * j["h"] + 2e-4 * (up + 1)], np.array([math.cos(psi / 2), 0.0, 0.0, math.sin(psi / 2)])


def put_tower(t, moved: dict):
    """The tower as built, with those blocks on top. No time passes."""
    top = max(float(pos[2]) + t.pieces[p].size[2] / 2 for p, (pos, _) in t._initial.items())
    for pid, (pos, quat) in t._initial.items():
        p = t.pieces[pid]
        if pid in moved:
            pos, quat = block_pose(t.config["jenga"], *moved[pid], top)
        p.ent.set_pos(np.asarray(pos))
        p.ent.set_quat(np.asarray(quat))
        p.ent.zero_all_dofs_velocity()


def end_seen(faces: dict):
    """The end of a block that shows (at least half of it): "end+", "end-", or None."""
    return next((e for e in ("end+", "end-") if faces[e] >= V.FACE_SHARE), None)


def tower_check(views, t, a, res):
    """Fills ``res`` with what each seat sees of the towers."""
    import imageio

    order, pairs = sorted(t.arms), {}
    res.update(missed={str(n): {} for n in order}, seen_per_tower={str(n): [] for n in order}, no_end_seen={str(n): 0 for n in order},
               world_seen_per_tower=[], blocks=len(t.pieces), moved=[], pairs=pairs, face_px={})
    for k in range(a.first, a.first + a.boards):
        _, moved = random_tower(t.config["jenga"], k)
        put_tower(t, moved)
        res["moved"].append(len(moved))
        looks = {n: views.look(n, drive=False) for n in order}
        ends = {n: {p: end_seen(f) for p, f in looks[n].faces.items()} for n in order}
        for n in order:
            seen = {p for p in t.pieces if p in looks[n].seen}
            res["seen_per_tower"][str(n)].append(len(seen))
            res["no_end_seen"][str(n)] += sum(e is None for e in ends[n].values())
            for p in set(t.pieces) - seen:
                m = res["missed"][str(n)].setdefault(p, [0, 1.0])
                m[0], m[1] = m[0] + 1, round(min(m[1], looks[n].pieces[p][0]), 2)
        for i, n in enumerate(order):
            for m in order[i + 1:]:
                d = pairs.setdefault(f"{n}-{m}", {"same end": 0, "other end": 0, "seen by one only": 0})
                for p in t.pieces:
                    if (p in looks[n].seen) != (p in looks[m].seen):
                        d["seen by one only"] += 1
                    elif ends[n][p] and ends[m][p]:
                        d["same end" if ends[n][p] == ends[m][p] else "other end"] += 1
        w = views.world_look()
        res["world_seen_per_tower"].append(sum(p in w.seen for p in t.pieces))
        if k == a.first and a.pictures:
            os.makedirs(a.pictures, exist_ok=True)
            for n in order:
                imageio.imwrite(os.path.join(a.pictures, f"{a.scene}_arm{n}.png"), looks[n].rgb)
            imageio.imwrite(os.path.join(a.pictures, f"{a.scene}_world.png"), w.rgb)
        if (k - a.first) % 10 == 0:
            print(f"tower {k}", flush=True)
    from edwin_sim.lookfind import tower_points

    for n in order:                                       # how big the two near sides are in the picture
        _, face = tower_points(t, t.arms[n].base_pos)
        res["face_px"][str(n)] = round(math.sqrt(V.hull_area(V.to_pixels(looks[n].T, face)[0])), 1)
    px = list(res["face_px"].values())
    res["seats_differ_pct"] = round(100 * (max(px) / min(px) - 1), 2)


# ====================================================================== the second reading: colours
HUES = {"red": (345, 18), "orange": (18, 42), "yellow": (42, 70), "green": (90, 165), "blue": (200, 250), "purple": (260, 320)}


def hue_masks(rgb):
    x = rgb.astype(float) / 255
    hi, lo = x.max(-1), x.min(-1)
    d = np.maximum(hi - lo, 1e-9)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = 60 * np.where(hi == r, ((g - b) / d) % 6, np.where(hi == g, (b - r) / d + 2, (r - g) / d + 4))
    vivid = ((hi - lo) / np.maximum(hi, 1e-9) > 0.45) & (hi > 0.15)
    return {n: vivid & ((h >= a) & (h < b2) if a < b2 else (h >= a) | (h < b2)) for n, (a, b2) in HUES.items()}


def share_in(mask, uv):
    """The share of an outline (the hull of ``uv``) that ``mask`` covers; what falls off the picture doesn't count."""
    import cv2

    hull = cv2.convexHull(np.asarray(uv, np.float32))
    img = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(img, [np.round(hull).astype(np.int32)], 1)
    return float((mask & (img > 0)).sum()) / max(1.0, float(cv2.contourArea(hull)))


def read_text(text: str, scene: str, arm: int, config: dict, cols: int, rack: bool) -> dict:
    """{(place, level): mark} of a text's drawing, each place found from the arm's own words."""
    from edwin_game.seats import real_place

    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+(\S(?:\s+\S){%d})(?:\s{2,}.*)?$" % (cols - 1), line)
        if not m:
            continue
        marks = m.group(2).split()
        if all(x.isdigit() for x in marks):
            continue
        for c, mark in enumerate(marks):
            said = f"column {c + 1}" if rack else f"row {m.group(1)}, column {c + 1}"
            out[real_place(scene, arm, said, config), int(m.group(1)) - 1 if rack else 0] = mark
    return out


def elsewhere(t, look):
    """The picture's pixels inside the outline of any piece (a piece in the looked-at cell is reported before)."""
    import cv2

    img = np.zeros(look.rgb.shape[:2], np.uint8)
    for p in t.pieces.values():
        q, z = V.to_pixels(look.T, V.body_points(p))
        if np.all(z > 0.03):
            cv2.fillPoly(img, [np.round(cv2.convexHull(q.astype(np.float32))).astype(np.int32)], 1)
    return img > 0


def against_colours(t, look, text, board) -> list:
    """What the text says and the picture's colours don't."""
    from edwin_game.seats import SEATS

    rack = any(pl.kind == "column" for pl in t.places.values())
    boards = [p for p, pl in t.places.items() if pl.kind in BOARD_KINDS]
    cols = len(boards) if rack else int(round(math.sqrt(len(boards))))
    marks = read_text(text, t.name, look.arm, t.config, cols, rack)
    want = len(boards) * (t.config["c4"]["rows"] if rack else 1)
    bad = [] if len(marks) == want else [f"the text has {len(marks)} places of {want}"]
    hue = hue_masks(look.rgb)
    any_hue = np.any([hue[t.pieces[p].color] for p in board if t.pieces[p].color in hue] or [np.zeros(look.rgb.shape[:2], bool)], 0)
    order = sorted(SEATS)
    taken = elsewhere(t, look) if rack else None
    side = {k: order[(order.index(look.arm) + n) % 4] for k, n in (("Y", 0), ("L", 1), ("A", 2), ("R", 3))}
    team = next((k for k, v in t.teams.items() if look.arm in v), None)
    at: dict = {}
    for pid, pl in board.items():
        at.setdefault(pl, []).append(pid)
    for (place, k), mark in marks.items():
        there = at.get(place, [])
        pid = there[k] if k < len(there) else None
        if mark == "?":
            continue
        if mark in ".#":
            if pid is not None:
                bad.append(f"{place}.{k}: the text says empty, but {pid} stands there")
            uv, _ = V.to_pixels(look.T, V.disc_in_cell(t, place, k) if rack else V.footprint(t, t.places[place]))
            if share_in(any_hue & ~taken if rack else any_hue, uv) > 0.5:
                bad.append(f"{place}.{k}: the text says empty, the picture shows a piece's colour")
            continue
        if pid is None:
            bad.append(f"{place}.{k}: the text says {mark}, nothing stands there")
            continue
        p = t.pieces[pid]
        whose = p.team == team if mark == "X" else p.team not in (team, None) if mark == "O" else p.owner == side.get(mark)
        if not whose:
            bad.append(f"{place}.{k}: the text says {mark}, but {pid} stands there")
        uv, _ = V.to_pixels(look.T, V.body_points(p))
        s = share_in(hue[p.color], uv)
        if s < V.PIECE_SHARE:
            bad.append(f"{place}.{k}: the text names {pid}, only {100 * s:.0f} % of it is {p.color} in the picture")
    return bad


def against_supplies(t, look, text, board) -> list:
    """What the text says of the supply slots and the table or the picture's colours don't: every slot is either named as
    holding a piece (it does, and its colour is in the picture), or as out of view (it is), or left out (then it's empty)."""
    from edwin_game.seats import who

    lines, bad = text.splitlines(), []
    at = {pl: pid for pid, pl in board.items()}
    at.update({pc_at: pid for pid, pc_at in V.where(t).items() if pc_at in t.places and t.places[pc_at].kind == "slot"})
    hue = hue_masks(look.rgb)
    hidden = next((x for x in lines if x.startswith("Not in your view: ")), "")
    for a, slots in V.slots_of(t, look.arm).items():
        name = "Your supply," if a == look.arm else f"The supply of {who(look.arm, a)},"
        whose = "your own supply" if a == look.arm else f"the supply of {who(look.arm, a)}"
        line = next((x for x in lines if x.startswith(name)), None)
        has = {int(x) for x in re.findall(r"\d+", line.split(": ", 1)[1])} if line else set()
        m = re.search(r"slots? ([\d, ]+) of " + re.escape(whose), hidden)
        out = set(range(1, len(slots) + 1)) if f"all of {whose}" in hidden else \
            {int(x) for x in m.group(1).split(", ")} if m else set()
        for k, s in enumerate(slots, 1):
            pid = at.get(s)
            if k in has and k in out:
                bad.append(f"{s}: the text says both a piece and out of view")
            elif k in out:
                if s in look.seen:
                    bad.append(f"{s}: the text says out of view, the camera shows it")
            elif k in has:
                if pid is None:
                    bad.append(f"{s}: the text says a piece, nothing stands there")
                elif share_in(hue[t.pieces[pid].color], V.to_pixels(look.T, V.body_points(t.pieces[pid]))[0]) < V.PIECE_SHARE:
                    bad.append(f"{s}: the text names a piece, the picture doesn't show {pid}'s colour")
            elif pid is not None:
                bad.append(f"{s}: the text says nothing of {pid}, which stands there")
    return bad


# ====================================================================== the run
def board_px(t, look) -> list:
    """The board's size in the picture: [width, height, sqrt of the area] in pixels, from the outline of its places."""
    if any(pl.kind == "column" for pl in t.places.values()):
        pts = np.concatenate([c.reshape(-1, 3) for c in V.rack_cells(t, look.T[:3, 3]).values()])
    else:
        pts = np.concatenate([V.footprint(t, pl) for pl in t.places.values() if pl.kind in BOARD_KINDS])
    uv, _ = V.to_pixels(look.T, pts)
    w, h = uv.max(0) - uv.min(0)
    return [round(float(w), 1), round(float(h), 1), round(math.sqrt(V.hull_area(uv)), 1)]


def drive_check(views, t, res):
    """The arms really look, once per seat: what each touches, how near its joints come to the limits, the time."""
    res["look_seconds"], res["look_touches"], res["look_limit_deg"] = {}, {}, {}
    for n in t.players:
        arm, seen, near = t.arms[t.arm_of(n)], set(), [180.0]

        def watch(step, arm=arm):
            if step % 5 == 0:
                seen.update(t.world.touching(arm.ent))
                if t.robot == "gen3_lite":
                    from edwin_sim.gen3lite import GUIDE_LIMIT_DEG

                    near[0] = min(near[0], float(np.min(GUIDE_LIMIT_DEG - np.abs(np.degrees(arm.q())))))

        t.world.recorders.append(watch)
        res["look_seconds"][str(n)] = views.look(n).seconds
        t.world.recorders.remove(watch)
        res["look_touches"][str(n)], res["look_limit_deg"][str(n)] = sorted(seen), round(near[0], 1)


def save(res, out, t0):
    res["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--boards", type=int, default=50)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--robot", default="gen3_lite")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pictures", default=None, help="a folder for the first board's pictures and texts")
    ap.add_argument("--drive", action="store_true", help="also time the four real looks")
    a = ap.parse_args()

    import imageio

    from edwin_game import seats
    from edwin_sim.scene import Table

    t0 = time.time()
    views = V.Views()
    t = Table.build(a.scene, robot=a.robot, before_build=views.before_build, **json.loads(a.config))
    print(f"built, {time.time() - t0:.0f} s", flush=True)
    if "jenga" in t.config:
        res = {"scene": a.scene, "robot": views.robot, "config": a.config, "boards": a.boards, "pictures": 4 * a.boards}
        tower_check(views, t, a, res)
        if a.drive:
            drive_check(views, t, res)
        save(res, a.out, t0)
        print(json.dumps({k: v for k, v in res.items() if k != "missed"}))
        return
    res = {"scene": a.scene, "robot": views.robot, "config": a.config, "boards": a.boards, "pictures": 4 * a.boards,
           "missed": {}, "others_supply_seen": [], "text_wrong": [], "names_wrong": [], "board_px": {}, "partly": {},
           "unused_slots_not_seen": {}, "world_not_seen": {}}
    start = {t.piece_place(p) for p in t.pieces if t.pieces[p].movable}
    slots = {n: [p for p, pl in t.places.items() if pl.kind == "slot" and pl.owner == n and p in start] for n in t.players}
    unused = {n: [p for p, pl in t.places.items() if pl.kind == "slot" and pl.owner == n and p not in start] for n in t.players}
    for n in t.players:
        for p in t.places:
            try:
                back = seats.real_place(a.scene, n, seats.own_name(a.scene, n, p, t.config), t.config)
            except ValueError as e:
                back = str(e)
            if back != p:
                res["names_wrong"].append([n, p, back])
    for k in range(a.first, a.first + a.boards):
        board = random_board(t, k)
        put(t, board)
        found = V.where(t)
        wrong = {p: found[p] for p in board if found[p] != board[p]}
        if wrong:
            res["text_wrong"].append(f"board {k}: put wrong: {wrong}")
        for n in t.players:
            look = views.look(n, drive=False)
            need = [p for p, pl in t.places.items() if pl.kind in BOARD_KINDS] + list(board) + slots[n] \
                + [p for p, pc in t.pieces.items() if pc.owner == n and p not in board and pc.movable]
            for i in need:
                s, ok = {**look.pieces, **look.places}[i]
                if not ok:
                    m = res["missed"].setdefault(str(n), {}).setdefault(i, [0, 1.0])
                    m[0] += 1
                    m[1] = round(min(m[1], s), 2)
            res["unused_slots_not_seen"][str(n)] = [p for p in unused[n] if p not in look.seen]
            other = [p for m in t.players if m != n for p in slots[m]]
            res["others_supply_seen"].append([n, sum(p in look.seen for p in other), len(other)])
            text = views.own_text(look)
            res["text_wrong"] += [f"board {k}, arm {n}: {b}" for b in
                                  against_colours(t, look, text, board) + against_supplies(t, look, text, board)]
            res["board_px"][str(n)] = board_px(t, look)
            if a.pictures and k == a.first:
                os.makedirs(a.pictures, exist_ok=True)
                imageio.imwrite(os.path.join(a.pictures, f"{a.scene}_arm{n}.png"), look.rgb)
                with open(os.path.join(a.pictures, f"{a.scene}_arm{n}.txt"), "w") as f:
                    f.write(text + "\n\n" + json.dumps(look.report(), indent=1) + "\n")
        w = views.world_look()
        for i, v in {**w.pieces, **w.places}.items():
            if not v[1] and i not in sum(unused.values(), []):
                res["world_not_seen"][i] = res["world_not_seen"].get(i, 0) + 1
        if k == a.first:
            if a.pictures:
                imageio.imwrite(os.path.join(a.pictures, f"{a.scene}_world.png"), w.rgb)
        if (k - a.first) % 10 == 0:
            print(f"board {k}, {time.time() - t0:.0f} s", flush=True)
    if a.drive:
        drive_check(views, t, res)
    size = np.array([v[2] for v in res["board_px"].values()])
    res["seats_differ_pct"] = round(100 * float(size.max() / size.min() - 1), 2)
    seen = np.array([x[1:] for x in res.pop("others_supply_seen")], float)
    res["others_supply_seen_share"] = round(float(seen[:, 0].sum() / max(1.0, seen[:, 1].sum())), 3)
    res["n_text_wrong"] = len(res["text_wrong"])
    res["text_wrong"] = res["text_wrong"][:40]
    save(res, a.out, t0)
    print(json.dumps({k: v for k, v in res.items() if k != "text_wrong"}))
    print("\n".join(res["text_wrong"][:12]))


if __name__ == "__main__":
    main()
