"""Every cube back in its own pocket, from what the cameras see now: no memory of a game, no file from the run before.

    ./edwin reset                # it looks, and says what it would do. Nothing moves
    ./edwin reset --go           # the same, then it waits for Enter, and the arms do it
    ./edwin reset --go --yes     # without waiting; where only a person can help, it stops and says so

1. An arm that was stopped in the middle of a move is brought back first (``mend.py``).
2. Every arm that waits takes its photo, arm 1's camera too if it's placed. One photo shows the whole table.
3. Before anything moves: is there colour where no pocket is (``loose``)? A cube on the grid's edge, across two pockets, on the sheet. And is there a
   pocket nobody can read? Then it says where, keeps the photo with a ring around it, and waits for somebody to put it right.
4. Who goes where, in as few moves as there can be (``steps``): an orange cube is home in any pocket of rows 2 and 3, a blue one in rows 4 and 1. Where no
   arm reaches both pockets, or the cubes stand in each other's places, one goes over a free cell.
5. One move at a time, then it looks again and says what's home.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np

from edwin_real import boardfind, eye, fingers, home_folder, look, mend, partgrid
from edwin_real.guards import Refused
from edwin_real.table import HANDS, RealTable, Setup, colour_of, name_cubes, put_together
from fourarms import arm as A
from fourarms import board as B
from fourarms import plan
from fourarms.tables import TableStopped

ROWS = {"orange": (2, 3), "blue": (4, 1)}
A_MOVE = 35.0              # s: what one takes at speed 3, more or less, its photo too, to say how long it will be
PAPER = 340.0, 299.0, 520.0                                       # mm: the sheet: how far it goes each way from the middle, and over its cut corners (sheet.py)
EDGE = 22.0                # mm of it not looked at: wood has an orange cube's colour
AROUND = 4.0               # mm: colour that near a standing cube is that cube's
LEAST = 130.0              # mm2 of colour: less is no cube
ROOM = 2.0, 2.5            # mm: a cube that stands well may still show its colour that far outside its outline, and not that far inside it (play, bevels)
CROOKED = 60.0             # mm2 more than that, outside and inside together: it stands crooked. On drawn pictures: 1 at most when it stands well,
#                            75 and more with one side up on the grid (7 mm higher, the least there is), by every camera
TOP = 2.5                  # mm: where the plastic has a cube's colour, nothing is told so near to its flat top
STRETCH = 37.0, 7.0        # mm: half of a piece of rib between two pockets' corners: longer than two cubes. All in a cube's colour: it's the plastic's
TRIES = 60                 # so many ways of sharing out the pockets are looked at, where cubes stand in each other's places


# ---- colour where no pocket is ---------------------------------------------------------------------------------------------
@dataclass
class Loose:
    """Something of a cube's colour that no cube standing in a pocket explains."""

    colour: str
    at: tuple                  # mm, on the board
    seat: int                  # whose photo shows it best
    spot: tuple                # (column, row, radius) in that photo
    size: float = 0.0          # mm2

    def near(self) -> tuple:
        k = min(B.POCKETS, key=lambda p: math.dist(B.POCKETS[p], self.at))
        return k, math.dist(B.POCKETS[k], self.at)

    def words(self) -> str:
        k, off = self.near()
        a = f"{'an' if self.colour == 'orange' else 'a'} {self.colour} cube"
        if off < 8:
            return f"{a} stands crooked in {k}"
        dx, dy = np.subtract(self.at, B.POCKETS[k])
        side = (1 if dx > 0 else 4) if abs(dx) > abs(dy) else (3 if dy > 0 else 2)
        return f"{a} lies beside {k}, {off:.0f} mm from its middle, toward arm {side}"


def _outline(found: boardfind.Found, size: tuple, at, more: float, low: float = 0.0) -> list:
    """[(column, row)]: the outline of a cube that stands at ``at`` (mm), ``more`` mm bigger all around, from ``low`` mm over the table up."""
    h = B.CUBE / 2 + more
    pts = np.array([[at[0] + i * h, at[1] + j * h, z] for i in (-1, 1) for j in (-1, 1) for z in (low, B.CUBE + more)]) / 1000
    uv = boardfind.project(found.T, boardfind.focal(found.fov, size[1]), pts, size, np.asarray(found.lens) * size[1] / found.size[1])[0]
    return [tuple(q) for q in uv[_edge(uv)]]


def _edge(pts) -> np.ndarray:
    from scipy.spatial import ConvexHull

    return ConvexHull(pts).vertices


def _on_paper(found: boardfind.Found, size: tuple) -> tuple:
    """(x, y) (mm) of each pixel's place on the sheet: two pictures of numbers."""
    h = found.T[:3, :3] @ np.diag([1.0, -1.0, -1.0])               # the camera's axes: x right, y down, z forward
    f, lens = boardfind.focal(found.fov, size[1]), np.asarray(found.lens) * size[1] / found.size[1]
    u, v = np.meshgrid((np.arange(size[0]) + 0.5 - size[0] / 2 - lens[0]) / f, (np.arange(size[1]) + 0.5 - size[1] / 2 - lens[1]) / f)
    d = h @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    k = np.where(d[2] < -1e-6, -found.T[2, 3] / np.where(d[2] < -1e-6, d[2], -1), np.nan)
    return tuple((1000 * (found.T[i, 3] + k * d[i])).reshape(size[1], size[0]) for i in (0, 1))


def _flat(found, size, corners, z: float) -> list:
    """[(column, row)] of places (mm) on the board, ``z`` mm over the table."""
    pts = np.array([[x, y, z] for x, y in corners]) / 1000
    uv = boardfind.project(found.T, boardfind.focal(found.fov, size[1]), pts, size, np.asarray(found.lens) * size[1] / found.size[1])[0]
    return [tuple(q) for q in uv]


def coloured_plastic(photo, hue, free, parts: str = partgrid.WHOLE) -> dict:
    """{1 orange, 2 blue: where in the photo plastic of that colour is}. On 1 Jan 2027 one of the grid's pieces was printed partly in orange, like the cubes.
    ``hue``: ``boardfind.colours``; ``free``: f([(column, row)]) -> where neither a standing cube nor the hand hides it. With its walls, and ``TOP`` mm more."""
    from PIL import Image, ImageDraw

    found, size, h, high = photo.found, (hue.shape[1], hue.shape[0]), B.PITCH / 2, B.GRID_HIGH
    im, out, arm, like = Image.new("L", size), B.GRID["outline"]["out"] + TOP, B.GRID["outline"]["arm"] + TOP, {}
    draw = ImageDraw.Draw(im)
    for n, p in enumerate(partgrid.WHOLE, 1):
        for x0, y0, x1, y1 in () if p not in parts else ((-h, -h, h, h),) if p == partgrid.MIDDLE else ((-out, h, h, arm), (-arm, h, h, out)):
            c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            for _ in range(partgrid.WHOLE.index(p) % 4):
                c = [(y, -x) for x, y in c]                          # the next piece is this one turned clockwise
            for z in (0, high):
                draw.polygon(_flat(found, size, c, z), fill=n)
    holes = []
    for half, z in ((B.POCKET_MOUTH / 2 - TOP, high), (B.POCKET_LOW / 2 - TOP / 2, 0)):                              # what's seen of the paper in a pocket
        holes.append(Image.new("1", size))
        for x, y in B.POCKETS.values():
            ImageDraw.Draw(holes[-1]).polygon(_flat(found, size, [(x + i * half, y + j * half) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], z), fill=1)
    piece = np.asarray(im)
    along, across = (v.ravel() for v in np.meshgrid(np.linspace(-STRETCH[0], STRETCH[0], 25), np.linspace(-STRETCH[1], STRETCH[1], 5)))
    for a in (-120, -60, 0, 60, 120):                                # the ribs, from one corner between pockets to the next, both ways
        for b in (-150, -90, -30, 30, 90, 150):
            for xy in (np.c_[a + along, b + across], np.c_[b + across, a + along]):
                uv = np.array(_flat(found, size, xy, high)).astype(int)
                uv = uv[((uv >= 0) & (uv < size)).all(1)]
                uv = uv[(piece[uv[:, 1], uv[:, 0]] > 0) & free(uv)]
                if len(uv) > 0.6 * along.size:
                    for n in (1, 2):
                        if (hue[uv[:, 1], uv[:, 0]] == n).mean() > 0.95:
                            like.setdefault(n, {5}).update(np.unique(piece[uv[:, 1], uv[:, 0]]).tolist())                 # 5: the middle pocket comes with one of them
    photo.odd = "".join(p for k, p in enumerate(partgrid.PIECES, 1) if any(k in which for which in like.values()))
    return {n: np.isin(piece, [*which]) & ~(np.asarray(holes[0]) & np.asarray(holes[1])) for n, which in like.items()}


def loose(photo, lids=(), parts: str = partgrid.WHOLE) -> list:
    """What this photo shows in a cube's colour where no standing cube explains it: [``Loose``]. ``parts``: the grid's pieces that lie there."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    rgb, found = np.asarray(photo.rgb), photo.found
    size = (rgb.shape[1], rgb.shape[0])
    hue, (x, y) = boardfind.colours(rgb), _on_paper(found, size)
    wide, high, cut = PAPER
    with np.errstate(invalid="ignore"):
        paper = (np.abs(x) < wide - EDGE) & (np.abs(y) < high - EDGE) & (np.abs(x) + np.abs(y) < cut - 1.4 * EDGE)
    known = Image.new("1", size)
    draw = ImageDraw.Draw(known)
    for p, colour in photo.seen.items():
        if colour and p not in lids:
            draw.polygon(_outline(found, size, B.POCKETS[p], AROUND), fill=1)
    out, scale = [], float(np.sqrt(np.abs(np.linalg.det(_scale(found, size)))))                             # px a mm, in the middle
    hand = fingers.hidden(1.0 if photo.seat == eye.SEAT else look.OPEN, tilt=A.STRAIGHT if photo.seat == eye.SEAT else A.LEANING)
    known = np.asarray(known)
    rest, plastic = paper & ~known, coloured_plastic(photo, hue, lambda uv: ~known[uv[:, 1], uv[:, 0]] & ~hand(uv, size), parts)
    for n, colour in enumerate(boardfind.HUES, 1):
        on_it = plastic.get(n)
        spots = ndimage.binary_opening((hue == n) & (rest if on_it is None else rest & ~on_it), iterations=max(1, round(size[1] / 720)))
        labels, many = ndimage.label(ndimage.binary_dilation(spots, iterations=2) & (hue == n) & rest if on_it is None else
                                     ndimage.binary_dilation(spots, iterations=round(13 * scale)))                        # what shows of a cube on both sides of a rib is one
        if on_it is not None:
            labels = labels * spots
        for k in range(1, many + 1):
            r, c = np.nonzero(labels == k)
            mine = ~hand(np.c_[c, r], size)
            area = mine.sum() / scale ** 2
            if area < LEAST:
                continue
            r, c = r[mine], c[mine]
            middle = found.T[:3, 3] + 0.0
            on = np.array([np.median(x[r, c]), np.median(y[r, c])])                                       # on the sheet; what it's of is about 17 mm up, nearer to the camera
            on = on + (1000 * middle[:2] - on) * (B.CUBE / 2) / (1000 * middle[2])
            out.append(Loose(colour, (float(on[0]), float(on[1])), photo.seat, (float(c.mean()), float(r.mean()), float(0.7 * max(np.ptp(c), np.ptp(r)) + 12)), float(area)))
    return out + _crooked(photo, lids, hue, size, plastic)


def _scale(found, size) -> np.ndarray:
    """(2, 2): px for a mm on the sheet's middle, each way."""
    p = boardfind.project(found.T, boardfind.focal(found.fov, size[1]), np.array([[0, 0, 0], [.001, 0, 0], [0, .001, 0]], float), size)[0]
    return p[1:] - p[0]


def _crooked(photo, lids, hue, size, plastic: dict) -> list:
    """Cubes that are in their pocket and don't stand flat in it: their colour shows well outside the outline they should have, or something else well
    inside it. Dark is neither: a cube's own shadow side may be. Nor is plastic of a cube's colour (``plastic``)."""
    from PIL import Image, ImageDraw

    found, lens = photo.found, 1000 * photo.found.T[:3, 3]
    full = sorted((p for p, c in photo.seen.items() if c and p not in lids), key=lambda p: -math.dist((*B.POCKETS[p], B.CUBE / 2), lens))          # the nearest last: it hides the others
    colour = {p: 1 + list(boardfind.HUES).index(photo.seen[p]) for p in full}
    more, less = ROOM

    def painted(grown: float, low: float, value) -> np.ndarray:
        im = Image.new("L", size)
        d = ImageDraw.Draw(im)
        for k, p in enumerate(full, 1):
            d.polygon(_outline(found, size, B.POCKETS[p], grown, low), fill=value(k, p))
        return np.asarray(im)

    near, far = painted(3.0, 0.0, lambda k, p: k), painted(9.0, 0.0, lambda k, p: k)
    whose, own = np.where(near > 0, near, far), painted(0.0, 0.0, lambda k, p: k)                       # which cube a pixel is about
    big, small = painted(more, 0.0, lambda k, p: colour[p]), painted(-less, B.GRID_HIGH + less, lambda k, p: colour[p])
    f, out = boardfind.focal(found.fov, size[1]), []
    for k, p in enumerate(full, 1):
        uv, c = np.array(_outline(found, size, B.POCKETS[p], 9.0)), colour[p]
        (x0, y0), (x1, y1) = np.maximum(np.floor(uv.min(0)), 0).astype(int), np.ceil(uv.max(0)).astype(int) + 1
        at = np.s_[y0:y1, x0:x1]
        outside = (hue[at] == c) & (big[at] != c) & (whose[at] == k)
        if c in plastic:
            outside &= ~plastic[c][at]
        inside = (small[at] == c) & (hue[at] != c) & (hue[at] != 0) & (own[at] == k)
        px = f / math.dist((*B.POCKETS[p], B.CUBE / 2), lens)                                             # a mm there
        area = (outside.sum() + inside.sum()) / px ** 2
        if area > CROOKED:
            out.append(Loose(photo.seen[p], B.POCKETS[p], photo.seat, (float(uv[:, 0].mean()), float(uv[:, 1].mean()), float(0.6 * max(np.ptp(uv, 0)))), float(area)))
    return out


def together(found: list) -> list:
    """The same thing seen by several cameras once, as the one that sees most of it has it."""
    out: list = []
    for x in sorted(found, key=lambda x: -x.size):
        if not any(x.colour == o.colour and math.dist(x.at, o.at) < 40 for o in out):
            out.append(x)
    return sorted(out, key=lambda x: x.near())


def ringed(photo, spots: list) -> np.ndarray:
    """The photo with a ring around each thing to look at."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(np.asarray(photo.rgb)).convert("RGB")
    d = ImageDraw.Draw(im)
    for c, r, big in spots:
        for k, colour in ((0, "white"), (3, "red")):
            d.ellipse([c - big - k, r - big - k, c + big + k, r + big + k], outline=colour, width=4)
    return np.asarray(im)


# ---- who goes where ----------------------------------------------------------------------------------------------------------
@dataclass
class Step:
    cube: str
    start: str
    end: str


def is_home(cube: str, pocket: str) -> bool:
    return pocket in B.WAITING and int(pocket[0]) in ROWS[colour_of(cube)]


def reaches(arm: int, pocket: str) -> bool:
    return plan.known(arm, pocket, pocket)


def steps(at: dict, unsure=(), lids=(), hands=HANDS, own: bool = False) -> tuple:
    """([``Step``], {cube: why it stays}): the moves, one after the other, that bring every cube home with the arms in ``hands``, in as few as it finds.
    ``unsure``: pockets that count as full. ``own``: it's known who is who, so each cube goes back to its very own pocket where that's no move more."""
    at, out, stays = dict(at), [], {}
    at_once = lambda p, q: any(plan.known(a, p, q) for a in hands)                                           # noqa: E731
    some = {p: any(reaches(a, p) for a in hands) for p in B.POCKETS}
    far = lambda p, q: math.dist(B.POCKETS[p], B.POCKETS[q])                                                 # noqa: E731
    cells = [c for c in B.CELLS if c not in lids and some[c]]
    stays |= {c: f"no arm that's there reaches {p}" for c, p in at.items() if not is_home(c, p) and not some[p]}

    def go(c, p):
        out.append(Step(c, at[c], p))
        at[c] = p

    while True:
        _, goal, lost = _share(at, stays, unsure, some, at_once, own=own)
        stays |= lost
        while ready := [c for c, h in goal.items() if h not in at.values() and at_once(at[c], h)]:
            c = min(ready, key=lambda c: far(at[c], goal[c]))
            go(c, goal.pop(c))
        if not goal:
            return out, stays
        free = [p for p in cells if p not in at.values() and p not in unsure]                # over a free cell, then: the cube after which the least is left to do
        over = [(c, min(ps, key=lambda p: far(at[c], p) + far(p, goal[c]))) for c in goal if at[c] not in cells and (ps := [p for p in free if at_once(at[c], p)])]
        if not over:                                             # those left stand on cells, and nothing makes room for them
            return out, stays | {c: f"{h} isn't free" for c, h in goal.items()}
        go(*min(over, key=lambda x: (_share(at | {x[0]: x[1]}, stays, unsure, some, at_once, 8, own)[0], far(at[x[0]], x[1]), x)))


def _share(at: dict, stays: dict, unsure, some: dict, at_once, tries: int = TRIES, own: bool = False) -> tuple:
    """(how many moves it takes, {cube: its pocket}, {cube: why it has none}): which free pocket of its colour each cube goes to. Cubes that stand in each
    other's places make a ring, and a ring costs one move more: of all the ways to share that take as few steps, the one with the fewest rings."""
    from scipy.optimize import linear_sum_assignment

    away = [c for c, p in at.items() if not is_home(c, p) and c not in stays]
    full, taken, tables = {p for c, p in at.items() if c not in away} | set(unsure), set(at.values()), []
    for colour, rows in ROWS.items():
        mine, homes = [c for c in away if colour_of(c) == colour], [p for p in B.WAITING if int(p[0]) in rows and p not in full and some[p]]
        cost = np.full((len(mine), max(len(homes), len(mine))), 1e6)
        for i, c in enumerate(mine):
            for j, h in enumerate(homes):                        # a pocket that has to be left first only if it must; then its own; then the nearest
                cost[i, j] = (1000 if at_once(at[c], h) else 2000) + (1 if h in taken else 0) - (0.5 if own and h == B.HOME[c] else 0) + math.dist(B.POCKETS[at[c]], B.POCKETS[h]) / 1e4
        tables.append((mine, homes, rows, cost))
    best, rng = None, np.random.default_rng(0)
    for k in range(tries):
        goal, lost = {}, {}
        for mine, homes, rows, cost in tables:
            for i, j in zip(*linear_sum_assignment(cost + (rng.uniform(0, 0.5, cost.shape) if k else 0))):
                if cost[i, j] < 1e6:
                    goal[mine[i]] = homes[j]
                else:
                    lost[mine[i]] = f"no free pocket of rows {rows[0]} and {rows[1]} that an arm reaches"
        _untie(goal, at, at_once)
        rings = len(_rings(goal, at, at_once))
        n = sum(1 if at_once(at[c], h) else 2 for c, h in goal.items()) + rings
        if best is None or n < best[0]:
            best = n, goal, lost
        if not rings:
            break
    return best


def _rings(goal: dict, at: dict, at_once) -> list:
    """The cubes that stand in each other's places, each ring of them as a list; not one that a cube leaves anyway, over a free cell."""
    who, out, done = {at[c]: c for c in goal}, [], set()
    for c in goal:
        way = []
        while c is not None and c not in done and c not in way:
            way.append(c)
            c = who.get(goal[c])
        if c in way and all(at_once(at[x], goal[x]) for x in way[way.index(c):]):
            out.append(way[way.index(c):])
        done |= set(way)
    return out


def _untie(goal: dict, at: dict, at_once):
    """Two cubes of one colour change goals wherever that opens or joins a ring, and costs no more steps."""
    while rings := _rings(goal, at, at_once):
        for c, o in ((c, o) for ring in rings for c in ring for o in goal if o not in ring and colour_of(o) == colour_of(c)):
            if at_once(at[c], goal[c]) + at_once(at[o], goal[o]) <= at_once(at[c], goal[o]) + at_once(at[o], goal[c]):
                new = goal | {c: goal[o], o: goal[c]}
                if len(_rings(new, at, at_once)) < len(rings):
                    goal.update(new)
                    break
        else:
            return


# ---- doing it ----------------------------------------------------------------------------------------------------------------
class Reset:
    """``keep``: f(picture, name) -> where it's kept. ``yes``: nobody is asked; where only a person can help, it stops (``TableStopped``).
    ``own``: the table knows who is who, as after a game."""

    def __init__(self, table: RealTable, keep, ask=None, yes: bool = False, say=print, went=None, own: bool = False):
        self.t, self.keep, self.ask, self.yes, self.say, self.went, self.own = table, keep, None if yes else ask, yes, say, went or (lambda *_: None), own
        self.look_n, self.trust = 0, set()

    def look(self) -> dict:
        """What's in each pocket, by every camera that can look. Waits for somebody as long as something lies where no arm can put it right."""
        t = self.t
        while True:
            self.look_n += 1
            eyes = t.eyes()
            if not eyes:
                raise TableStopped("no camera can look: " + "; ".join(dict.fromkeys(w for k in B.SEATS if (w := t.cant_look(k)))))
            self.say(f"\nLOOKING, with the camera{'s' * (len(eyes) > 1)} of arm{'s' * (len(eyes) > 1)} {', '.join(map(str, eyes))}")
            seen = t.see(eyes)
            for k, why in t.failed.items():
                self.say(f"   camera {k} gives nothing: {why}")
            if not t.photos:
                raise TableStopped("no camera sees the table: " + "; ".join(t.failed.values()))
            paths = {k: self.keep(p.rgb, f"{self.look_n:02d}-seat{k}-camera.png") for k, p in t.photos.items()}
            wrong, where = self.not_right(seen)
            if self.look_n == 1 and (odd := sorted({p for ph in t.photos.values() for p in ph.odd})):
                self.say(f"   The plastic between {' and between '.join(partgrid.PIECES[p] for p in odd)} has the cubes' colour. If one stands crooked there it may not be seen: look yourself.")
            if not wrong:
                break
            rings = [self.keep(ringed(t.photos[k], spots), f"{self.look_n:02d}-seat{k}-LOOK-HERE.png") for k, spots in where.items()]
            photo = f"The photo, a ring around it: {', '.join(rings)}" if rings else f"The photo{'s' * (len(paths) > 1)}: {', '.join(paths.values())}"
            words = "; ".join(w for w, _ in wrong)
            if self.ask is None:
                raise TableStopped(f"nothing moves: {words}. Somebody has to put that right. {photo}")
            self.say(f"   NOTHING MOVES YET: {words}.\n   {photo}")
            said = self.ask("   Put it right by hand: each cube in a pocket, flat. Then Enter: it looks again. Or type ok, then Enter, if the photo is mistaken: it goes on. ").strip()
            if said.lower() == "ok":
                self.trust |= {key for _, key in wrong}          # somebody's word, for as long as it lies there
                break
            if said:
                raise TableStopped(f"left as it is: {words}")
        try:
            t.take(seen)
        except Refused as e:
            raise TableStopped(f"{e}. The photos: {', '.join(paths.values())}") from None
        return seen

    def not_right(self, seen: dict) -> tuple:
        """([(in words, what it's called from now on)], {seat: [rings]})."""
        t, out, where = self.t, [], {}
        for x in together([x for p in t.photos.values() for x in loose(p, t.lids, t._pieces or partgrid.WHOLE)]):
            key = (x.colour, x.near()[0], round(x.near()[1], -1))
            if key not in self.trust:
                out.append((x.words(), key))
                where.setdefault(x.seat, []).append(x.spot)
        blind = [p for p, v in seen.items() if v is None and p not in self.trust]
        for p in blind:
            k = next((k for k, ph in t.photos.items() if self.in_view(ph, p)), None)
            out.append((f"nobody can tell what's in {p}", p))
            if k is not None:
                uv = self.in_view(t.photos[k], p)
                where.setdefault(k, []).append((*uv, 45.0))
        return out, where

    @staticmethod
    def in_view(photo, pocket: str):
        c, r = photo.found.pixels([[*np.array(B.POCKETS[pocket]) / 1000, 0.01]])[0]
        return (float(c), float(r)) if 0 <= c < photo.rgb.shape[1] and 0 <= r < photo.rgb.shape[0] else None

    def able(self) -> tuple:
        return tuple(a for a in HANDS if not self.t.cant_move(a))

    def run(self) -> bool:
        """True: every cube on the table is home."""
        t, moved, stuck = self.t, 0, {}
        for arm in mend.stopped(t):
            if not t.s.moves:
                self.say(f"Arm {arm} was stopped in the middle of something" + (f": {mend.in_words(n)}" if (n := mend.noted()) and n["arm"] == arm else "")
                         + ". With --go it's brought back first")
            else:
                mend.bring_back(t, arm, self.ask, self.yes)
        for _ in range(4):                                       # a look, the moves, a look: a second time only if something went differently
            seen = self.look()
            hands = self.able() if t.s.moves else tuple(a for a in HANDS if a in t.links)
            todo, stays = steps(t.at, t.unsure, t.lids, hands, self.own)
            stays |= {c: w for c, w in stuck.items() if c in t.at and not is_home(c, t.at[c])}
            todo = [x for x in todo if x.cube not in stuck]
            self.say("   " + self.counted(seen))
            for c, why in stays.items():
                self.say(f"   The {colour_of(c)} cube in {t.at[c]} stays there: {why}." + self.missing_hands(hands))
            if not todo:
                break
            self.say(f"\nTHE MOVES: {len(todo)}, about {self.minutes(len(todo))}.")
            for k, x in enumerate(todo, 1):
                self.say(f"   {k}. the {colour_of(x.cube)} cube from {x.start} to {x.end}" + ("" if is_home(x.cube, x.end) else ", on its way"))
            if not t.s.moves:
                self.say("Nothing has moved: this line has no --go.")
                return False
            if not self.yes and (self.ask is None or self.ask("   Nobody within reach? Enter: the arms MOVE, one after the other. Anything else, then Enter: they don't. ").strip()):
                raise TableStopped("nothing moved: somebody said no")
            for k, x in enumerate(todo, 1):
                why = self.one(x, f"{k} of {len(todo)}")
                if why:
                    stuck[x.cube] = why
                    self.say(f"   {why}. It looks again")
                    break
                moved += 1
        left = [c for c, p in t.at.items() if not is_home(c, p)]
        if left:
            self.say(f"\nNOT ALL HOME: {', '.join(f'{colour_of(c)} in {t.at[c]}' for c in left)}.")
            return False
        t.at = name_cubes({p: v for p, v in t.seen.items()})     # who's who of one colour doesn't matter: each is the one that lives there
        self.say(f"\nALL HOME: {len(t.at)} cube{'s' * (len(t.at) != 1)}, each in a pocket of its own colour" + (f", after {moved} move{'s' * (moved != 1)}" if moved else "") + "."
                 + ("" if len(t.at) == len(B.CUBES) else f" {len(B.CUBES) - len(t.at)} of the 20 aren't on the table."))
        return True

    def one(self, x: Step, which: str) -> str:
        """One move. Gives back why it wasn't made, or ''."""
        t = self.t
        choices = sorted(((x.cube, a) for a in self.able() if plan.known(a, x.start, x.end)), key=lambda c: plan.far(c[1], x.start) + plan.far(c[1], x.end))
        if t.at.get(x.cube) != x.start or x.end in t.at.values():
            return f"{x.end} isn't free any more"
        try:
            p = t.think(choices, x.end, check=True)
        except TableStopped as e:
            if t.broken:
                raise
            return e.reason
        self.say(f"   {which}: arm {p.arm}, the {colour_of(p.cube)} cube from {p.start} to {p.end}, about {p.seconds:.0f} s{', its camera goes round: no other way' * p.way.spins}")
        self.went(p)
        m = t.play_out(p)
        self.went(p, m)
        return ""

    def counted(self, seen: dict) -> str:
        at = self.t.at
        home = [c for c, p in at.items() if is_home(c, p)]
        out = f"{len(at)} cube{'s' * (len(at) != 1)} on the table, {len(home)} home"
        rest = [f"{colour_of(c)} in {p}" for c, p in at.items() if c not in home]
        return out + (f". Not home: {', '.join(rest)}" if rest else "") + (f". Counted as full, on your word: {', '.join(sorted(self.t.unsure))}" if self.t.unsure else "")

    def missing_hands(self, hands) -> str:
        why = [self.t.cant_move(a) for a in HANDS if a not in hands]
        return f" Who could help: {'; '.join(why)}" if why else ""

    @staticmethod
    def minutes(n: int) -> str:
        s = n * A_MOVE
        return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


def keeper(folder: str):
    """f(picture, name) -> where it's kept, in this folder."""
    def keep(rgb, name: str) -> str:
        from PIL import Image

        os.makedirs(folder, exist_ok=True)
        path = os.path.abspath(os.path.join(folder, name))
        Image.fromarray(np.asarray(rgb)).save(path)
        return path

    return keep


def folder(out: str = "") -> str:
    """A new folder for one reset's photos."""
    return out or os.path.join(home_folder(), "runs", time.strftime("%Y%m%d-%H%M%S-reset"))


def clear(table: RealTable):
    """Behind ``RealTable.clear()``, for the games and the panel: nobody is asked. Raises ``TableStopped``, with the place and the photo in its words."""
    where = os.path.join(os.path.dirname(table.s.logs), "reset", time.strftime("%H%M%S")) if table.s.logs else folder()
    try:
        done = Reset(table, keeper(where), yes=True, say=table.say, own=True).run()
    except Refused as e:
        raise TableStopped(str(e)) from None
    if not done:
        raise TableStopped(f"not every cube could be put back: {', '.join(f'{colour_of(c)} in {p}' for c, p in table.at.items() if not is_home(c, p))}")


def at_the_end(table: RealTable, turns, yes: bool, say) -> int:
    """After ``./edwin turn --reset``: the same, its photos and its moves beside the turns'."""
    say(f"\n{'=' * 20} the reset {'=' * 20}")
    keep = lambda rgb, name: turns.path(turns.log.picture(np.asarray(rgb), "reset-" + name))                  # noqa: E731

    def went(p, m=None):
        if m is None:
            return turns.live(game=turns.log.name, seats=[int(B.HOME[p.cube][0])], doing="moves", to=p.end, arm=p.arm, pictures=turns.pictures)
        turns.log.write("table", at=table.where(), unsure=table.unsure, why=f"reset: arm {p.arm} put {p.cube} from {p.start} to {p.end}")

    r = Reset(table, keep, turns.type, yes, say, went)
    done = r.run()
    turns.log.write("table", at=table.where(), unsure=table.unsure, why="after the reset")
    return 0 if done or not table.s.moves else 1


def run(a) -> int:
    """``./edwin reset``."""
    from edwin_real.turn import pretend_cubes, stopped_by_hand, typed, who_is_there

    say = lambda x: print(x, flush=True)                                                                     # noqa: E731
    if a.folded:
        mend.folded_by_hand(a.folded)
        say(f"Noted: arm {a.folded} is folded, by hand.")
    out = folder(a.out)
    say(("Pretend arms and cameras: nothing real. " if a.pretend else "The real arms and cameras. ")
        + ("An arm moves only after your Enter." if a.go and not a.yes else "ARMS MOVE WITHOUT ASKING (--yes)." if a.go else "Nothing moves."))
    t = RealTable("either" if not a.pretend else a.game or "connect5", "signs", True, Setup(not a.pretend, a.speed, True, True, os.path.join(out, "arms"), say, a.pretend_seed,
                                                                                         some=True, moves=a.go, at=pretend_cubes(a.pretend_cubes), ask=typed))
    try:
        say(who_is_there(t))
        return 0 if Reset(t, keeper(os.path.join(out, "pictures")), typed, a.yes, say).run() or not a.go else 1
    except (TableStopped, Refused) as e:
        say(f"\nIt stopped here: {e}" + ("\nNext: the same line again. It finds out how things are." if t.broken else ""))
        return 1
    except KeyboardInterrupt:
        say("\n" + stopped_by_hand(t))
        return 130
    finally:
        t.close()


def arguments(c):
    """The options of ``./edwin reset``."""
    import argparse

    c.add_argument("--go", action="store_true", default=argparse.SUPPRESS, help="the arms may move, after Enter. Without it: what would be done")
    c.add_argument("--speed", type=float, default=argparse.SUPPRESS, help="1, slow, to 4 (default here: 3)")
    c.add_argument("--yes", action="store_true", help="without waiting for Enter; where only a person can help, it stops and says so")
    c.add_argument("--pretend", action="store_true", help="on pretend arms and cameras")
    c.add_argument("--folded", type=int, choices=HANDS, metavar="ARM", help="this arm doesn't answer any more, and somebody folded it by hand: that's where it is")
    c.add_argument("--out", default="", help="the folder for its photos (default: runs/ in the home folder)")
    c.add_argument("--game", choices=("connect5", "meeting"), default="", help="with --pretend: whose grid lies there")
    c.add_argument("--pretend-seed", type=int, default=0, help="with --pretend: where the pretend arms truly stand")
    c.add_argument("--pretend-cubes", default="", metavar="'4-1 C3=blue'", help="with --pretend: where its cubes lie (default: all 20 home)")


__all__ = ["Loose", "Reset", "Step", "clear", "is_home", "loose", "put_together", "steps"]
