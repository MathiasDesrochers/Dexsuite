"""An SO-101 drawn from its joint angles, from the side and from above: the arm the code thinks it sees, or a whole move.

An SVG file, nothing else needed. Same look as the Gen3 lite's drawings (``edwin_real/draw.py``).

    python -m edwin_real.so101.draw <folder>        # the three poses of the angles' check, and the table for four with its sizes
"""

from __future__ import annotations

import numpy as np

from edwin_real.draw import _hull
from edwin_real.place import Place
from edwin_real.so101 import model, sheet
from edwin_real.so101.paths import Caps, Move, pace

FILL = ("#7d8894", "#f0b429", "#e3a51c", "#f0b429", "#e3a51c", "#46525e")
LINE, WORDS, CUBE = "#2b3138", "#59636e", "#d9480f"


def _parts(q, place: Place):
    """The base and the six links, each as points in the table's axes."""
    base = np.array([[x, y, z] for x in (-0.031, 0.0646) for y in (-0.0555, 0.0555) for z in (0.0, 0.068)])
    riser = np.array([[0.005 + x, y, z] for x in (-0.065, 0.065) for y in (-0.055, 0.055) for z in (-place.pos[2], 0.0)])
    return [("#cbb893", place.to_table(riser)), ("#6f7b87", place.to_table(base)),
            *[(c, place.to_table(o[0])) for c, o in zip(FILL, model.outline(q))]]


class _Sheet:
    def __init__(self, w, h):
        self.w, self.h, self.out = w, h, []

    def poly(self, pts, fill, more=""):
        s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.out.append(f'<polygon points="{s}" fill="{fill}" stroke="{LINE}" stroke-width="1" stroke-linejoin="round" {more}/>')

    def text(self, x, y, s, size=13, fill=WORDS, bold=False, end="start"):
        s = s.replace("&", "&amp;").replace("<", "&lt;")
        self.out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{end}"'
                        f'{" font-weight=" + chr(34) + "bold" + chr(34) if bold else ""}>{s}</text>')

    def box(self, x, y, w, h, fill):
        self.out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"/>')

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
                f'font-family="Helvetica, Arial, sans-serif"><rect width="100%" height="100%" fill="#fff"/>'
                + "\n".join(self.out) + "</svg>\n")


def _views(g: _Sheet, ox, oy, w, q, place: Place, cube=None, marks=True, side=None):
    """Both views of one pose in a column ``w`` wide; returns its height. From the side: seen from the arm's right."""
    f = place.R[:, 0]
    l = place.R[:, 1]
    k = w / 0.62
    hs, ht = 0.56 * k, 0.52 * k
    parts = _parts(q, place)
    if cube is not None:
        parts.append((CUBE, cube))
    g.box(ox, oy, w, hs, "#f5f6f7")
    g.box(ox, oy + hs - 8, w, 8, "#c9b79c")
    x0, z0 = ox + 0.21 * k, oy + hs - 8

    def side_xy(p):
        d = np.asarray(p) - place.pos
        return np.c_[x0 + k * (d @ f), z0 - k * np.asarray(p)[:, 2]]

    for c, p in sorted(parts, key=lambda a: (np.asarray(a[1]) - place.pos).dot(l).mean(), reverse=True):
        g.poly(_hull(side_xy(p)), c)
    g.text(ox + 8, oy + 18, "from the side", 12)
    oy2 = oy + hs + 10
    g.box(ox, oy2, w, ht, "#e9dfcf")
    c0 = place.pos + 0.10 * f

    def top_xy(p):
        d = np.asarray(p) - c0
        return np.c_[ox + w / 2 - k * (d @ l), oy2 + ht * 0.55 - k * (d @ f)]

    if marks:
        a, b = np.array(sheet.PAPER["letter"]) / 2000
        g.poly(top_xy(np.array([[-a, -b, 0], [a, -b, 0], [a, b, 0], [-a, b, 0]])), "#ffffff")
        for n, (x, y) in {**sheet.MARKS, **sheet.SPOTS}.items():
            t = top_xy(np.array([[x / 1000, y / 1000, 0]]))[0]
            g.text(t[0], t[1] + 4, str(n), 11, "#9aa2aa", end="middle")
    for c, p in sorted(parts, key=lambda a: np.asarray(a[1])[:, 2].mean()):
        g.poly(_hull(top_xy(p)), c, 'fill-opacity="0.9"')
    g.text(ox + 8, oy2 + 18, "from above, ahead is up", 12)
    return hs + ht + 10


def pose(q, title: str = "the arm I think I see", height: float = 0.13) -> str:
    """One pose, big, with its words."""
    p = Place(1, np.array([0.0, -0.2038, height]), np.pi / 2)
    g = _Sheet(460, 860)
    g.text(20, 30, title, 18, LINE, True)
    y = 50
    for part in model.words(q).split("; "):
        g.text(20, y, part, 12)
        y += 15
    h = _views(g, 20, y, 420, model.full(q)[0], p, marks=False)
    g.h = int(y + h + 20)
    return g.svg()


def _cube(at, side):
    return np.asarray(at) + np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * side / 2


def move(mv: Move, place: Place, where: dict, speed: float = 1.0) -> str:
    """Six moments of a whole move."""
    i = mv.info
    held, side, h = np.array(i["held"]), i["side"], i["height"]
    fine = [pace(p, Caps.slow(speed)) for p, _ in mv.legs]
    ends = np.cumsum([f.seconds for f in fine])
    A, B = np.r_[where[i["from"]], h + side / 2], np.r_[where[i["to"]], h + side / 2]

    def carried(q):
        R, p = model.frames(q)
        return place.to_table(p[0, 4] + (held + _cube([0, 0, 0], side)) @ R[0, 4].T)

    mid = fine[2].q[np.searchsorted(fine[2].t, fine[2].seconds / 2)]
    wide, shut = i["grip_start"], mv.legs[1][1]
    steps = [(fine[0].q[0], wide, _cube(A, side), 0.0, "1. Home", "the fingers open"),
             (fine[0].q[-1], wide, _cube(A, side), ends[0], "2. Over the cube", "pointing straight down"),
             (fine[1].q[-1], shut, carried(fine[1].q[-1]), ends[1], "3. Down, and it closes", "fingertips 8 mm off the table"),
             (mid, shut, carried(mid), ends[1] + fine[2].seconds / 2, "4. Carrying it", f"the cube {1000 * (h + 0.034):.0f} mm up or so"),
             (fine[3].q[-1], shut, carried(fine[3].q[-1]), ends[3], f"5. Down on {i['to']}, and it opens", "it lets go 2 mm above the paper"),
             (fine[4].q[-1], wide, _cube(B, side), ends[4], "6. Back Home", "the cube stays where it was put")]
    W, gap = 330, 18
    k = W / 0.62
    H = 0.56 * k + 0.52 * k + 10 + 60
    g = _Sheet(int(3 * (W + gap) + gap), int(2 * (H + gap) + gap))
    for n, (q, grip, cube, t, a, b) in enumerate(steps):
        ox, oy = gap + (n % 3) * (W + gap), gap + (n // 3) * (H + gap)
        g.text(ox, oy + 16, a, 17, LINE, True)
        g.text(ox + W, oy + 16, f"{t:.0f} s", 13, end="end")
        g.text(ox, oy + 36, b)
        _views(g, ox, oy + 46, W, np.r_[q, grip], place, cube)
    return g.svg()


def poses() -> str:
    """The three poses to hold the arm in, side by side."""
    from edwin_real.so101.angles import POSES

    say = {1: ("1. Reaching ahead", "forearm and fingers level, in one line;", "moving finger on top, gripper closed"),
           2: ("2. A quarter turn to its left", "fingers straight down, gripper wide open;", "moving finger toward where the base faces"),
           3: ("3. Folded", "upper arm back, forearm down on it,", "both as far as they go; the hand doesn't matter")}
    p = Place(1, np.array([0.0, -0.2038, 0.13]), np.pi / 2)
    W, gap = 330, 18
    g = _Sheet(3 * (W + gap) + gap, 700)
    for n, (k, (_, q)) in enumerate(POSES.items()):
        ox = gap + n * (W + gap)
        for i, t in enumerate(say[k]):
            g.text(ox, 30 + 20 * i, t, 13 if i else 17, WORDS if i else LINE, not i)
        h = _views(g, ox, 84, W, np.where(np.isnan(q), 0.0, q), p, marks=False)
    g.h = int(84 + h + gap)
    return g.svg()


def table() -> str:
    """The table for four from above, with what to measure (mm)."""
    from edwin_real.so101.place import nominal
    from edwin_sim import layout as L

    k, m = 1000, 60                              # px per m
    w = int(k * L.TABLE_SIZE)
    g = _Sheet(w + 2 * m + 40, w + 2 * m + 40)
    c = m + w / 2

    def xy(p):
        p = np.asarray(p)
        return np.c_[c + k * p[:, 0], c - k * p[:, 1]]

    def rect(x, y, a, b, fill, more=""):
        g.poly(xy(np.array([[x - a / 2, y - b / 2], [x + a / 2, y - b / 2], [x + a / 2, y + b / 2], [x - a / 2, y + b / 2]])), fill, more)

    rect(0, 0, L.TABLE_SIZE, L.TABLE_SIZE, "#e9dfcf")
    b = sheet.PAPER["letter"][1] / 1000
    rect(0, 0, 2 * sheet.CUT / 1000, b, "#ffffff")
    for x, y in L.grid(5).values():
        rect(x, y, 0.026, 0.026, "#e8eaec")
    for arm, spots in L.corner_slots().items():
        for x, y in spots:
            rect(x, y, L.CUBE, L.CUBE, {1: "#e8590c", 2: "#4c6ef5", 3: "#37b24d", 4: "#f0b429"}[arm], 'fill-opacity="0.55"')
    for arm in (1, 2, 3, 4):
        p = nominal(arm)
        for fill, q in _parts(np.r_[model.HOME, 0.0], p)[:2]:
            g.poly(xy(_hull(np.asarray(q)[:, :2])), fill)
        t = xy(p.to_table([[0.017, 0, 0]])[:, :2])[0]
        g.text(t[0], t[1] + 6, f"arm {arm}", 16, "#ffffff", True, "middle")

    def size(x0, y0, x1, y1, s, dx=0.0, dy=0.0):
        (ax, ay), (bx, by) = xy(np.array([[x0, y0], [x1, y1]]))
        g.out.append(f'<path d="M{ax:.1f},{ay:.1f}L{bx:.1f},{by:.1f}" stroke="{CUBE}" stroke-width="1.5" fill="none"/>')
        for ex, ey in ((ax, ay), (bx, by)):
            g.out.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="3" fill="{CUBE}"/>')
        g.text((ax + bx) / 2 + dx, (ay + by) / 2 + dy, s, 15, CUBE, True, "middle")

    e, half = L.D_ARM + L.PAN_OFFSET, L.TABLE_SIZE / 2
    front = sheet.BASE / 1000
    size(-half, half + 0.018, half, half + 0.018, f"{1000 * L.TABLE_SIZE:.0f} mm", 0, -8)
    size(0.0, 0.0, 0.0, -front, "", 0, 0)
    g.text(c + 6, c + 121, f"{1000 * front:.0f} mm, middle to front of the base", 14, CUBE, True)
    g.text(c, 24 + w + m + 30, "colours: where each arm's own pieces wait. White: the marks sheet, there only to find out where the arms are",
           12, end="middle")
    return g.svg()


def main():
    import os
    import sys

    d = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(d, exist_ok=True)
    for name, svg in (("so101_poses.svg", poses()), ("so101_table.svg", table())):
        with open(os.path.join(d, name), "w", newline="\n", encoding="utf8") as f:
            f.write(svg)
        print(os.path.join(d, name))


if __name__ == "__main__":
    main()
