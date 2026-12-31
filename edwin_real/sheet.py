"""The paper under the printed grid, 1:1: where the grid goes, a grey square under every pocket, and the marks the arms' fingertips touch.

    python -m edwin_real.sheet out/            # grid_sheet_letter.pdf: nine sheets to tape together, and one with four signs to cut out

The sheet's middle is the table's: x to the right, toward arm 1, y up, toward arm 3, seen from above, millimetres. The grid's numbers are its own
(``grid.json``, read from its shape). A plain PDF, no library: what's drawn is exactly what's in this file.

Every camera and every LLM looks at this paper, from four sides that must stay alike: whatever tells one side from another (words, numbers, the rulers) is
printed where the grid covers it, or on the edges that are cut off.
"""

from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "grid.json")) as _f:
    GRID = json.load(_f)

CORNER = 180.0                               # mm: the marks in the grid's four free corners, each way from the middle
MARKS = {1: (-CORNER, -CORNER), 2: (CORNER, -CORNER), 3: (CORNER, CORNER), 4: (-CORNER, CORNER)}
CROSSES = {5: "A3", 6: "E3", 7: "C1", 8: "C5"}          # the crosses in four pockets: an arm reaches two of the corners, and two of these
P = GRID["pitch"]
CELLS = {f"{'ABCDE'[i]}{j + 1}": ((i - 2) * P, (j - 2) * P) for i in range(5) for j in range(5)}
POINTS = {**MARKS, **{k: CELLS[c] for k, c in CROSSES.items()}}
TIP = (24.0, 13.0)                           # the closed fingertips' print, seen from above (from the gripper's meshes)
GREY = 0.50                                  # under the pockets: of the greys, the one farthest from white plastic, from an orange and from a blue cube
#                                              whatever the light, once the printer has darkened it a little
SQUARE = 40.0                                # mm: the grey squares, a little more than a pocket's 36.5: the grid may lie 1 mm off
CUT = (340.0, 299.0, 520.0)                  # the paper's edge: x, y, and x + y (its corners would stick out over the table's edge)
TEST = {"cells": ("B3", "C3"), "turned": -90}           # the test piece goes there: the three arms reach both with a straight hand
SIGN = 60.0                                  # mm: a sign fits in a free corner, which is 70
SIGNS = {"circle": 1, "triangle": 4, "star": 3, "heart": 2}                # and lies on this mark
RULER = 100.0
LETTER = (279.4, 215.9)
EDGE = 8.0                                   # mm of each sheet a printer may not reach

_K = 72 / 25.4


def points(at) -> tuple:
    """The four an arm touches, in order, the check last. ``at``: where its base stands (mm from the sheet's middle): the two corners nearest to it, then
    the two crosses beside the middle, as far as a hand that points straight down reaches."""
    near = sorted(MARKS, key=lambda k: math.dist(MARKS[k], at[:2]))[:2]
    return (*sorted(near), *((5, 6) if abs(at[1]) > abs(at[0]) else (7, 8)))


def called(k: int) -> str:
    return f"mark {k}, in the corner" if k in MARKS else f"the cross in pocket {CROSSES[k]} ({k})"


def test_outline() -> tuple:
    """((x0, x1), (y0, y1)): the edges of the test piece where it goes on this sheet."""
    t = GRID["test"]
    (ax, ay), (bx, by) = t["pockets"]                      # as it was cut out of the grid: the second one stays, the first goes to its right
    to = CELLS[TEST["cells"][0]]
    turned = [(y - by, -(x - bx)) for x in t["x"] for y in t["y"]]
    assert math.dist((ay - by, bx - ax), (P, 0)) < 1e-6
    xs, ys = [to[0] + x for x, _ in turned], [to[1] + y for _, y in turned]
    return (min(xs), max(xs)), (min(ys), max(ys))


def grid_outline() -> list:
    """The grid's twelve corners, in order, before they are rounded."""
    o, a = GRID["out"], GRID["arm"]
    return [(-a, -o), (a, -o), (a, -a), (o, -a), (o, a), (a, a), (a, o), (-a, o), (-a, a), (-o, a), (-o, -a), (-a, -a)]


# ---- drawing ---------------------------------------------------------------------------------------------------------
class _Page:
    """Lines, shapes and words in mm, y up."""

    def __init__(self):
        self.out = ["1 J 1 j"]

    @staticmethod
    def _p(x, y):
        return f"{x * _K:.4f} {y * _K:.4f}"

    def line(self, x0, y0, x1, y1, width=0.2, grey=0.0, dash=""):
        self.out.append(f"{grey} G {width * _K:.3f} w {f'[{dash}] 0 d ' if dash else ''}{self._p(x0, y0)} m {self._p(x1, y1)} l S{' [] 0 d' if dash else ''}")

    def box(self, x, y, w, h, width=0.2, grey=0.0):
        self.out.append(f"{grey} G {width * _K:.3f} w {self._p(x - w / 2, y - h / 2)} {w * _K:.4f} {h * _K:.4f} re S")

    def fill(self, x, y, w, h, grey):
        self.out.append(f"{grey} g {self._p(x - w / 2, y - h / 2)} {w * _K:.4f} {h * _K:.4f} re f")

    def loop(self, pts, width=0.2, grey=0.0, r=0.0, dash=""):
        """A closed line through ``pts``, its corners rounded by ``r`` where they stick out."""
        s, n = [], len(pts)
        for i, (x, y) in enumerate(pts):
            (px, py), (nx, ny) = pts[i - 1], pts[(i + 1) % n]
            out = (x - px) * (ny - y) - (y - py) * (nx - x) > 0                         # the loop goes round counterclockwise
            k = r if out else 0.0
            a, b = math.dist((x, y), (px, py)), math.dist((x, y), (nx, ny))
            p0, p1 = (x + (px - x) * k / a, y + (py - y) * k / a), (x + (nx - x) * k / b, y + (ny - y) * k / b)
            s.append(f"{self._p(*p0)} {'l' if s else 'm'}")
            if k:
                q = [(u + 0.5523 * (v - u)) for p in (p0, p1) for u, v in zip(p, (x, y))]
                s.append(f"{self._p(*q[:2])} {self._p(*q[2:])} {self._p(*p1)} c")
        self.out.append(f"{grey} G {width * _K:.3f} w {f'[{dash}] 0 d ' if dash else ''}{' '.join(s)} s{' [] 0 d' if dash else ''}")

    def shape(self, pts, grey=0.0):
        self.out.append(f"{grey} g " + " ".join(f"{self._p(*p)} {'l' if i else 'm'}" for i, p in enumerate(pts)) + " f")

    def text(self, x, y, s, size=3.0, bold=False, grey=0.0, middle=True, turn=0):
        """``size``: the letters' height in mm, about. ``turn``: degrees, a multiple of 90."""
        pt = size * _K * 1.38
        c, d = round(math.cos(math.radians(turn))), round(math.sin(math.radians(turn)))
        if middle:
            w = _width(s, bold) * pt / _K / 2
            x, y = x - c * w, y - d * w
        s = s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        self.out.append(f"BT {grey} g /{'B' if bold else 'R'} {pt:.2f} Tf {c} {d} {-d} {c} {self._p(x, y)} Tm ({s}) Tj ET")

    def body(self) -> str:
        return "\n".join(self.out)


def _width(s, bold):
    """About how wide Helvetica writes ``s``, in letter sizes: only to centre it."""
    w = sum(0.25 if c in " .,:;'il|!()I" else 0.34 if c in "rtfj-" else 0.83 if c in "MWmw%" else 0.68 if c.isupper() else 0.55 for c in s)
    return w * (1.06 if bold else 1.0)


def _pdf(pages: list) -> bytes:
    """``pages``: [((width, height) in mm, what's drawn on it)]."""
    every = [b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
             f"<< /Type /Pages /Kids [{' '.join(f'{5 + 2 * k} 0 R' for k in range(len(pages)))}] /Count {len(pages)} >>".encode(),
             b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
    for k, ((w, h), s) in enumerate(pages):
        s = s.encode("latin-1")
        every += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w * _K:.3f} {h * _K:.3f}] /Contents {6 + 2 * k} 0 R /Resources << /Font << /R 3 0 R /B 4 0 R "
                  ">> >> >>".encode(), b"<< /Length " + str(len(s)).encode() + b" >>\nstream\n" + s + b"\nendstream"]
    out, at = b"%PDF-1.4\n", []
    for i, o in enumerate(every):
        at.append(len(out))
        out += f"{i + 1} 0 obj\n".encode() + o + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(every) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{a:010d} 00000 n \n".encode() for a in at)
    return out + f"trailer\n<< /Size {len(every) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()


# ---- the sheet -------------------------------------------------------------------------------------------------------
def edge() -> list:
    """The paper's edge, once cut: eight corners."""
    x, y, s = CUT
    return [(s - y, -y), (x, -(s - x)), (x, s - x), (s - y, y), (-(s - y), y), (-x, s - x), (-x, -(s - x)), (-(s - y), -y)]


def draw() -> _Page:
    """Everything on the paper, seen from above."""
    g, seen = _Page(), 0.35
    for x, y in GRID["pockets"]:
        g.fill(x, y, SQUARE, SQUARE, GREY)
    for k in CROSSES:                                                                    # thin and light on the grey: for the fingertips, not for a camera
        x, y = POINTS[k]
        g.box(x, y, *TIP, width=0.15, grey=0.75)
        g.line(x - 16, y, x + 16, y, 0.15, 0.75)
        g.line(x, y - 16, x, y + 16, 0.15, 0.75)
    for x, y in MARKS.values():                                                          # the same in the four corners
        g.box(x, y, *TIP, width=0.25)
        g.line(x - 17, y, x + 17, y, 0.15)
        g.line(x, y - 17, x, y + 17, 0.15)
    g.loop(grid_outline(), 0.3, 0.0, GRID["corner_r"])
    g.loop(edge(), 0.2, 0.6, dash="6 4")
    # what the grid covers: the test piece, the rulers, who sits where, the marks' numbers
    (x0, x1), (y0, y1) = test_outline()
    g.loop([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0.2, seen, dash="4 3")
    g.text((x0 + x1) / 2, y1 - 8.0, "the test piece", 2.0, grey=seen)
    band = (2 * P + SQUARE / 2 + GRID["row"] - SQUARE / 2) / 2                            # between the board and the waiting rows
    for arm, turn in ((2, 0), (1, 90), (3, 180), (4, 270)):
        c, s = round(math.cos(math.radians(turn))), round(math.sin(math.radians(turn)))
        to = lambda x, y: (c * x - s * y, s * x + c * y)                                                     # noqa: E731
        g.text(*to(0, -band + 5.0), f"ARM {arm} IS ON THIS SIDE", 3.2, bold=True, turn=turn)
        if arm in (2, 1):                                                                # one along x, one along y: a printer may stretch one of the two
            a, b = RULER / 2, -band - 6.0
            g.line(*to(-a, b), *to(a, b), 0.2)
            for i in range(11):
                g.line(*to(-a + 10 * i, b), *to(-a + 10 * i, b + (3.6 if i % 5 == 0 else 2.0)), 0.2)
            g.text(*to(a + 5, b - 1.0), "100 mm, by a ruler", 2.0, middle=False, turn=turn)
    for k, (x, y) in MARKS.items():
        g.text(math.copysign(2 * P + 12, x), math.copysign(band, y) - 2.0, f"mark {k}", 3.0, bold=True)
    for k, c in CROSSES.items():
        x, y = POINTS[k]
        g.text(x, y + (SQUARE / 2 + 3.5 if y < 0 else -SQUARE / 2 - 6.0), f"{k}: {c}", 2.4, bold=True)
    return g


def sheets() -> list:
    """[(page's size, what's on it)]: the big sheet cut in nine, then the signs."""
    (W, H), g = LETTER, draw().body()
    w, h = W - 2 * EDGE, H - 2 * EDGE
    nx, ny = math.ceil(2 * CUT[0] / w), math.ceil(2 * CUT[1] / h)
    out = []
    for j in range(ny):
        for i in range(nx):
            x0, y1 = (i - nx / 2) * w, (ny / 2 - j) * h                                   # this window's top left corner on the sheet
            p = _Page()
            for a, b in (((EDGE, 0), (EDGE, H)), ((W - EDGE, 0), (W - EDGE, H)), ((0, EDGE), (W, EDGE)), ((0, H - EDGE), (W, H - EDGE))):
                p.line(*a, *b, 0.12, 0.6, dash="3 2")
            p.text(EDGE + 3, H - EDGE + 2.2, f"row {j + 1} of {ny} from the top, sheet {i + 1} of {nx} from the left. Print at 100 %, not \"fit to page\". Cut along the dashes, tape "
                   "edge to edge", 2.1, grey=0.35, middle=False)
            clip = f"q {EDGE * _K:.4f} {EDGE * _K:.4f} {w * _K:.4f} {h * _K:.4f} re W n 1 0 0 1 {(EDGE - x0) * _K:.4f} {(H - EDGE - y1) * _K:.4f} cm"
            out.append(((W, H), f"{clip}\n{g}\nQ\n{p.body()}"))
    return [*out, ((W, H), signs().body())]


def sign_shape(name: str, size: float = 0.72 * SIGN) -> list:
    """A sign's outline around 0, 0 (mm), as big one as the other."""
    r = size / 2
    turn = lambda n, r_: [(r_[k % len(r_)] * math.cos(math.pi / 2 + 2 * math.pi * k / n), r_[k % len(r_)] * math.sin(math.pi / 2 + 2 * math.pi * k / n)) for k in range(n)]     # noqa: E731
    if name == "circle":
        return turn(120, [0.92 * r])
    if name == "triangle":
        return [(x, y - 0.22 * r) for x, y in turn(3, [1.18 * r])]
    if name == "star":
        return [(x, y - 0.06 * r) for x, y in turn(10, [1.15 * r, 0.47 * r])]
    t = [2 * math.pi * k / 160 for k in range(160)]                                        # a heart
    return [(r / 16.5 * 16 * math.sin(a) ** 3, r / 16.5 * (13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)) + 0.10 * r) for a in t]


def signs() -> _Page:
    """The four signs of Meeting point, to cut out. Dark grey: neither side's colour."""
    g, (W, H) = _Page(), LETTER
    g.text(W / 2, H - 20, "Meeting point: four signs. Cut each one out, lay it flat in the grid's free corner that is written under it", 3.0, bold=True)
    g.text(W / 2, H - 26, "Print at 100 %, not \"fit to page\". Each square is 60 mm. In Connect 5, take them off", 2.4)
    corner = {1: ("A1", "2 and 4"), 2: ("E1", "2 and 1"), 3: ("E5", "3 and 1"), 4: ("A5", "3 and 4")}
    for i, (name, k) in enumerate(SIGNS.items()):
        x, y = W / 2 + (-1 if i % 2 == 0 else 1) * 50, H / 2 + (22 if i < 2 else -58)
        g.box(x, y, SIGN, SIGN, 0.15, 0.6)
        g.shape([(x + a, y + b) for a, b in sign_shape(name)], 0.15)
        g.text(x, y - SIGN / 2 - 5, f"{name}: the corner beside {corner[k][0]}, between arms {corner[k][1]}", 2.4)
    return g


def main(folder: str = "."):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "grid_sheet_letter.pdf")
    pages = sheets()
    with open(path, "wb") as f:
        f.write(_pdf(pages))
    print(f"{path}: {len(pages) - 1} sheets to tape together, and the signs")


if __name__ == "__main__":
    main(*sys.argv[1:2])
