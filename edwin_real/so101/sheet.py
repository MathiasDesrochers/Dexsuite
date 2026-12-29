"""The paper sheet for the SO-101 table, 1:1: four marks to touch with the closed fingertips, and the first block's two spots.

    python -m edwin_real.so101.sheet out/          # so101_marks_letter.pdf and so101_marks_a4.pdf

Its middle is the middle of the table, and the marks are in a square, so one sheet serves all four arms where they stand:
each one touches the same four marks, and they all end up in the same axes. Drawn with the Gen3 lite sheet's own pen.
"""

from __future__ import annotations

import os
import sys

from edwin_real.sheet import PAPER, _Page

# mm from the sheet's middle; x to the right and y away, seen from arm 1
MARKS = {1: (-65.0, -65.0), 2: (65.0, -65.0), 3: (65.0, 65.0), 4: (-65.0, 65.0)}
SPOTS = {"C2": (-40.0, 0.0), "C4": (40.0, 0.0)}
FOOT = 5.4                   # the flat end of the fixed finger
CUBE = 22.0
PAN = 165.0                  # the axis of an arm's first motor to the middle
RISER = 133.8                # the front of its riser to the middle
BASE = 139.2                 # the front of its base to the middle
CUT = 130.0                  # the paper is wider than the room between arms 2 and 4: cut there


def draw(paper: str) -> bytes:
    g = _Page(PAPER[paper])
    near = -g.h / 2
    g.text(0, 96, "SO-101 table: print at 100 % (actual size), never \"fit to page\"", 2.6, bold=True)
    g.text(0, 91, "Both rulers must measure 100 mm. Tape it flat in the middle of the table.", 2.4)
    g.text(0, -91, "ARM 1 STANDS ON THIS SIDE", 3.0, bold=True)
    g.text(0, -97, f"front of its base {BASE + near:.0f} mm from this edge; a cm off is fine, the marks measure it", 2.4)
    for n, (x, y) in MARKS.items():
        g.box(x, y, FOOT, FOOT, width=0.25)
        g.line(x - 22, y, x - FOOT / 2, y, 0.2)
        g.line(x + FOOT / 2, y, x + 22, y, 0.2)
        g.line(x, y - 22, x, y - FOOT / 2, 0.2)
        g.line(x, y + FOOT / 2, x, y + 22, 0.2)
        g.text(x + (-14 if x < 0 else 14), y + (9 if y > 0 else -14), str(n), 6, bold=True)
    for name, (x, y) in SPOTS.items():
        g.box(x, y, CUBE, CUBE, width=0.45)
        for k in (-1, 1):
            g.line(x + k * 15, y, x + k * 19, y, 0.15, 0.4)
            g.line(x, y + k * 15, x, y + k * 19, 0.15, 0.4)
        g.text(x, y + 20.5, name, 4.5, bold=True)
        g.text(x, y - 24, "starts here" if name == "C2" else "goes here", 2.2)
    g.line(-4, 0, 4, 0, 0.3)
    g.line(0, -4, 0, 4, 0.3)
    for x, y, s in ((-120, 0, "arm 2"), (120, 0, "arm 4"), (0, 82, "arm 3 stands on this side")):
        g.text(x, y - 1.2, s, 2.6, grey=0.3)
    for k in (-1, 1):
        for y in range(-104, 105, 6):
            g.line(k * CUT, y, k * CUT, y + 3, 0.15, 0.4)
    g.text(-104, 84, "dashed: cut here if", 2.0, grey=0.3)
    g.text(-104, 80.5, "arms 2 and 4 are there", 2.0, grey=0.3)
    a, b = 50.0, -50.0
    g.line(-a, b, a, b, 0.25)
    for k in range(11):
        g.line(-a + 10 * k, b, -a + 10 * k, b + (4 if k % 5 == 0 else 2.4), 0.25)
    g.text(0, b - 4.5, "100 mm", 2.4)
    x = 108.0
    g.line(x, -a, x, a, 0.25)
    for k in range(11):
        g.line(x, -a + 10 * k, x - (4 if k % 5 == 0 else 2.4), -a + 10 * k, 0.25)
    g.text(x - 10, 14, "100 mm", 2.4)
    return g.pdf()


def main(folder: str = "."):
    os.makedirs(folder, exist_ok=True)
    for p in PAPER:
        path = os.path.join(folder, f"so101_marks_{p}.pdf")
        with open(path, "wb") as f:
            f.write(draw(p))
        print(path)


if __name__ == "__main__":
    main(*sys.argv[1:2])
