"""The paper sheet for one arm: four marks to touch with the closed fingertips, and the block's two spots. 1:1.

    python -m edwin_real.sheet out/            # marks_letter.pdf and marks_a4.pdf

The sheet's middle is the table's origin (``edwin_sim``'s axes: x to the right seen from arm 1, y away from it). The two
spots are places of the sim's 5 x 5 board, with the same names. Written as a plain PDF, no library: what's drawn is
exactly what's in this file.
"""

from __future__ import annotations

import os
import sys

# mm from the sheet's middle
MARKS = {1: (-110.0, -80.0), 2: (110.0, -80.0), 3: (110.0, 80.0), 4: (-110.0, 80.0)}
CHECK = 4                                    # the mark that checks the other three
SPOTS = {"C2": (-68.0, 0.0), "C4": (68.0, 0.0)}
CROSSES = {5: "C4", 6: "C2"}                 # the crosses in the block's two spots, for an arm that reaches only two of the marks
POINTS = {**MARKS, **{k: SPOTS[s] for k, s in CROSSES.items()}}
TIP = (24.0, 13.0)                           # the closed fingertips' print, seen from above (from the gripper's meshes)
RULER = 100.0
PAPER = {"letter": (279.4, 215.9), "a4": (297.0, 210.0)}
ARM_FROM_MIDDLE = 310.0                      # the base's axis to the sheet's middle, about (the marks measure it)

_K = 72 / 25.4


def points(at=None) -> tuple:
    """The four an arm touches, in order, the check last. ``at``: where its base stands (mm from the sheet's middle), when it's too
    far for all four marks (a hand that points straight down reaches 500 mm): the two marks nearest to it, then the two crosses."""
    if at is None:
        return tuple(MARKS)
    near = sorted(MARKS, key=lambda k: (MARKS[k][0] - at[0]) ** 2 + (MARKS[k][1] - at[1]) ** 2)[:2]
    return (*sorted(near), *CROSSES)


def called(k: int) -> str:
    return f"mark {k}" if k in MARKS else f"the cross in {CROSSES[k]} ({k})"


class _Page:
    """Lines, boxes and words in mm from the page's middle, y up."""

    def __init__(self, size):
        self.w, self.h = size
        self.out = ["1 J 1 j"]

    def _p(self, x, y):
        return f"{(x + self.w / 2) * _K:.3f} {(y + self.h / 2) * _K:.3f}"

    def line(self, x0, y0, x1, y1, width=0.2, grey=0.0):
        self.out.append(f"{grey} G {width * _K:.3f} w {self._p(x0, y0)} m {self._p(x1, y1)} l S")

    def box(self, x, y, w, h, width=0.2, grey=0.0, dash=False):
        self.out.append(f"{grey} G {width * _K:.3f} w {'[3 2] 0 d ' if dash else ''}{self._p(x - w / 2, y - h / 2)} "
                        f"{w * _K:.3f} {h * _K:.3f} re S{' [] 0 d' if dash else ''}")

    def text(self, x, y, s, size=3.0, bold=False, grey=0.0, middle=True):
        """``size``: the letters' height in mm, about."""
        pt = size * _K * 1.38
        if middle:
            x -= _width(s, bold) * pt / _K / 2
        s = s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        self.out.append(f"BT {grey} g /{'B' if bold else 'R'} {pt:.2f} Tf {self._p(x, y)} Td ({s}) Tj ET")

    def pdf(self) -> bytes:
        body = "\n".join(self.out).encode("latin-1")
        objs = [b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
                b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w * _K:.3f} {self.h * _K:.3f}] /Contents 4 0 R "
                "/Resources << /Font << /R 5 0 R /B 6 0 R >> >> >>".encode(),
                b"<< /Length " + str(len(body)).encode() + b" >>\nstream\n" + body + b"\nendstream",
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
        out, at = b"%PDF-1.4\n", []
        for i, o in enumerate(objs):
            at.append(len(out))
            out += f"{i + 1} 0 obj\n".encode() + o + b"\nendobj\n"
        start = len(out)
        out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
        out += b"".join(f"{a:010d} 00000 n \n".encode() for a in at)
        return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()


def _width(s, bold):
    """About how wide Helvetica writes ``s``, in letter sizes: only to centre it."""
    w = sum(0.25 if c in " .,:;'il|!()I" else 0.34 if c in "rtfj-" else 0.83 if c in "MWmw%" else 0.68 if c.isupper()
            else 0.55 for c in s)
    return w * (1.06 if bold else 1.0)


def draw(paper: str) -> bytes:
    g = _Page(PAPER[paper])
    near = -g.h / 2
    g.text(0, 96, "One arm's marks: print at 100 % (actual size), never \"fit to page\"", 2.6, bold=True)
    g.text(0, 91, "Both rulers must measure 100 mm. Tape the sheet flat, all four sides.", 2.4)
    # the edge toward the arm
    g.text(0, -90, "THIS EDGE TOWARD THE ARM", 3.0, bold=True)
    g.text(0, -95.5, f"about {(ARM_FROM_MIDDLE + near) / 10:.0f} cm from this edge to the middle of the arm's base", 2.4)
    for x in (-52, 52):
        g.line(x, -86, x, -97, 0.6)
        g.line(x, -97, x - 3, -92.5, 0.6)
        g.line(x, -97, x + 3, -92.5, 0.6)
    for n, (x, y) in MARKS.items():
        g.box(x, y, *TIP, width=0.3)
        g.line(x - 18, y, x + 18, y, 0.15)
        g.line(x, y - 18, x, y + 18, 0.15)
        side = -1 if x > 0 else 1
        g.text(x + side * 26, y - 3.5, str(n), 7, bold=True)
        if n == CHECK:
            g.text(x + side * 40, y - 1, "the check", 2.4)
    for name, (x, y) in SPOTS.items():
        for s, w in ((30, 0.15), (40, 0.45), (50, 0.15)):
            g.box(x, y, s, s, width=w, grey=0.0 if s == 40 else 0.45)
        g.line(x - 28, y, x + 28, y, 0.15, 0.45)
        g.line(x, y - 28, x, y + 28, 0.15, 0.45)
        g.text(x, y + 30.5, name, 5, bold=True)
        g.text(x, y - 33, "the block starts here" if name == "C2" else "the block goes here", 2.4)
        g.text(x, y - 37, "thick line: 40 mm; thin: 30 and 50", 1.8, grey=0.35)
    g.line(-4, 0, 4, 0, 0.3)
    g.line(0, -4, 0, 4, 0.3)
    # the rulers
    a, b = RULER / 2, -58.0
    g.line(-a, b, a, b, 0.25)
    for k in range(11):
        g.line(-a + 10 * k, b, -a + 10 * k, b + (4 if k % 5 == 0 else 2.4), 0.25)
    g.text(0, b - 5, "100 mm", 2.4)
    x = 126.0
    g.line(x, -a, x, a, 0.25)
    for k in range(11):
        g.line(x, -a + 10 * k, x - (4 if k % 5 == 0 else 2.4), -a + 10 * k, 0.25)
    g.text(x - 11, 14, "100 mm", 2.4)
    return g.pdf()


def main(folder: str = "."):
    os.makedirs(folder, exist_ok=True)
    for p in PAPER:
        path = os.path.join(folder, f"marks_{p}.pdf")
        with open(path, "wb") as f:
            f.write(draw(p))
        print(path)


if __name__ == "__main__":
    main(*sys.argv[1:2])
