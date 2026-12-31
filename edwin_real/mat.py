"""What lies on the table under a game: the board and every cube's waiting place, on sheets to tape together. 1:1.

    python -m edwin_real.mat out/ [--table square] [--scene tictactoe]        # mat_tictactoe_square_letter.pdf, ..._a4.pdf

Its cross is the table's origin, as on the marks sheet (``sheet.py``), which goes on it for the marks, inside the four corners
drawn for it, and comes off again. x to the right, y up, seen from above. The numbers are the game's own (``edwin_sim``'s layout).
"""

from __future__ import annotations

import argparse
import math
import os

import numpy as np

from edwin_real import tables
from edwin_real.sheet import _K, PAPER, _Page

EDGE = 8.0                                   # mm of each sheet left white: printers don't reach it
SCENES = {"tictactoe": "3x3", "tictactoe4": "4x4"}


class _Pages(_Page):
    """The same words and lines, on a big sheet cut into pages: each page shows its window of it."""

    def __init__(self, paper):
        super().__init__((0, 0))
        self.paper = paper

    def _p(self, x, y):
        return f"{x * _K:.3f} {y * _K:.3f}"

    def pdf(self, x0, y0, x1, y1) -> tuple[bytes, int, int]:
        W, H = self.paper
        w, h = W - 2 * EDGE, H - 2 * EDGE
        nx, ny = math.ceil((x1 - x0) / w), math.ceil((y1 - y0) / h)
        if math.ceil((x1 - x0) / h) * math.ceil((y1 - y0) / w) < nx * ny:                 # the other way round takes fewer
            W, H, w, h = H, W, h, w
            nx, ny = math.ceil((x1 - x0) / w), math.ceil((y1 - y0) / h)
        x0, y0 = (x0 + x1 - nx * w) / 2, (y0 + y1 - ny * h) / 2                 # the drawing in the middle of the sheets
        body, objs = "\n".join(self.out), []
        for j in reversed(range(ny)):
            for i in range(nx):
                p = _Page((W, H))
                p.box(0, 0, w, h, 0.15, 0.6, dash=True)
                p.text(-w / 2 + 3, H / 2 - EDGE + 2.0, f"row {ny - j} of {ny} from the top, sheet {i + 1} of {nx} from the left: cut along the dashes, tape edge to edge",
                       2.2, grey=0.4, middle=False)
                clip = f"q {EDGE * _K:.3f} {EDGE * _K:.3f} {w * _K:.3f} {h * _K:.3f} re W n 1 0 0 1 {(EDGE - x0 - i * w) * _K:.3f} {(EDGE - y0 - j * h) * _K:.3f} cm\n"
                objs.append((clip + body + "\nQ\n" + "\n".join(p.out)).encode("latin-1"))
        n = len(objs)
        every = [b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
                 f"<< /Type /Pages /Kids [{' '.join(f'{5 + 2 * k} 0 R' for k in range(n))}] /Count {n} >>".encode(),
                 b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
        for k, o in enumerate(objs):
            every += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W * _K:.3f} {H * _K:.3f}] /Contents {6 + 2 * k} 0 R "
                      "/Resources << /Font << /R 3 0 R /B 4 0 R >> >> >>".encode(),
                      b"<< /Length " + str(len(o)).encode() + b" >>\nstream\n" + o + b"\nendstream"]
        out, at = b"%PDF-1.4\n", []
        for i, o in enumerate(every):
            at.append(len(out))
            out += f"{i + 1} 0 obj\n".encode() + o + b"\nendobj\n"
        start = len(out)
        out += f"xref\n0 {len(every) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{a:010d} 00000 n \n".encode() for a in at)
        return out + f"trailer\n<< /Size {len(every) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode(), nx, ny


def draw(scene: str, table: str, paper: str):
    from edwin_game.board import stand_in

    settings = {"robot": "gen3_lite", "arms": 3, **({"table": table} if table else {})}
    t = stand_in(scene, settings)
    seats, g = tables.seats_of(settings), _Pages(PAPER[paper])
    cells = [p for p in t.places.values() if p.kind == "cell"]
    slots = {}
    for k, p in t.places.items():
        if p.kind == "slot":
            slots.setdefault(p.owner, []).append(p)
    n = round(math.sqrt(len(cells)))
    pitch, side = 1000 * t.L.SIZES["ttt_pitch"][n], 1000 * next(p.size[0] for p in t.pieces.values() if p.movable)
    half = n * pitch / 2
    for k in range(n + 1):
        v = -half + k * pitch
        g.line(v, -half, v, half, 1.2)
        g.line(-half, v, half, v, 1.2)
    for who, ps in slots.items():
        for p in ps:
            x, y = 1000 * np.asarray(p.xy)
            g.box(x, y, side, side, 0.5)
            for s in (-1, 1):
                g.line(x + s * (side / 2 + 1), y, x + s * (side / 2 + 5), y, 0.2)
                g.line(x, y + s * (side / 2 + 1), x, y + s * (side / 2 + 5), 0.2)
            # small and grey: a person reads it, a player's camera doesn't
            g.text(x, y - 1, f"player {who}, {'red' if who in (1, 3) else 'blue'}", 2.0, grey=0.5)
    g.line(-5, 0, 5, 0, 0.2)
    g.line(0, -5, 0, 5, 0.2)
    for name, (w, h) in PAPER.items():                       # the marks sheet's corners
        for a in (-1, 1):
            for b in (-1, 1):
                x, y = a * w / 2, b * h / 2
                g.line(x, y, x - 8 * a, y, 0.15, 0.55)
                g.line(x, y, x, y - 8 * b, 0.15, 0.55)
    x0 = min([-half, *[1000 * p.xy[0] - side for ps in slots.values() for p in ps]]) - 14
    y0 = min([-half, *[1000 * p.xy[1] - side for ps in slots.values() for p in ps]]) - 6
    x1 = max([half, *[1000 * p.xy[0] + side for ps in slots.values() for p in ps]]) + 14
    y1 = max([half, *[1000 * p.xy[1] + side for ps in slots.values() for p in ps]]) + 6
    from edwin_sim import three_arms as T

    ends = {}
    for a in T.ARMS:
        ends[seats[a]] = np.asarray(t.L.arm_base_pose(a)[0][:2])
    at = (90.0, half + 72.0)                                 # the free corner past the cubes of the shared arm's player
    lines = [f"{SCENES[scene]} board: print at 100 %, not \"fit to page\"", f"each cell {pitch:.0f} mm, each cube {side:.0f} mm"]
    for r, b in sorted(ends.items()):
        k = int(np.argmax(np.abs(b)))
        lines.append(f"arm {r}: past the {('left', 'bottom')[k] if b[k] < 0 else ('right', 'top')[k]} edge")
    x1 = max(x1, 170.0)
    for i, s in enumerate(lines):
        g.text(at[0], at[1] - 6 * i, s, 2.6, bold=i == 0, middle=False)
    return g.pdf(x0, y0, x1, y1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=".")
    ap.add_argument("--table", default="", choices=("", "square"))
    ap.add_argument("--scene", choices=sorted(SCENES))
    a = ap.parse_args()
    os.makedirs(a.folder, exist_ok=True)
    for s in [a.scene] if a.scene else SCENES:
        for p in PAPER:
            data, nx, ny = draw(s, a.table, p)
            f = os.path.join(a.folder, f"mat_{SCENES[s]}{'_' + a.table if a.table else ''}_{p}.pdf")
            with open(f, "wb") as o:
                o.write(data)
            print(f"{f}: {nx} x {ny} sheets")


if __name__ == "__main__":
    main()
