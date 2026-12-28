"""A planned move, drawn: six moments, each from the side and from above. An SVG file, nothing else needed.

    python -m edwin_real.draw last_move.json place.json out.svg
"""

from __future__ import annotations

import sys

import numpy as np

from edwin_real import model as M
from edwin_real import move, sheet
from edwin_real.paths import Caps, check_file, legs, pace
from edwin_real.place import Place

W, H_SIDE, H_TOP, GAP, HEAD = 330, 300, 390, 16, 62
SIDE = (-0.40, 0.26, 0.0, 0.60)          # y from, y to, z from, z to (m)
TOP = (-0.275, 0.275, -0.39, 0.26)       # x from, x to, y from, y to
FILL = ("#8d99a6", "#a9b3bd", "#97a2ae", "#a9b3bd", "#97a2ae", "#46525e")
BLOCK, LINE = "#e8833a", "#2b3138"
BASE = 0.055                             # m, half the base's plate; its body stands inside it


def moments(d: dict, speed: float = 1.0) -> list[dict]:
    """The six moments of a move: joints, fingers, where the block is (None: in the hand), the time, the words."""
    d = check_file(d)
    mv = legs(d)
    fine = [pace(p, Caps.slow(speed)) for p, _ in mv.legs]
    z = [M.hand_point(f.q)[:, 2] for f in fine]
    over = int(np.nonzero(z[0] >= z[0][-1] + 0.055)[0][-1])
    up = int(np.nonzero(z[1] >= z[1][0] + 0.055)[0][0])
    down = int(np.nonzero(z[1] >= z[1][-1] + 0.055)[0][-1])
    mid = (up + down) // 2
    t1, t2 = fine[0].seconds, fine[0].seconds + fine[1].seconds
    a, b = mv.info["grip_start"], mv.legs[0][1]
    side = d.get("side_mm", 40.0)
    to = d["to"]

    def m(q, grip, held, at, t, words):
        return dict(q=q, grip=grip, held=held, at=at, t=t, words=words)

    return [m(fine[0].q[0], a, False, "from", 0.0, ("1. Home", "the fingers open")),
            m(fine[0].q[over], a, False, "from", fine[0].t[over], ("2. Over the block", "6 cm above, pointing straight down")),
            m(fine[0].q[-1], b, True, "from", t1, ("3. Down, and it closes", f"on the {side:.0f} mm block, tips 1 cm off the table")),
            m(fine[1].q[mid], b, True, None, t1 + fine[1].t[mid], ("4. Carrying it", "6 cm above the table")),
            m(fine[1].q[-1], b, True, None, t2, (f"5. Down on {to}, and it opens", "it lets go 1 to 2 mm above the paper")),
            m(fine[2].q[-1], a, False, "to", t2 + fine[2].seconds, ("6. Back Home", "the block stays where it was put"))]


def _hull(p):
    """The outline of points in the plane, in order (monotone chain)."""
    p = sorted(map(tuple, np.round(p, 5)))

    def half(p):
        out = []
        for c in p:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (c[1] - out[-2][1]) -
                                    (out[-1][1] - out[-2][1]) * (c[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(c)
        return out[:-1]

    return np.array(half(p) + half(p[::-1]))


def _hand_parts(grip: float):
    """The hand (its barrel and palm) and the two fingers as they stand, sizes from the model's meshes."""
    a = np.linspace(0, 6.3, 24)
    barrel = np.array([[0.033 * np.cos(t), 0.033 * np.sin(t), z] for t in a for z in (0.0, 0.036)])
    palm = np.array([[x * i, y * j, z] for i in (-1, 1) for j in (-1, 1) for x, y, z in
                     ((0.033, 0.033, 0.030), (0.030, 0.045, 0.046), (0.025, 0.045, 0.062), (0.017, 0.036, 0.078))])
    gap, tip, w = M.width_for(grip) / 2, M.tip_z(grip), M.FINGER_WIDE / 2
    out = []
    for s in (-1, 1):
        root = 0.030 + 0.25 * gap
        out.append(np.array([[x, s * y, z] for x in (-w, w) for y, z in
                             ((root - 0.008, 0.064), (root + 0.012, 0.064), (gap + 0.018, 0.115), (gap + 0.007, tip), (gap, tip),
                              (gap, 0.115))]))
    return out + [barrel, palm]


def svg(d: dict, place: Place, speed: float = 1.0, start: str = "C2") -> str:
    side = d.get("side_mm", 40.0) / 1000
    lift = d.get("height_mm", 0.0) / 1000
    where = move.places()
    A, B = np.r_[where[start], lift + side / 2], np.r_[where[d["to"]], lift + side / 2]
    cube = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * side / 2
    steps = moments(d, speed)
    cols, rows = 3, 2
    pw, ph = W + GAP, HEAD + H_SIDE + H_TOP + 2 * GAP
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{cols * pw + GAP}" height="{rows * ph + GAP}" '
           f'viewBox="0 0 {cols * pw + GAP} {rows * ph + GAP}" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="100%" height="100%" fill="#ffffff"/>']

    def scale(box, w, h):
        k = min(w / (box[1] - box[0]), h / (box[3] - box[2]))
        return lambda p: np.c_[(np.asarray(p)[:, 0] - box[0]) * k, h - (np.asarray(p)[:, 1] - box[2]) * k]

    def poly(pts, fill, ox, oy, stroke=LINE, width=1.0, more=""):
        s = " ".join(f"{x + ox:.1f},{y + oy:.1f}" for x, y in pts)
        out.append(f'<polygon points="{s}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round" {more}/>')

    hold = None
    for i, m in enumerate(steps):
        ox, oy = GAP + (i % cols) * pw, GAP + (i // cols) * ph
        R, p = M.frames(m["q"])
        parts = [(FILL[k], p[k] + pts @ R[k].T) for k, pts in enumerate(M.outline(False)[:5])]
        parts += [(FILL[5], p[5] + pts @ R[5].T) for pts in _hand_parts(m["grip"])]
        parts = [(c, place.to_table(x)) for c, x in parts]
        hand_R, hand_p = place.R @ R[5], place.to_table(p[5][None])[0]
        if i == 2:
            hold = (hand_R.T @ (A - hand_p), hand_R.T)
        if m["at"] == "from":
            block = A + cube
        elif m["at"] == "to":
            block = B + cube
        else:
            block = hand_p + (hold[0] + cube @ hold[1].T) @ hand_R.T
        parts.append((BLOCK, block))
        out.append(f'<text x="{ox}" y="{oy + 20}" font-size="17" font-weight="bold" fill="{LINE}">{m["words"][0]}</text>')
        out.append(f'<text x="{ox}" y="{oy + 39}" font-size="13" fill="#59636e">{m["words"][1]}</text>')
        out.append(f'<text x="{ox + W}" y="{oy + 20}" font-size="13" text-anchor="end" fill="#59636e">{m["t"]:.0f} s</text>')
        base = place.to_table(np.array([[x, y, z] for x in (-BASE, BASE) for y in (-BASE, BASE) for z in (0, 0.02)]))
        body = place.to_table(np.array([[0.045 * np.cos(t), 0.045 * np.sin(t), z] for t in np.linspace(0, 6.3, 24)
                                        for z in (0.0, 0.13)]))
        # from the side: y to the right, z up
        y0 = oy + HEAD - 10
        f = scale(SIDE, W, H_SIDE)
        out.append(f'<rect x="{ox}" y="{y0}" width="{W}" height="{H_SIDE + 8}" fill="#f5f6f7"/>')
        out.append(f'<rect x="{ox}" y="{y0 + H_SIDE}" width="{W}" height="8" fill="#c9b79c"/>')
        for c, x in [("#6f7b87", base), ("#7d8894", body)] + sorted(parts, key=lambda a: a[1][:, 0].mean()):
            poly(_hull(f(x[:, [1, 2]])), c, ox, y0)
        out.append(f'<text x="{ox + 8}" y="{y0 + 18}" font-size="12" fill="#59636e">from the side</text>')
        # from above: x to the right, y up
        y1 = y0 + H_SIDE + 8 + GAP
        out.append(f'<clipPath id="c{i}"><rect x="{ox}" y="{y1}" width="{W}" height="{H_TOP}"/></clipPath>')
        out.append(f'<g clip-path="url(#c{i})"><rect x="{ox}" y="{y1}" width="{W}" height="{H_TOP}" fill="#e9dfcf"/>')
        flat = scale(TOP, W, H_TOP)

        def f(p, flat=flat, ox=ox, y1=y1):
            return flat(p) + [ox, y1]

        w, h = np.array(sheet.PAPER["letter"]) / 2000
        poly(f(np.array([[-w, -h], [w, -h], [w, h], [-w, h]])), "#ffffff", 0, 0, "#b9b9b9")
        for n, (x, y) in sheet.MARKS.items():
            q = f(np.array([[x, y]]) / 1000)[0]
            out.append(f'<text x="{q[0]:.1f}" y="{q[1] + 4:.1f}" font-size="12" text-anchor="middle" fill="#9aa2aa">{n}</text>')
        for name, (x, y) in sheet.SPOTS.items():
            c = np.array([[x, y]]) / 1000 + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * side / 2
            poly(f(c), "none", 0, 0, "#8a8a8a", 1.2)
            q = f(np.array([[x, y - 36]]) / 1000)[0]
            out.append(f'<text x="{q[0]:.1f}" y="{q[1]:.1f}" font-size="12" text-anchor="middle" fill="#59636e">{name}</text>')
        for c, x in [("#6f7b87", base), ("#7d8894", body)] + sorted(parts, key=lambda a: a[1][:, 2].mean()):
            poly(_hull(f(x[:, :2])), c, 0, 0, more='fill-opacity="0.85"')
        out.append(f'<text x="{ox + 8}" y="{y1 + 18}" font-size="12" fill="#59636e">from above</text></g>')
    return "\n".join(out + ["</svg>"]) + "\n"


def main(path, place, to):
    import json

    with open(path) as f:
        d = json.load(f)
    with open(to, "w", newline="\n") as f:
        f.write(svg(d, Place.load(place)))
    print(to)


if __name__ == "__main__":
    main(*sys.argv[1:4])
