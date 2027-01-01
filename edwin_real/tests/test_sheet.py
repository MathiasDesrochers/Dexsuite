"""The paper under the grid, read back from its own PDF: every grey square under its pocket, the marks, the outlines, the rulers, in printed millimetres."""

import math
import re

import numpy as np
import pytest

from edwin_real import sheet

MM = 25.4 / 72
W, H = sheet.LETTER
WIDE, HIGH = W - 2 * sheet.EDGE, H - 2 * sheet.EDGE


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    """[(what its words say, its boxes and lines in the sheet's own mm)]"""
    import subprocess
    import sys

    d = tmp_path_factory.mktemp("sheet")
    subprocess.run([sys.executable, "-m", "edwin_real.sheet", str(d)], check=True, capture_output=True)
    pdf = (d / "grid_sheet_letter.pdf").read_bytes().decode("latin-1")
    assert "/PrintScaling /None" in pdf
    assert {tuple(round(float(v) * MM, 1) for v in m) for m in re.findall(r"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", pdf)} == {(W, H)}
    out = []
    for s in re.findall(r"stream\n(.*?)endstream", pdf, re.S):
        m = re.search(r"row (\d) of (\d) from the top, sheet (\d) of (\d)", s)
        by = re.search(r"1 0 0 1 ([-\d.]+) ([-\d.]+) cm\n(.*?)\nQ\n", s, re.S)                               # the part of the sheet on this page, and how far it's moved
        dx, dy, s = (float(by[1]) * MM, float(by[2]) * MM, by[3]) if by else (0.0, 0.0, s)
        n = lambda t: [[float(v) * MM for v in x] for x in t]                                                # noqa: E731
        fills = n(re.findall(r"0\.5 g ([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+) re f", s))
        boxes = n(re.findall(r"([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+) re S", s))
        lines = n(re.findall(r"([-\d.]+) ([-\d.]+) m ([-\d.]+) ([-\d.]+) l S", s))
        fills, boxes = ([[x + dx, y + dy, w, h] for x, y, w, h in t] for t in (fills, boxes))
        out.append((tuple(map(int, m.groups())) if m else None, fills, boxes, [[a + dx, b + dy, c + dx, d + dy] for a, b, c, d in lines]))
    return out


def on_sheet(page):
    """Its shapes, moved from the page's corner to the sheet's middle."""
    (j, ny, i, nx), fills, boxes, lines = page
    x0, y0 = (i - 1 - nx / 2) * WIDE - sheet.EDGE, (ny / 2 - j) * HIGH - sheet.EDGE
    mid = lambda b: (b[0] + b[2] / 2 + x0, b[1] + b[3] / 2 + y0, b[2], b[3])                                  # noqa: E731
    return [mid(b) for b in fills], [mid(b) for b in boxes], [(a[0] + x0, a[1] + y0, a[2] + x0, a[3] + y0) for a in lines]


def test_one_to_one(pages):
    parts = [on_sheet(p) for p in pages if p[0]]
    assert len(parts) == 9 and len(pages) == 10
    grey = [b for p in parts for b in p[0]]
    for p in sheet.GRID["pockets"]:
        near = [b for b in grey if math.dist(b[:2], p) < 5]
        assert near and all(math.dist(b[:2], p) < 0.05 and abs(b[2] - 40) < 0.05 and abs(b[3] - 40) < 0.05 for b in near)
    assert all(min(math.dist(b[:2], p) for p in sheet.GRID["pockets"]) < 0.05 for b in grey)
    marks = [b for p in parts for b in p[1] if abs(b[2] - sheet.TIP[0]) < 0.05 and abs(b[3] - sheet.TIP[1]) < 0.05]
    for k, v in sheet.POINTS.items():
        assert min(math.dist(b[:2], v) for b in marks) < 0.05, k
    long = [x for p in parts for x in p[2] if abs(math.dist(x[:2], x[2:]) - sheet.RULER) < 0.05]
    assert any(abs(x[0] - x[2]) < 0.01 for x in long) and any(abs(x[1] - x[3]) < 0.01 for x in long)          # one ruler each way


def test_the_test_piece_lies_over_two_cells():
    (x0, x1), (y0, y1) = sheet.test_outline()
    assert x0 < -60 < 0 < x1 and y0 < 0 < y1
    assert x1 - x0 == pytest.approx(sheet.GRID["test"]["y"][1] - sheet.GRID["test"]["y"][0])


def test_each_arm_touches_what_is_near():
    from fourarms.board import BASES

    for a in (2, 3, 4):
        ks = sheet.points(BASES[a])
        assert len(set(ks)) == 4 and all(math.dist(sheet.POINTS[k], BASES[a][:2]) < 480 for k in ks)
        assert np.linalg.matrix_rank(np.array([sheet.POINTS[k] for k in ks[:3]]) - sheet.POINTS[ks[0]]) == 2           # not on one line
