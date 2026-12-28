"""Where a Gen3 lite can hold its own camera to look at the board: on paper (MuJoCo kinematics, no physics, no pictures).

    python -m edwin_sim.lookpose --out look.json [--fig look.png]      # every base distance from 0.26 to 0.42 m

One arm, its base straight on the table, facing the table's centre. A look pose puts the camera in the upright plane
through the base and the centre, level (the picture's wide side stays parallel to the table), so the four arms can use
the same one, turned. Definitions, fixed before the first run:
- The camera: ``gen3lite_camera.json``, 69 x 42 deg. "In the picture" keeps 5 % of each half side free.
- A pose counts when the joints stay 5 deg inside Kinova's limits, nothing of the arm, the gripper, the camera or the
  collar touches anything else of the arm (convex hulls, 5 mm kept around the camera and the collar) nor comes within
  10 mm of the table, and the camera stands on the arm's own side of the centre.
- A square of the table is "held whole" when its border, on the table and 40 mm above it (a piece's top), is in the
  picture with nothing of the arm in front, the fingers closed or open.
- The view's steepness: the angle over the table of the line from the board's centre to the camera (90 = from above).
- The picture is upright with the fingers at its bottom ("fingers low"), or upside down with the fingers at its top and
  then turned by the code ("fingers high"): the wrist decides.
- Connect Four's rack: a box standing on the table's diagonal, held whole when its 8 corners are in the picture and
  nothing of the arm is in front of the side it shows.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from edwin_sim.gen3lite_camera import camera_on_gripper

XML = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dexsuite", "models", "manipulators",
                   "gen3_lite", "assets", "gen3_lite.xml")
FOV_H, FOV_V, RES = 69.0, 42.0, (1920, 1080)
KEEP = 0.95                                             # of each half side of the picture
LIMITS = np.radians([154.0, 150.0, 150.0, 149.0, 145.0, 149.0])     # Kinova's user guide
LIMIT_KEEP = math.radians(5.0)
SOLID_KEEP, TABLE_KEEP = 0.005, 0.010                   # m
PIECE_H = 0.040                                         # m, a piece's top
FINGERS = {"closed": -0.09, "open": 0.90}
TH, TV = math.tan(math.radians(FOV_H / 2)), math.tan(math.radians(FOV_V / 2))
F_PX = RES[1] / 2 / TV                                  # px: the picture's focal length


class Arm:
    """One Gen3 lite with its camera and collar at the origin, facing +x."""

    def __init__(self, xml: str = XML):
        import mujoco

        self.mj = mujoco
        self.cam = camera_on_gripper()
        spec = mujoco.MjSpec.from_file(xml)
        grip = spec.body("gripper_base_link")
        for s in self.cam["solids"]:
            b = grip.add_body(name=s["name"], pos=list(s["pos"]), quat=_quat(s["R"]))
            g = b.add_geom()
            g.name = s["name"]
            g.type = mujoco.mjtGeom.mjGEOM_BOX if s["shape"] == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
            g.size = list(s["size"] / 2) if s["shape"] == "box" else [s["size"][0], s["size"][1] / 2, 0]
            g.mass = 0.0
            g.group = 5
            g.margin = SOLID_KEEP
        g = spec.worldbody.add_geom()
        g.name, g.type = "table", mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [2, 2, 0.1]
        g.margin = TABLE_KEEP
        g.group = 4
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        names = [self.m.joint(i).name for i in range(self.m.njnt)]
        self.q = [self.m.jnt_qposadr[names.index(f"joint_{k}")] for k in range(1, 7)]
        self.v = [self.m.jnt_dofadr[names.index(f"joint_{k}")] for k in range(1, 7)]
        self.f = {n: self.m.jnt_qposadr[names.index(n)] for n in names if "finger" in n}
        self.grip = self.m.body("gripper_base_link").id
        self.wrist = self.m.body("upper_wrist_link").id
        self.cam_body = self.m.body("camera").id
        self.fingers("closed")
        self.always = self.touching(np.zeros(6))      # link pairs whose hulls overlap in the straight-up pose
        self._seeds()

    def fingers(self, how):
        a = FINGERS[how] if isinstance(how, str) else float(how)
        tip = 0.149 - 0.676 * a             # the joint ties of gen3_lite.xml
        for n, v in (("right_finger_bottom_joint", a), ("left_finger_bottom_joint", -a), ("right_finger_tip_joint", tip),
                     ("left_finger_tip_joint", tip)):
            self.d.qpos[self.f[n]] = v

    def fk(self, q):
        self.d.qpos[self.q] = q
        self.mj.mj_kinematics(self.m, self.d)
        self.mj.mj_comPos(self.m, self.d)
        return self.d.xpos[self.grip].copy(), self.d.xmat[self.grip].reshape(3, 3).copy()

    def camera(self, q):
        """(lens, T (4, 4)): the camera's place in the world for these joints."""
        p, R = self.fk(q)
        T = np.eye(4)
        T[:3, :3] = R @ self.cam["T"][:3, :3]
        T[:3, 3] = p + R @ self.cam["lens"]
        return T[:3, 3].copy(), T

    def touching(self, q) -> set:
        self.d.qpos[self.q] = q
        self.mj.mj_fwdPosition(self.m, self.d)
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            a, b = (self._name(int(g)) for g in (c.geom1, c.geom2))
            if {a, b} == {"base_link", "table"} or ("finger" in a and "finger" in b):
                continue
            out.add(tuple(sorted((a, b))))
        return out

    def _name(self, g):
        return self.m.geom(g).name or self.m.body(self.m.geom_bodyid[g]).name

    # ------------------------------------------------------------------ inverse kinematics
    def _seeds(self):
        """The arm in its upright plane (joint 1 at 0, joint 4 at +-90 deg: joint 5 then bends in that plane): where
        joint 5 is and how the forearm points. (gen3_lite.xml's own ``home`` and ``retract`` poses have joint 4 at 0,
        as on Kinova's bigger Gen3: on the lite they bend the wrist sideways.)"""
        a, b = np.meshgrid(np.radians(np.arange(-145, 146, 5)), np.radians(np.arange(-145, 146, 5)), indexing="ij")
        self.sq = np.column_stack([a.ravel(), b.ravel()])
        w, p = [], []
        for q2, q3 in self.sq:
            _, R = self.fk([0, q2, q3, math.pi / 2, 0, 0])
            x = self.d.xpos[self.wrist]
            w.append((x[0], x[2]))
            p.append(math.atan2(R[0, 2], R[2, 2]))      # the gripper's axis from upright, joint 5 at 0
        self.sw, self.sp = np.array(w), np.array(p)
        self.s5 = {}
        for s4 in (1, -1):
            _, R = self.fk([0, 0, 0, s4 * math.pi / 2, 0.3, 0])
            self.s5[s4] = 1.0 if math.atan2(R[0, 2], R[2, 2]) > 0 else -1.0
        self.fk(np.zeros(6))
        self.l5 = abs(float(self.d.xpos[self.grip][2] - self.d.xpos[self.wrist][2]))

    def solve(self, lens, R_cam):
        """Every way found to put the camera there: joint angles (6,), at most one per elbow side and wrist side."""
        Rg = R_cam @ self.cam["T"][:3, :3].T
        pg = lens - Rg @ self.cam["lens"]
        gz = Rg[:, 2]
        w = pg - self.l5 * gz
        d = np.linalg.norm(self.sw - w[[0, 2]], axis=1)
        out = []
        for side in (-1, 1):
            k = np.where(np.sign(self.sq[:, 1]) == side)[0]
            i = k[np.argmin(d[k])]
            if d[i] > 0.06:
                continue
            for s4 in (1, -1):
                q5 = _wrap(self.s5[s4] * (math.atan2(gz[0], gz[2]) - self.sp[i]))
                q = np.array([0.0, *self.sq[i], s4 * math.pi / 2, q5, 0.0])
                if abs(q5) > LIMITS[4]:
                    continue
                _, R = self.fk(q)
                x = R.T @ Rg[:, 0]
                q[5] = math.atan2(x[1], x[0])
                if abs(q[5]) > LIMITS[5]:
                    continue
                q, ok = self._dls(q, pg, Rg)
                if ok and np.all(np.abs(q) <= LIMITS - LIMIT_KEEP):
                    out.append(q)
        return out

    def _dls(self, q, pg, Rg, iters=60):
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, R = self.fk(q)
            ep, er = pg - p, _rotvec(Rg @ R.T)
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                return q, True
            if np.linalg.norm(er) > 2.0:
                return q, False
            self.mj.mj_jac(self.m, self.d, jp, jr, p, self.grip)
            J = np.vstack([jp[:, self.v], 0.3 * jr[:, self.v]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), np.r_[ep, 0.3 * er])
            n = np.max(np.abs(dq))
            q = q + dq * min(1.0, 0.3 / max(n, 1e-9))
        return q, False

    # ------------------------------------------------------------------ what hides what
    def hidden(self, q, lens, pts) -> np.ndarray:
        """Which points have something of this arm between them and the lens."""
        self.d.qpos[self.q] = q
        self.mj.mj_kinematics(self.m, self.d)
        v = pts - lens
        n = np.linalg.norm(v, axis=1)
        gid, hit = np.zeros(len(pts), np.int32), np.zeros(len(pts))
        groups = np.array([0, 1, 1, 0, 0, 1], np.uint8)          # the seen meshes, the camera and the collar
        self.mj.mj_multiRay(self.m, self.d, lens, np.ascontiguousarray((v / n[:, None]).ravel()), groups, True,
                            self.cam_body, gid, hit, None, len(pts), 10.0)
        return (hit >= 0) & (hit < n - 1e-3)


def strain(q):
    """How close the joints are to Kinova's limits: 0 in the middle, 1 at a limit."""
    return float(np.max(np.abs(q) / LIMITS))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _quat(R):
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return list(q)


def _rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)
    return v / s * a if s > 1e-9 else np.array([a, 0.0, 0.0])


# ====================================================================== the picture's geometry
def camera_axes(pitch_deg, flip):
    """(3, 3) columns right, up, back of a level camera facing +x and looking ``pitch_deg`` below the horizon."""
    a = math.radians(pitch_deg)
    view, up = np.array([math.cos(a), 0, -math.sin(a)]), np.array([math.sin(a), 0, math.cos(a)])
    if flip:
        up = -up
    return np.column_stack([np.cross(view, up), up, -view])


def project(R_cam, lens, pts):
    """(x, y) in half sides of the picture (inside when both are within +-1) and the depth."""
    c = (np.asarray(pts) - lens) @ R_cam
    z = -c[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([c[..., 0] / z / TH, c[..., 1] / z / TV], -1), z


def in_picture(R_cam, lens, pts, keep=KEEP):
    xy, z = project(R_cam, lens, pts)
    return (z > 0.05) & np.all(np.abs(xy) <= keep, -1)


def border(half, x0, n=15, heights=(0.0, PIECE_H)):
    """Points on the border of a square of the table around (x0, 0), at each height."""
    s = np.linspace(-half, half, n)
    one = np.r_[np.c_[s, np.full(n, -half)], np.c_[s, np.full(n, half)], np.c_[np.full(n, -half), s], np.c_[np.full(n, half), s]]
    return np.concatenate([np.c_[one[:, 0] + x0, one[:, 1], np.full(len(one), h)] for h in heights])


def rack_points(x0, size, n=9):
    """The rack's corners (8, 3), and points over each of its two faces, for a rack on the diagonal at (x0, 0)."""
    w, t, h = size
    u, v = np.array([1.0, 1.0]) / math.sqrt(2), np.array([-1.0, 1.0]) / math.sqrt(2)
    at = lambda a, b, z: np.r_[np.array([x0, 0.0]) + a * u + b * v, z]
    corners = np.array([at(a, b, z) for a in (-w / 2, w / 2) for b in (-t / 2, t / 2) for z in (0.0, h)])
    faces = [np.array([at(a, s * (t / 2 + 1e-3), z) for a in np.linspace(-w / 2, w / 2, n) for z in np.linspace(0, h, n)])
             for s in (-1, 1)]
    return corners, faces


# ====================================================================== the search
def reachable(arm, xs, zs, pitches, say=None):
    """Every camera place (x from the base's axis, z over the table, pitch, way up) an arm can hold."""
    out, n, t0 = [], 0, time.time()
    for x in xs:
        for z in zs:
            for p in pitches:
                for flip in (False, True):
                    n += 1
                    R, lens = camera_axes(p, flip), np.array([x, 0.0, z])
                    best = None
                    for q in arm.solve(lens, R):
                        if arm.touching(q) - arm.always:
                            continue
                        ease = strain(q)
                        if best is None or ease < best[0]:
                            best = (ease, q)
                    if best:
                        out.append({"x": float(x), "z": float(z), "pitch": float(p), "flip": flip, "q": best[1]})
        if say:
            say(f"x {x:.2f}: {len(out)} of {n}, {time.time() - t0:.0f} s")
    return out


def widest(cams, D, halves):
    """The largest half square each camera's picture can hold (no arm yet): (len(cams),), 0 when none."""
    best = np.zeros(len(cams))
    for h in halves:
        c = np.array([[D + sx * h, sy * h, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, PIECE_H)])
        ok = np.array([bool(np.all(in_picture(k["R"], k["lens"], c))) for k in cams])
        best[ok] = h
        if not ok.any():
            break
    return best


def steepness(k, D):
    return math.degrees(math.atan2(k["lens"][2], D - k["lens"][0]))


def clear(arm, k, pts):
    """No point hidden by the arm itself, the fingers closed and open."""
    for how in FINGERS:
        arm.fingers(how)
        if arm.hidden(k["q"], k["lens"], pts).any():
            return False
    return True


def row(arm, k, D, half):
    """What one look pose gives on a board of half width ``half``."""
    px = lambda x: float(F_PX / 1000.0 / project(k["R"], k["lens"], np.array([x, 0.0, PIECE_H]))[1])
    return {"board_mm": round(2000 * half), "steep_deg": round(steepness(k, D), 1),
            "camera_mm_from_centre": round(1000 * (D - k["x"])), "camera_mm_up": round(1000 * k["z"]),
            "pitch_deg": k["pitch"], "fingers": "high" if k["flip"] else "low",
            "q_deg": [round(math.degrees(v), 1) for v in k["q"]],
            "px_per_mm_near_far": [round(px(D - half), 2), round(px(D + half), 2)]}


def boards(arm, cams, D, bands, halves):
    """For each band of steepness, the pose whose picture holds the widest square whole."""
    wide = widest(cams, D, halves)
    steep = np.array([steepness(k, D) for k in cams])
    own = np.array([k["x"] <= D for k in cams])
    out = {}
    for lo, hi in bands:
        idx = np.where((steep >= lo) & (steep < hi) & own & (wide > 0))[0]
        got = None
        for h in sorted(set(wide[idx]), reverse=True):
            same = idx[wide[idx] >= h - 1e-9]
            same = sorted(same, key=lambda i: strain(cams[i]["q"]))
            for i in same:
                if clear(arm, cams[i], border(h, D)):
                    got = (cams[i], h)
                    break
            if got:
                break
        out[f"{lo}-{hi}"] = dict(row(arm, *_two(got, D)), pose=got[0]) if got else None
    return out


def _two(got, D):
    return got[0], D, got[1]


def seen_table(arm, k, D, step=0.02, half=0.60):
    """(grid of forward, sideways from the table's centre, seen or not): the table as this pose sees it, fingers closed."""
    s = np.arange(-half, half + 1e-9, step)
    f, l = np.meshgrid(s, s, indexing="ij")
    pts = np.c_[f.ravel() + D, l.ravel(), np.zeros(f.size)]
    ok = in_picture(k["R"], k["lens"], pts)
    arm.fingers("closed")
    ok[ok] &= ~arm.hidden(k["q"], k["lens"], np.ascontiguousarray(pts[ok]))
    return s, ok.reshape(f.shape)


def racks(arm, cams, D, size, steep_max):
    """The lowest view that holds the rack whole and clear: a rack is read from the side, not from above."""
    corners, faces = rack_points(D, size)
    face = faces[1]               # the side turned to the base of an arm at -x
    out = None
    for i in sorted(range(len(cams)), key=lambda i: steepness(cams[i], D)):
        k = cams[i]
        if k["x"] > D or steepness(k, D) < 5:
            continue
        if steepness(k, D) > steep_max:
            break
        if np.all(in_picture(k["R"], k["lens"], corners)) and clear(arm, k, face):
            r = row(arm, k, D, 0.1)
            r.pop("board_mm")
            r["pose"] = k
            return r
    return out


# ====================================================================== the run
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default=None)
    ap.add_argument("--dist", default="0.26,0.28,0.30,0.32,0.34,0.36,0.38,0.40,0.42")
    ap.add_argument("--grid", type=float, default=0.03, help="m, between two camera places tried")
    ap.add_argument("--pitch", type=float, default=5.0, help="deg, between two pitches tried")
    ap.add_argument("--rack", default="0.34,0.056,0.27", help="m: the Connect Four rack's width, thickness, height")
    a = ap.parse_args()
    t0 = time.time()
    arm = Arm()
    say = lambda s: print(s, flush=True)
    say(f"hulls that overlap with the arm straight up, so not counted: {sorted(arm.always)}")
    cams = reachable(arm, np.arange(-0.15, 0.43, a.grid), np.arange(0.15, 0.95, a.grid),
                     np.arange(5.0, 90.1, a.pitch), say)
    for k in cams:
        k["R"], k["lens"] = camera_axes(k["pitch"], k["flip"]), np.array([k["x"], 0.0, k["z"]])
    say(f"{len(cams)} camera places held, {time.time() - t0:.0f} s")
    bands = [(35, 45), (45, 55), (55, 65), (65, 75), (75, 90.1)]
    halves = np.arange(0.06, 0.4501, 0.005)
    rack = tuple(float(v) for v in a.rack.split(","))
    res = {"camera": arm.cam["source"], "rack_m": rack, "places_held": len(cams), "by_distance": {}}
    pics = []
    for D in (float(v) for v in a.dist.split(",")):
        b = boards(arm, cams, D, bands, halves)
        r = racks(arm, cams, D, rack, 60.0)
        best = max((v for v in b.values() if v), key=lambda v: v["board_mm"], default=None)
        pics.append((D, best and best["pose"], best and best["board_mm"], r and r["pose"]))
        for v in list(b.values()) + [r]:
            if v:
                v.pop("pose")
        res["by_distance"][f"{D:.2f}"] = {"boards": b, "rack": r}
        say(f"D {D:.2f} | " + " | ".join(f"{k}: {v['board_mm'] if v else '-'}" for k, v in b.items())
            + f" | rack: {r['steep_deg'] if r else '-'} deg")
    res["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    if a.fig:
        draw(arm, pics, a.fig)
    say(f"{res['wall_s']} s")


def draw(arm, pics, path):
    """For each distance, the table from above: what the widest-board pose sees, its board, the four bases."""
    from PIL import Image, ImageDraw

    S, H = 420, 0.60
    cols = 3
    rows = (len(pics) + cols - 1) // cols
    im = Image.new("RGB", (cols * S, rows * S), (255, 255, 255))
    for n, (D, k, board, _) in enumerate(pics):
        ox, oy = (n % cols) * S, (n // cols) * S
        d = ImageDraw.Draw(im)
        at = lambda side, fwd: (ox + S / 2 + side / H * S / 2, oy + S / 2 - fwd / H * S / 2)
        if k:
            s, ok = seen_table(arm, k, D)
            for i, f in enumerate(s):
                for j, l in enumerate(s):
                    if ok[i, j]:
                        x, y = at(-l, f)
                        d.rectangle([x - 3, y - 3, x + 3, y + 3], fill=(170, 210, 240))
            h = board / 2000.0
            d.rectangle([*at(-h, h), *at(h, -h)], outline=(200, 60, 30), width=3)
        for sx, sy in ((0, -1), (-1, 0), (0, 1), (1, 0)):
            x, y = at(sx * D, sy * D)
            d.ellipse([x - 16, y - 16, x + 16, y + 16], fill=(90, 90, 90) if (sx, sy) == (0, -1) else (190, 190, 190))
        d.text((ox + 8, oy + 6), f"base at {D * 1000:.0f} mm: board {board} mm", fill=(0, 0, 0))
        d.rectangle([ox, oy, ox + S - 1, oy + S - 1], outline=(210, 210, 210))
    im.save(path)


if __name__ == "__main__":
    main()
