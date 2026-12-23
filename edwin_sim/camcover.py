"""What the two fixed scene cameras see, measured by ray casting in MuJoCo (no Genesis, no rendering).

    python -m edwin_sim.camcover --search --out f.json     # rank candidate tripod poses, in pairs
    python -m edwin_sim.camcover --report --out f.json [--fig f.png]   # the pair in layout.SCENE_CAMERAS, in full

Definitions, fixed before the first run (S1d):
- The places of a scene are its board places and supply slots. A piece stands on every one of them (the worst case
  for one piece hiding another). A place is sampled at 5 points on the top of its piece (its centre and 4 points
  8 mm from it; a Connect Four column: the same on the column's mouth, the rack's top).
- A camera sees a place when at least 3 of the 5 points are inside its image (2.5 % margin) and nothing is between
  them and the camera: the table, the risers, the rack (taken as opaque), the other pieces, the arms' visual meshes.
- "Arms home": all four arms at home. "Middle of a move": one arm halfway along the planned carry of a piece from
  its nearest supply slot to a board place ("carry"), or with the gripper down on that place ("down"), the other three
  at home; every arm and every board place it can plan (``plancheck``), in turn.
- Candidate poses: around the table every 15 deg, 0.42 to 0.70 m from the centre, 0.55 to 1.00 m above the table,
  kept only if the tripod's column stands off the table (|x| or |y| at least 0.36 m).
- Pairs are ranked by: the worst scene's share seen with the arms home, then the mean share seen over the middle-of-move
  poses, then the worst of those poses, then the share both cameras see with the arms home, then the finer pixel.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time

import numpy as np

from edwin_sim import layout as L
from edwin_sim import plancheck as P
from edwin_sim import scenes, so101

SCENES = ("shape", "tictactoe", "tictactoe4", "connect4")
OFF = 0.008                      # m: the 4 outer sample points from a place's centre
MARGIN = 0.95                    # of the half field of view
AZ = range(0, 360, 15)           # deg, from +x
DIST = (0.42, 0.50, 0.60, 0.70)  # m, horizontal from the table's centre
HEIGHT = (0.55, 0.70, 0.85, 1.00)  # m above the table
LOOKAT = (0.0, 0.0, 0.03)
GROUPS = np.array([1, 0, 1, 0, 0, 0], np.uint8)   # our boxes (0) and the arms' visual meshes (2)


# ====================================================================== geometry
def top_z(t, pid):
    pl = t.places[pid]
    if pl.kind == "column":
        return float(t.config["c4"]["height"])
    if pl.extra.get("disc"):
        return scenes.C4["disc_d"]
    return L.CUBE


def sample_points(t):
    """(place ids, points (n, 5, 3))."""
    ids = list(t.places)
    off = np.array([[0, 0], [OFF, 0], [-OFF, 0], [0, OFF], [0, -OFF]], float)
    pts = np.zeros((len(ids), 5, 3))
    for i, pid in enumerate(ids):
        pts[i, :, :2] = t.places[pid].xy + off
        pts[i, :, 2] = top_z(t, pid)
    return ids, pts


def rack_cells():
    """The 42 cells of the Connect Four rack on each of its two faces: points (2, 42, 3), face normals (2, 2)."""
    c = scenes.C4
    _, _, offs = scenes.c4_geometry()
    u, n = scenes.c4_frame()
    d = c["gap"] / 2 + c["wall_t"] + 0.001
    pts = np.zeros((2, len(offs) * c["rows"], 3))
    for f, s in enumerate((1.0, -1.0)):
        k = 0
        for o in offs:
            for r in range(c["rows"]):
                pts[f, k, :2] = u * o + n * s * d
                pts[f, k, 2] = c["base_h"] + (r + 0.5) * c["disc_d"]
                k += 1
    return pts, np.array([n, -n]), d


def look_basis(pos, lookat):
    f = np.asarray(lookat, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    return f, r, np.cross(r, f)


def half_tans():
    v = math.tan(math.radians(L.CAM_FOV_V / 2))
    return v * L.CAM_RES[0] / L.CAM_RES[1], v


def in_frame(pos, lookat, pts, margin=MARGIN):
    f, r, u = look_basis(pos, lookat)
    d = pts - np.asarray(pos, float)
    z = d @ f
    th, tv = half_tans()
    with np.errstate(divide="ignore", invalid="ignore"):
        return (z > 0.05) & (np.abs(d @ r / z) <= th * margin) & (np.abs(d @ u / z) <= tv * margin)


def pixel_mm(pos, lookat, point):
    """mm of table one pixel covers at ``point``: (across the view, along it)."""
    f, _, _ = look_basis(pos, lookat)
    d = np.asarray(point, float) - np.asarray(pos, float)
    f_px = (L.CAM_RES[1] / 2) / math.tan(math.radians(L.CAM_FOV_V / 2))
    across = float(d @ f) / f_px
    elev = math.atan2(-d[2], math.hypot(d[0], d[1]))
    return round(1000 * across, 3), round(1000 * across / max(math.sin(elev), 1e-6), 3)


# ====================================================================== MuJoCo models
def _spec():
    import mujoco

    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    return spec


def env_model(t):
    """The fixed things of a scene and a piece on every place (no arm)."""
    import mujoco

    spec = _spec()
    wb = spec.worldbody

    def box(pos, size, yaw=0.0):
        g = wb.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [s / 2 for s in size]
        g.pos = list(pos)
        g.quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        g.contype, g.conaffinity = 0, 0

    box((0, 0, -L.TABLE_THICK / 2), (L.TABLE_SIZE, L.TABLE_SIZE, L.TABLE_THICK))
    for a in L.ARM_DIRS:
        c, size = L.riser_pose(a)
        box(c, size)
    if t.name == "connect4":
        c = scenes.C4
        pitch, height, _ = scenes.c4_geometry()
        u, n = scenes.c4_frame()
        ang = math.radians(c["angle_deg"])
        width = c["cols"] * pitch + c["sep"]
        for s in (-1, 1):
            p = n * s * (c["gap"] / 2 + c["wall_t"] / 2)
            box((p[0], p[1], height / 2), (width, c["wall_t"], height), ang)
        for i in range(c["cols"] + 1):
            p = u * ((i - c["cols"] / 2.0) * pitch)
            box((p[0], p[1], height / 2), (c["sep"], c["gap"], height), ang)
        box((0, 0, c["base_h"] / 2), (width, c["gap"] + 2 * c["wall_t"], c["base_h"]), ang)
    for pid, pl in t.places.items():
        if pl.kind == "column":
            continue
        x, y = pl.xy
        if pl.extra.get("disc"):
            d, th = scenes.C4["disc_d"], scenes.C4["disc_t"]
            g = wb.add_geom()
            g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            g.size = [d / 2, th / 2, 0]
            g.pos = [x, y, d / 2]
            axis = np.array([1.0, 0.0, 0.0]) if pl.extra.get("axis_x") else np.array([0.0, 1.0, 0.0])
            g.quat = [math.cos(math.pi / 4), -axis[1] * math.sin(math.pi / 4), axis[0] * math.sin(math.pi / 4), 0.0]
            g.contype, g.conaffinity = 0, 0
        else:
            box((x, y, L.CUBE / 2), (L.CUBE - 0.0004, L.CUBE - 0.0004, L.CUBE - 0.0004))
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


class ArmModel:
    """One arm alone at its base, with a piece it can hold (a mocap box), for occlusion."""

    def __init__(self, arm):
        import mujoco

        spec = _spec()
        wb = spec.worldbody
        bp, by = L.arm_base_pose(arm)
        child = mujoco.MjSpec.from_file(so101.model_path())
        fr = wb.add_frame(pos=list(bp), quat=[math.cos(by / 2), 0.0, 0.0, math.sin(by / 2)])
        fr.attach_body(child.worldbody.first_body(), "a_", "")
        held = wb.add_body(name="held", mocap=True, pos=[0.0, 0.0, -1.0])
        g = held.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [L.CUBE / 2] * 3
        g.contype, g.conaffinity = 0, 0
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        jn = [self.m.joint(i).name for i in range(self.m.njnt)]
        self.qadr = [self.m.jnt_qposadr[jn.index("a_" + n)] for n in so101.JOINTS]

    def pose(self, q, held=None):
        import mujoco

        for k, a in enumerate(self.qadr):
            self.d.qpos[a] = q[k]
        self.d.mocap_pos[0] = (0.0, 0.0, -1.0) if held is None else held
        mujoco.mj_forward(self.m, self.d)

    def extent(self):
        """(farthest horizontal distance from the table's centre, highest point) of the arm's geoms now (bounds)."""
        r = self.m.geom_rbound
        x = self.d.geom_xpos
        keep = x[:, 2] > -0.5
        return float(np.max(np.hypot(x[keep, 0], x[keep, 1]) + r[keep])), float(np.max(x[keep, 2] + r[keep]))


def blocked(m, d, pos, pts):
    """Which of ``pts`` (n, 3) have something between them and ``pos`` in this model."""
    import mujoco

    pos = np.asarray(pos, float)
    v = pts - pos
    dist = np.linalg.norm(v, axis=1)
    u = np.ascontiguousarray((v / dist[:, None]).reshape(-1), dtype=np.float64)
    gid = np.zeros(len(pts), np.int32)
    hit = np.zeros(len(pts), np.float64)
    mujoco.mj_multiRay(m, d, pos, u, GROUPS, True, -1, gid, hit, None, len(pts), 10.0)
    return (hit >= 0) & (hit < dist - 0.002)


# ====================================================================== the states
def move_poses(scene):
    """[(arm, place, when, q (6,), held point)] for "carry" and "down", and the arms' board places with no plan."""
    t = P.PlanTable(scene)
    t.reach = None
    disc = scene == "connect4"
    f = P.plan_disc if disc else P.plan_cube
    out, skipped = [], []
    for a in L.ARM_DIRS:
        arm = P.PlanArm(a)
        own = [p for p, pl in t.places.items() if pl.kind == "slot" and pl.owner == a]
        lp = scenes.held_point(scenes.disc_grasp_lp(t) if disc else so101.grasp_local_point(L.CUBE, L.CUBE))
        for pid, pl in t.places.items():
            if pl.kind == "slot":
                continue
            trace = {}
            for s in sorted(own, key=lambda s: (float(np.linalg.norm(t.places[s].xy - pl.xy)), s))[:3]:
                trace = {}
                if f(t, arm, s, pid, trace=trace)[0] == "":
                    break
            else:
                skipped.append((a, pid))
                continue
            legs = trace["legs"]
            total = sum(d for _, d in legs)
            acc = 0.0
            for qs, dist in legs:
                if acc + dist >= total / 2 or (qs is legs[-1][0]):
                    k = int(np.clip(round((total / 2 - acc) / max(dist, 1e-9) * len(qs)) - 1, 0, len(qs) - 1))
                    mid = qs[k]
                    break
                acc += dist
            for when, q in (("carry", mid), ("down", trace["down"])):
                out.append((a, pid, when, np.asarray(q, float), arm.fk_world(q, lp)[0]))
    return out, skipped


class Scene:
    """A scene's places, sample points and arm poses, and what a camera at ``pos`` sees of them."""

    def __init__(self, name):
        self.name = name
        self.t = P.PlanTable(name)
        self.ids, self.pts = sample_points(self.t)
        self.flat = np.ascontiguousarray(self.pts.reshape(-1, 3))
        self.env = env_model(self.t)
        self.arm = {a: ArmModel(a) for a in L.ARM_DIRS}
        for a, am in self.arm.items():
            am.pose(np.asarray(L.HOME_Q, float))
        self.poses, self.skipped = move_poses(name)

    def seen(self, pos, lookat):
        """(home (places,), moving (poses, places)) booleans for a camera at ``pos`` looking at ``lookat``."""
        frame = in_frame(pos, lookat, self.flat)
        env = frame & ~blocked(*self.env, pos, self.flat)
        for am in self.arm.values():
            am.pose(np.asarray(L.HOME_Q, float))
        home = {a: blocked(am.m, am.d, pos, self.flat) for a, am in self.arm.items()}
        all_home = env & ~np.any(list(home.values()), axis=0)
        others = {a: env & ~np.any([home[b] for b in home if b != a], axis=0) for a in home}
        mov = np.zeros((len(self.poses), len(self.flat)), bool)
        for i, (a, _, _, q, held) in enumerate(self.poses):
            am = self.arm[a]
            am.pose(q, held)
            mov[i] = others[a] & ~blocked(am.m, am.d, pos, self.flat)
        n = len(self.ids)
        return (all_home.reshape(n, 5).sum(1) >= 3, mov.reshape(len(self.poses), n, 5).sum(2) >= 3)


# ====================================================================== search
def candidates():
    out = []
    for az, d, h in itertools.product(AZ, DIST, HEIGHT):
        x, y = d * math.cos(math.radians(az)), d * math.sin(math.radians(az))
        if max(abs(x), abs(y)) < 0.36:
            continue
        out.append({"az": az, "dist": d, "height": h, "pos": (round(x, 3), round(y, 3), h), "lookat": LOOKAT})
    return out


def far_point(sc):
    """For each camera: the board place (over the scenes' board places) farthest from it, on the table."""
    pts = np.array([pl.xy for s in sc for pl in s.t.places.values() if pl.kind != "slot"])
    return lambda pos: pts[np.argmax(np.linalg.norm(pts - np.asarray(pos[:2]), axis=1))]


def search(out_path):
    t0 = time.time()
    sc = [Scene(n) for n in SCENES]
    print(f"scenes built, {sum(len(s.poses) for s in sc)} move poses, {time.time()-t0:.0f} s", flush=True)
    cands = candidates()
    far = far_point(sc)
    vis = []
    for k, c in enumerate(cands):
        vis.append([s.seen(c["pos"], c["lookat"]) for s in sc])
        if k % 40 == 0:
            print(f"candidate {k}/{len(cands)}, {time.time()-t0:.0f} s", flush=True)
    H = [np.stack([v[i][0] for v in vis]) for i in range(len(sc))]     # (cands, places)
    M = [np.stack([v[i][1] for v in vis]) for i in range(len(sc))]     # (cands, poses, places)
    px = np.array([pixel_mm(c["pos"], c["lookat"], np.r_[far(c["pos"]), 0.0])[1] for c in cands])
    rows = []
    n = len(cands)
    for i in range(n - 1):
        j = slice(i + 1, n)
        home = np.min([(H[s][i] | H[s][j]).mean(1) for s in range(len(sc))], axis=0)
        both = np.mean([(H[s][i] & H[s][j]).mean(1) for s in range(len(sc))], axis=0)
        per = [(M[s][i] | M[s][j]).mean(2) for s in range(len(sc))]       # (others, poses)
        mean = np.concatenate(per, axis=1).mean(1)
        worst = np.concatenate(per, axis=1).min(1)
        fine = np.maximum(px[i], px[j])
        key = np.stack([np.round(home, 4), np.round(mean, 3), np.round(worst, 2), np.round(both, 3), -fine], 1)
        order = np.lexsort(key.T[::-1])[::-1][:5]
        for o in order:
            rows.append((tuple(key[o]), i, i + 1 + int(o)))
    rows.sort(reverse=True)
    best = [{"home_worst_scene": float(k[0]), "mid_mean": float(k[1]), "mid_worst": float(k[2]),
             "home_both": float(k[3]), "far_px_mm": float(-k[4]), "cam_a": cands[i], "cam_b": cands[j]}
            for k, i, j in rows[:25]]
    single = sorted(range(n), key=lambda i: (-np.min([H[s][i].mean() for s in range(len(sc))]),
                                              -np.concatenate([M[s][i] for s in range(len(sc))], axis=1).mean()))[0]
    res = {"candidates": n, "pairs": n * (n - 1) // 2, "best": best,
           "best_single": {"cam": cands[single],
                           "home_worst_scene": float(np.min([H[s][single].mean() for s in range(len(sc))]))},
           "wall_s": round(time.time() - t0, 1)}
    json.dump(res, open(out_path, "w"), indent=1)
    for b in best[:8]:
        print(json.dumps(b), flush=True)
    print(json.dumps({"best_single": res["best_single"], "wall_s": res["wall_s"]}))


# ====================================================================== report of the chosen pair
def marker_points():
    off = np.array([[0, 0], [1, 1], [-1, 1], [1, -1], [-1, -1]], float) * (L.MARKER_SIZE / 2 * 0.9)
    pts = np.zeros((len(L.MARKERS), 5, 3))
    for i, xy in enumerate(L.MARKERS.values()):
        pts[i, :, :2] = np.asarray(xy) + off
        pts[i, :, 2] = 0.0006
    return pts


def report(out_path, fig=None):
    t0 = time.time()
    sc = [Scene(n) for n in SCENES]
    cams = L.SCENE_CAMERAS
    far = far_point(sc)
    out = {"cameras": {}, "scenes": {}, "res": list(L.CAM_RES), "fov_deg": [L.CAM_FOV_H, L.CAM_FOV_V]}
    for cn, c in cams.items():
        fp = far(c["pos"])
        out["cameras"][cn] = {
            "pos": list(c["pos"]), "lookat": list(c["lookat"]),
            "px_mm_board_centre_across_along": pixel_mm(c["pos"], c["lookat"], (0.0, 0.0, 0.0)),
            "px_mm_board_far_across_along": pixel_mm(c["pos"], c["lookat"], np.r_[fp, 0.0]),
            "board_far_place_xy": [round(float(v), 3) for v in fp]}
    reach_r, reach_z = 0.0, 0.0
    for s in sc:
        v = {cn: s.seen(c["pos"], c["lookat"]) for cn, c in cams.items()}
        h = {cn: v[cn][0] for cn in cams}
        any_h = np.any(list(h.values()), axis=0)
        any_m = np.any([v[cn][1] for cn in cams], axis=0)
        r = {"places": len(s.ids), "board": sum(pl.kind != "slot" for pl in s.t.places.values()),
             "home_seen_by_each": {cn: int(h[cn].sum()) for cn in cams}, "home_seen_by_either": int(any_h.sum()),
             "home_seen_by_both": int(np.all(list(h.values()), axis=0).sum()),
             "home_hidden_from_both": [s.ids[i] for i in np.flatnonzero(~any_h)],
             "home_not_seen": {cn: [s.ids[i] for i in np.flatnonzero(~h[cn])] for cn in cams},
             "no_plan": [list(x) for x in s.skipped]}
        for when in ("carry", "down"):
            idx = [i for i, p in enumerate(s.poses) if p[2] == when]
            share = any_m[idx].mean(1)
            hidden = {}
            for i in idx:
                a, pid = s.poses[i][0], s.poses[i][1]
                for k in np.flatnonzero(~any_m[i]):
                    hidden.setdefault(s.ids[k], []).append(f"arm {a} -> {pid}")
            worst = idx[int(np.argmin(share))]
            r[when] = {"poses": len(idx), "mean_share": round(float(share.mean()), 4),
                       "worst_share": round(float(share.min()), 4),
                       "worst_pose": f"arm {s.poses[worst][0]} -> {s.poses[worst][1]}",
                       "places_ever_hidden": len(hidden),
                       "hidden": {k: {"in_poses": len(v_), "e.g.": v_[:4]} for k, v_ in sorted(hidden.items())}}
        for i, p in enumerate(s.poses):
            am = s.arm[p[0]]
            am.pose(p[3], p[4])
            rr, rz = am.extent()
            reach_r, reach_z = max(reach_r, rr), max(reach_z, rz)
        if s.name == "connect4":
            pts, normals, d = rack_cells()
            cell = np.zeros(42, bool)
            per = {}
            for cn, c in cams.items():
                got = np.zeros(42, bool)
                for f in (0, 1):
                    if np.dot(np.asarray(c["pos"][:2]), normals[f]) <= d:
                        continue
                    for am in s.arm.values():
                        am.pose(np.asarray(L.HOME_Q, float))
                    q = np.ascontiguousarray(pts[f])
                    ok = in_frame(c["pos"], c["lookat"], q) & ~blocked(*s.env, c["pos"], q)
                    for am in s.arm.values():
                        ok &= ~blocked(am.m, am.d, c["pos"], q)
                    got |= ok
                per[cn] = int(got.sum())
                cell |= got
            r["rack_cells_home"] = {"seen_by_each": per, "seen_by_either": int(cell.sum()), "of": 42}
        mk = marker_points()
        flat = np.ascontiguousarray(mk.reshape(-1, 3))
        mr = {}
        for cn, c in cams.items():
            frame = in_frame(c["pos"], c["lookat"], flat) & ~blocked(*s.env, c["pos"], flat)
            homes = []
            for am in s.arm.values():
                am.pose(np.asarray(L.HOME_Q, float))
                homes.append(blocked(am.m, am.d, c["pos"], flat))
            ok = frame & ~np.any(homes, axis=0)
            mov = []
            for i, p in enumerate(s.poses):
                am = s.arm[p[0]]
                am.pose(p[3], p[4])
                others = [homes[k] for k, a in enumerate(s.arm) if a != p[0]]
                mov.append((frame & ~np.any(others, axis=0) & ~blocked(am.m, am.d, c["pos"], flat))
                           .reshape(-1, 5).sum(1) >= 3)
            mr[cn] = {"home": {m: int(ok.reshape(-1, 5).sum(1)[k]) for k, m in enumerate(L.MARKERS)},
                      "share_of_move_poses_seen": {m: round(float(np.mean([x[k] for x in mov])), 3)
                                                   for k, m in enumerate(L.MARKERS)}}
        r["markers_points_of_5"] = mr
        out["scenes"][s.name] = r
        print(json.dumps({"scene": s.name, **{k: r[k] for k in ("places", "home_seen_by_either", "home_seen_by_both")},
                          "carry": [r["carry"]["mean_share"], r["carry"]["worst_share"]],
                          "down": [r["down"]["mean_share"], r["down"]["worst_share"]]}), flush=True)
    out["arm_extent_in_moves"] = {"max_horizontal_from_centre_m": round(reach_r, 3), "max_height_m": round(reach_z, 3)}
    out["markers"] = {"size_m": L.MARKER_SIZE, "xy": {k: list(v) for k, v in L.MARKERS.items()},
                      "clear_of_places_m": round(float(min(
                          np.linalg.norm(np.asarray(m) - pl.xy) for m in L.MARKERS.values()
                          for s in sc for pl in s.t.places.values())), 3),
                      "covered_from_above_by_a_home_arm": _covered(sc[0])}
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open(out_path, "w"), indent=1)
    if fig:
        draw(fig, sc[0], out)
    print(json.dumps({"cameras": out["cameras"], "arm_extent": out["arm_extent_in_moves"], "wall_s": out["wall_s"]}))


def _covered(s):
    """Markers with any of their 5 points under an arm at home, seen from straight above."""
    pts = marker_points()
    bad = set()
    for am in s.arm.values():
        am.pose(np.asarray(L.HOME_Q, float))
        for k, m in enumerate(L.MARKERS):
            for p in pts[k]:
                if blocked(am.m, am.d, p + [0.0, 0.0, 2.0], np.ascontiguousarray(p[None, :]))[0]:
                    bad.add(m)
    return sorted(bad)


def draw(path, s, out):
    """A plan of the table from above: risers, places (shape scene), markers and the two cameras."""
    import cv2

    S, C = 700, 0.80                                   # px per side, metres from the centre to the edge
    img = np.full((S, S, 3), 245, np.uint8)

    def px(x, y):
        return int(round(S / 2 + x / C * S / 2)), int(round(S / 2 - y / C * S / 2))

    def box(cx, cy, w, h, color, th=-1):
        cv2.rectangle(img, px(cx - w / 2, cy + h / 2), px(cx + w / 2, cy - h / 2), color, th)

    def text(x, y, t, scale=0.45):
        cv2.putText(img, t, px(x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)

    box(0, 0, L.TABLE_SIZE, L.TABLE_SIZE, (214, 222, 228))
    for a in L.ARM_DIRS:
        c, size = L.riser_pose(a)
        box(c[0], c[1], size[0], size[1], (150, 150, 150))
        text(c[0] - 0.035, c[1] - 0.008, f"arm {a}")
    for pl in s.t.places.values():
        box(pl.xy[0], pl.xy[1], 0.024, 0.024, (90, 150, 90) if pl.kind != "slot" else (170, 120, 80), 1)
    for k, (x, y) in L.MARKERS.items():
        box(x, y, L.MARKER_SIZE, L.MARKER_SIZE, (30, 30, 30))
        text(x - 0.02, y - 0.055 if y < 0 else y + 0.035, k, 0.4)
    for cn, c in L.SCENE_CAMERAS.items():
        p = np.asarray(c["pos"])
        cv2.arrowedLine(img, px(p[0], p[1]), px(p[0] * 0.65, p[1] * 0.65), (40, 40, 200), 2, cv2.LINE_AA, tipLength=0.2)
        cv2.circle(img, px(p[0], p[1]), 9, (40, 40, 200), -1, cv2.LINE_AA)
        text(p[0] - 0.12, p[1] + (0.04 if p[1] > 0 else -0.06),
             f"{cn}: {p[0]*1000:.0f}, {p[1]*1000:.0f}, up {p[2]*1000:.0f} mm", 0.42)
    text(-0.77, 0.75, "Table from above (mm from its centre). Green: board, brown: supply slots, black: markers.", 0.45)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--search", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.search:
        search(a.out)
    else:
        report(a.out, a.fig)


if __name__ == "__main__":
    main()
