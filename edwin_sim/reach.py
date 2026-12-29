"""The reach check: for every place a move can involve and every arm, can the arm do the move there?

    python -m edwin_sim.reach --scene shape --arm 2 --out ~/edwin-coord/runs/reach/shape_arm2.json   # one arm, in sim
    python -m edwin_sim.reach --scene shape --merge ~/edwin-coord/runs/reach/shape_arm*.json          # table + image

Reachable means (1) IK converges at the approach (safe height) and grasp poses within joint limits, for some
allowed gripper yaw, AND (2) a scripted pick-and-place there actually succeeds in sim. Part (2) runs for the
places an arm must reach: every board place (the arm brings one of its own pieces there and takes it back) and
the arm's own supply slots (each a source and a destination). Every test starts from the scene as built
(``Table.reset``), so one failure never spoils the next. Another arm's supply slots get the IK part only, marked so.

Outputs per scene (``--merge``): ``reach/<scene>.json`` (read by Table to refuse unreachable moves),
``reach/<scene>.csv``, ``reach/<scene>.md`` and a top-down image ``shots/<scene>/reach_top.png`` where each
place is coloured by which arms reach it.

With ``--config '{"robot": "gen3_lite"}'``: the same for the Kinova arms, the table in ``reach/gen3_lite/``. Part (1) is
then the whole move planned with a piece on every other place (``moves_gen3.reachable``).

    python -m edwin_sim.plancheck --scene shape --cells --out cells.json                     # the SO-101 with its camera
    python -m edwin_sim.reach --scene shape --planned cells.json                             # its table, planned, not driven

The SO-101 with its camera has tables of its own, ``reach/so_101_camera/``, made that way: every whole move there and back
planned against the fixed scene, no physics.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np

from edwin_sim import layout as L
from edwin_sim import scenes, so101, so101_camera
from edwin_sim.robots import reach_path

HERE = os.path.dirname(os.path.abspath(__file__))
BOARD_KINDS = ("spot", "cell", "column")


def ik_check(t, arm_id, place_id):
    """(ok, why) for the IK half: approach and grasp poses at the place, for the scene's piece kind."""
    arm = t.arms[arm_id]
    pl = t.places[place_id]
    if pl.kind in ("top", "out"):
        return None, "Jenga place: see the Jenga test"
    if t.robot != "so_101":
        from edwin_sim.moves_gen3 import reachable

        return reachable(t, arm_id, place_id)
    if pl.kind == "column":
        # the disc's release over the column's top, as move_disc does it
        g = t.config["c4"]
        lp = scenes.disc_grasp_lp(t)
        _, n = scenes.c4_frame(t)
        ny = math.atan2(n[1], n[0])
        c = np.r_[pl.xy, g["height"] - so101.LOW_Z + lp[2] + 0.003]
        r = scenes.plan_grasp(arm, c, [ny, so101.wrap(ny + math.pi)], lp, approach=0.025)
    elif pl.extra.get("disc"):
        g = t.config["c4"]
        lp = scenes.disc_grasp_lp(t)
        c = np.array([pl.xy[0], pl.xy[1], g["disc_d"] / 2])
        r = scenes.plan_grasp(arm, c, [math.pi / 2, -math.pi / 2], lp)
    else:
        lp = so101.grasp_local_point(L.CUBE, L.CUBE)
        c = np.array([pl.xy[0], pl.xy[1], pl.z + L.CUBE / 2])
        r = scenes.plan_grasp(arm, c, scenes._yaw_options(0.0), lp, approach=scenes.LOW_CARRY_Z - c[2])
    if r is not None:
        return True, ""
    pax = arm.pan_axis()
    d = float(np.linalg.norm(pl.xy - pax))
    f = -np.array(L.ARM_DIRS[arm_id])
    ang = math.degrees(math.acos(np.clip(np.dot(pl.xy - pax, f) / max(d, 1e-9), -1, 1)))
    if ang > 110:
        return False, f"behind the shoulder_pan's reach ({ang:.0f} deg, limit 110)"
    return False, f"no top-down IK ({d*100:.1f} cm from the pan axis)"


def _slot_result(rows, slot, ok, why, err=None):
    """A slot is reachable once any test picked from it or put into it; its failures are kept until then."""
    r = rows.get(slot)
    if r is not None and r["sim"]:
        return
    if ok:
        rows[slot] = {"sim": True, "why": "", "error_m": err}
    elif r is None:
        rows[slot] = {"sim": False, "why": why, "error_m": err}


def sim_check_arm(t, arm_id, log=None, places=None):
    """Pick-and-place tests for one arm, each from the scene as built (``Table.reset``), so a failure never
    spoils the next test: each board place there (from one of the arm's slots) and back (to another of its slots,
    turning through them so every slot is a source and a destination). Connect Four: a disc into the column."""
    log = log or (lambda *a: print(*a, flush=True))
    rows = {}
    own_slots = [pid for pid, pl in t.places.items() if pl.kind == "slot" and pl.owner == arm_id]
    board = [pid for pid, pl in t.places.items() if pl.kind in BOARD_KINDS]
    if places:
        board = [b for b in board if b in places]
    t.reset()
    mine = [pid for pid, p in t.pieces.items() if p.owner == arm_id and p.movable and t.piece_place(pid) in own_slots]
    if not mine:
        return rows
    empty0 = [s for s in own_slots if t.occupant(s) is None]
    k = 0
    for plid in board:
        pl = t.places[plid]
        if pl.blocked:
            rows[plid] = {"sim": None, "why": "blocked by a tile in this config"}
            continue
        ok_ik, why = ik_check(t, arm_id, plid)
        if not ok_ik:
            rows[plid] = {"sim": False, "why": "IK: " + why}
            continue
        t.reset()
        piece = mine[k % len(mine)]
        src = t.piece_place(piece)
        # back to: an empty slot at the start if any (turning through them), else the slot it came from
        back = empty0[k % len(empty0)] if empty0 else src
        k += 1
        t0 = time.time()
        r1 = t.do_move(arm_id, piece, plid)
        _slot_result(rows, src, r1["ok"], "picked from: " + r1["reason"])
        if pl.kind == "column":
            ok = r1["ok"]
            rows[plid] = {"sim": ok, "why": "" if ok else r1["reason"], "error_m": r1.get("error_m")}
            log(f"arm {arm_id} {piece} {src} -> {plid}: {r1['ok']} {r1['reason']} ({time.time()-t0:.0f} s)")
            continue
        r2 = t.do_move(arm_id, piece, back) if r1["ok"] else {"ok": False, "reason": "not run"}
        ok = bool(r1["ok"] and r2["ok"])
        why = "" if ok else ("there: " + r1["reason"] if not r1["ok"] else "back: " + r2["reason"])
        if not ok:
            # a second try with the piece on the arm's slot nearest the place, back to the same slot: tells a place
            # the arm can't work from an awkward slot-to-place pair (the first failure stays in the row)
            t.reset()
            near = min(mine, key=lambda m: float(np.linalg.norm(t.places[t.piece_place(m)].xy - pl.xy)))
            src2 = t.piece_place(near)
            q1 = t.do_move(arm_id, near, plid)
            q2 = t.do_move(arm_id, near, src2) if q1["ok"] else {"ok": False, "reason": "not run"}
            if q1["ok"] and q2["ok"]:
                log(f"arm {arm_id} {near} {src2} -> {plid} -> {src2}: second try ok (first: {why})")
                rows[plid] = {"sim": True, "why": f"ok from {src2}; from {src} to {back}: {why}",
                              "error_m": q1.get("error_m"), "back_error_m": q2.get("error_m"), "pair_failed": [src, back]}
                if r1["ok"]:
                    _slot_result(rows, back, r2["ok"], "put into: " + r2["reason"], r2.get("error_m"))
                continue
        rows[plid] = {"sim": ok, "why": why, "error_m": r1.get("error_m"),
                      "back_error_m": r2.get("error_m")}
        if r1["ok"]:
            _slot_result(rows, back, r2["ok"], "put into: " + r2["reason"], r2.get("error_m"))
        log(f"arm {arm_id} {piece} {src} -> {plid} -> {back}: {r1['ok']} {r2['ok']} {why} ({time.time()-t0:.0f} s)")
    # own slots no test has used yet: move a piece into each (empty at the start) or out of it
    if places is None:
        for s in own_slots:
            if s in rows and rows[s]["sim"]:
                continue
            t.reset()
            if t.occupant(s) is None:
                piece = mine[k % len(mine)]
                k += 1
                r = t.do_move(arm_id, piece, s)
                _slot_result(rows, s, r["ok"], "put into: " + r["reason"], r.get("error_m"))
            else:
                piece = t.occupant(s)
                tgt = empty0[0] if empty0 else None
                if tgt is None:
                    continue
                r = t.do_move(arm_id, piece, tgt)
                _slot_result(rows, s, r["ok"], "picked from: " + r["reason"])
            log(f"arm {arm_id} {piece} slot test {s}: {r['ok']} {r['reason']}")
    return rows


def run_arm(scene, arm_id, out, seed=0, config=None, places=None):
    from edwin_sim.scene import Table

    t = Table.build(scene, seed=seed, cameras=False, **(config or {}))
    t.reach = None
    res = {"scene": scene, "arm": arm_id, "config": config or {}, "ik": {}, "sim": {}}
    for plid, pl in t.places.items():
        if pl.kind in ("top", "out"):
            continue
        ok, why = ik_check(t, arm_id, plid)
        res["ik"][plid] = {"ok": ok, "why": why}
    res["sim"] = sim_check_arm(t, arm_id, places=places)
    res["log"] = t.log
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    return res


def merge(scene, files, shots_dir):
    from edwin_sim.scene import Table

    parts = {}
    for f in files:
        d = json.load(open(f))
        parts[int(d["arm"])] = d
    config = next(iter(parts.values()))["config"]
    t = Table.build(scene, cameras=True, **config)
    rows = []
    for plid, pl in t.places.items():
        if pl.kind in ("top", "out"):
            continue
        for a in sorted(parts):
            ik = parts[a]["ik"].get(plid, {"ok": None, "why": "not checked"})
            sim = parts[a]["sim"].get(plid)
            if ik["ok"] is False:
                reach, why, how = False, ik["why"], "IK"
            elif sim is not None and sim.get("sim") is not None:
                reach, why, how = bool(sim["sim"]), sim.get("why", ""), "IK + sim"
            elif pl.kind == "slot" and pl.owner != a:
                reach, why, how = bool(ik["ok"]), "another arm's slot: IK only", "IK"
            elif pl.blocked:
                reach, why, how = bool(ik["ok"]), "blocked in this config: IK only", "IK"
            else:
                reach, why, how = bool(ik["ok"]), (sim or {}).get("why", "IK only"), "IK"
            rows.append({"place": plid, "kind": pl.kind, "x": round(float(pl.xy[0]), 4), "y": round(float(pl.xy[1]), 4),
                         "owner": pl.owner, "arm": a, "reachable": reach, "checked_by": how, "why": why,
                         "error_m": (sim or {}).get("error_m")})
    outdir = os.path.dirname(so101_camera.reach_path(scene) if t.arm_camera else reach_path(t.robot, scene))
    os.makedirs(outdir, exist_ok=True)
    json.dump({"scene": scene, "config": config, "rows": rows}, open(os.path.join(outdir, f"{scene}.json"), "w"), indent=1)
    import csv

    with open(os.path.join(outdir, f"{scene}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # Markdown: one line per place, one column per arm
    by = {}
    for r in rows:
        by.setdefault(r["place"], {})[r["arm"]] = r
    arms = sorted(parts)
    md = [f"# Reach table: {scene}", "",
          "yes = IK at the approach and grasp poses AND a scripted pick-and-place there worked in sim; "
          "yes (IK) = IK only (another arm's slot, or a blocked spot); no = not reachable, with why.", "",
          "| place | kind | " + " | ".join(f"arm {a}" for a in arms) + " |",
          "|---|---|" + "---|" * len(arms)]
    for plid, d in by.items():
        cells = []
        for a in arms:
            r = d.get(a)
            if r is None:
                cells.append("")
            elif r["reachable"]:
                cells.append("yes" if r["checked_by"] == "IK + sim" else "yes (IK)")
            else:
                cells.append("no: " + r["why"])
        md.append(f"| {plid} | {t.places[plid].kind} | " + " | ".join(cells) + " |")
    open(os.path.join(outdir, f"{scene}.md"), "w").write("\n".join(md) + "\n")
    # top-down image
    img = draw_reach(t, by, arms)
    os.makedirs(shots_dir, exist_ok=True)
    import imageio

    imageio.imwrite(os.path.join(shots_dir, "reach_top.png"), img)
    return rows


def planned(scene, cells_file):
    """The reach table of the SO-101 with its camera, from ``plancheck --cells``: board places and own slots from whole
    planned moves, the other arms' slots from the approach and grasp poses."""
    import csv

    from edwin_sim.plancheck import PlanArm, PlanTable

    d = json.load(open(cells_file))
    assert d["scene"] == scene and d["camera"], "not this scene's plan with the camera on"
    t = PlanTable(scene, camera=True)
    got = {(r["arm"], r.get("place") or r["slot"]): r for r in d["cells"]}
    t.arms = {a: PlanArm(a, camera=True) for a in sorted({r["arm"] for r in d["cells"]})}
    rows = []
    for plid, pl in t.places.items():
        for a in t.arms:
            r = got.get((a, plid))
            if r is None:
                ok, why = ik_check(t, a, plid)
                ok, why, how = bool(ok), why or "another arm's slot: IK only", "IK"
            elif "slot" in r:
                ok, why, how = r["ok"], r["why"], "planned"
            else:
                ok, why, how = r["put"], r["why"], "planned"      # reach = bringing a piece there, as every game does
            rows.append({"place": plid, "kind": pl.kind, "x": round(float(pl.xy[0]), 4), "y": round(float(pl.xy[1]), 4),
                         "owner": pl.owner, "arm": a, "reachable": bool(ok), "checked_by": how, "why": "" if ok and how != "IK" else why,
                         "error_m": None, "take_back": None if r is None or "slot" in r or not r["put"] else r["take"]})
            if rows[-1]["take_back"] is False:
                rows[-1]["why"] = "can't take it back: " + r["why"]
    out = so101_camera.reach_path(scene)[: -len(".json")]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    note = "planned, not driven: the SO-101 with its D435i, a straight USB plug and the bracket on the gripper"
    json.dump({"scene": scene, "config": {}, "note": note, "rows": rows}, open(out + ".json", "w"), indent=1)
    with open(out + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = [f"# Reach table: {scene}, the SO-101 with its camera", "", f"**{note[0].upper() + note[1:]}.** yes = the whole move there "
          "and back plans clear of the fixed scene; yes, not back = it can put a piece there but not pick it up again (no game "
          "does); yes (IK) = the approach and grasp poses only (another arm's slot); no = why "
          "not. Nothing here was run in physics.", "",
          "| place | kind | " + " | ".join(f"arm {a}" for a in t.arms) + " |", "|---|---|" + "---|" * len(t.arms)]
    for plid, pl in t.places.items():
        said = {r["arm"]: "no: " + r["why"] if not r["reachable"] else "yes (IK)" if r["checked_by"] == "IK"
                else "yes, not back" if r["take_back"] is False else "yes"
                for r in rows if r["place"] == plid}
        md.append(f"| {plid} | {pl.kind} | " + " | ".join(said[a] for a in t.arms) + " |")
    open(out + ".md", "w").write("\n".join(md) + "\n")
    return rows


def project_top(xyz, res=960, h=1.30, fov=28.0):
    """Where a point falls in the ``top`` picture: a camera ``h`` above the table's centre, looking straight down."""
    f = (res / 2) / math.tan(math.radians(fov / 2))
    x, y, z = xyz
    return int(round(res / 2 + f * x / (h - z))), int(round(res / 2 - f * y / (h - z)))


def draw_loaded(t):
    """The map of the reach table a built scene goes by (``Table.reach``), drawn on it as it stands."""
    by = {}
    for (a, plid), ok in (t.reach or {}).items():
        by.setdefault(plid, {})[a] = {"reachable": ok}
    return draw_reach(t, by, sorted(t.arms))


def draw_reach(t, by, arms):
    import cv2

    img = np.ascontiguousarray(t.render("top")[:, :, :3]).copy()
    col = {a: tuple(int(255 * c) for c in L.COLORS[L.ARM_COLORS[a]]) for a in arms}
    for plid, d in by.items():
        pl = t.places[plid]
        z = pl.z if pl.kind != "column" else pl.z
        top = t.L.VIEWS["top"]
        u, v = project_top((pl.xy[0], pl.xy[1], z), h=top["pos"][2], fov=top["fov"])
        rad = 17 if pl.kind != "column" else 12
        for i, a in enumerate(arms):
            r = d.get(a)
            c = col[a] if (r and r["reachable"]) else (90, 90, 90)
            # quadrant of a disc: arm 1 bottom, 2 left, 3 top, 4 right (where the arms stand)
            start = {1: 45, 2: 135, 3: 225, 4: 315}[a]
            cv2.ellipse(img, (u, v), (rad, rad), 0, start, start + 90, c, -1, cv2.LINE_AA)
        cv2.circle(img, (u, v), rad, (20, 20, 20), 1, cv2.LINE_AA)
    # legend
    y0 = 18
    for a in arms:
        cv2.rectangle(img, (12, y0 - 11), (30, y0 + 3), col[a], -1)
        cv2.putText(img, f"arm {a} reaches", (36, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
        y0 += 22
    cv2.rectangle(img, (12, y0 - 11), (30, y0 + 3), (90, 90, 90), -1)
    cv2.putText(img, "does not reach", (36, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(img, "each disc: arm 1 bottom quarter, 2 left, 3 top, 4 right", (12, img.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--arm", type=int)
    ap.add_argument("--out")
    ap.add_argument("--config", default="{}")
    ap.add_argument("--merge", nargs="*")
    ap.add_argument("--planned", default=None, help="a plancheck --cells file: the SO-101's table with its camera, from it")
    ap.add_argument("--places", default=None, help="comma list: test only these board places (a quick re-test)")
    ap.add_argument("--shots", default=os.path.expanduser("~/edwin-coord/shots"))
    a = ap.parse_args()
    if a.planned:
        rows = planned(a.scene, a.planned)
        print(json.dumps({"scene": a.scene, "rows": len(rows), "reachable": sum(r["reachable"] for r in rows)}))
    elif a.merge:
        files = sorted(set(sum([glob.glob(f) for f in a.merge], [])))
        rows = merge(a.scene, files, os.path.join(a.shots, a.scene))
        n = sum(1 for r in rows if r["reachable"])
        print(json.dumps({"scene": a.scene, "rows": len(rows), "reachable": n}))
    else:
        run_arm(a.scene, a.arm, a.out, config=json.loads(a.config),
                places=a.places.split(",") if a.places else None)


if __name__ == "__main__":
    main()
