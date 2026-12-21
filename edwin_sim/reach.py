"""The reach check: for every place a move can involve and every arm, can the arm do the move there?

    python -m edwin_sim.reach --scene shape --arm 2 --out ~/edwin-coord/runs/reach/shape_arm2.json   # one arm, in sim
    python -m edwin_sim.reach --scene shape --merge ~/edwin-coord/runs/reach/shape_arm*.json          # table + image

Reachable means (1) IK converges at the approach (safe height) and grasp poses within joint limits, for some
allowed gripper yaw, AND (2) a scripted pick-and-place there actually succeeds in sim. Part (2) runs for the
places an arm must reach: every board place (the arm brings one of its own pieces there and takes it back) and
the arm's own supply slots (the pieces go back to the next free slot, so each slot is used). Another arm's
supply slots get the IK part only, marked so.

Outputs per scene (``--merge``): ``reach/<scene>.json`` (read by Table to refuse unreachable moves),
``reach/<scene>.csv``, ``reach/<scene>.md`` and a top-down image ``shots/<scene>/reach_top.png`` where each
place is coloured by which arms reach it.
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
from edwin_sim import scenes, so101

HERE = os.path.dirname(os.path.abspath(__file__))
BOARD_KINDS = ("spot", "cell", "column")


def ik_check(t, arm_id, place_id):
    """(ok, why) for the IK half: approach and grasp poses at the place, for the scene's piece kind."""
    arm = t.arms[arm_id]
    pl = t.places[place_id]
    if pl.kind in ("top", "out"):
        return None, "Jenga place: see the Jenga test"
    if pl.kind == "column":
        g = t.config["c4"]
        lp = scenes.disc_grasp_lp(t)
        c = np.array([pl.xy[0], g["rack_y"], g["height"] - 0.014 + g["disc_d"] / 2])
        r = scenes.plan_grasp(arm, c, [math.pi / 2, -math.pi / 2], lp, approach=0.025)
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


def sim_check_arm(t, arm_id, log=print):
    """Pick-and-place tests for one arm: each board place there and back, using the arm's own pieces and slots."""
    rows = {}
    own_slots = [pid for pid, pl in t.places.items() if pl.kind == "slot" and pl.owner == arm_id]
    board = [pid for pid, pl in t.places.items() if pl.kind in BOARD_KINDS]
    mine = [pid for pid, p in t.pieces.items() if p.owner == arm_id and p.movable]
    if not mine:
        return rows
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
        # a piece of ours that is on one of our slots
        piece = next((pid for pid in mine if t.piece_place(pid) in own_slots), None)
        if piece is None:
            rows[plid] = {"sim": None, "why": "no piece of this arm left on its slots"}
            continue
        src = t.piece_place(piece)
        t0 = time.time()
        r1 = t.do_move(arm_id, piece, plid)
        if pl.kind == "column":
            ok = r1["ok"]
            rows[plid] = {"sim": ok, "why": "" if ok else r1["reason"], "error_m": r1.get("error_m")}
            log(f"arm {arm_id} {piece} -> {plid}: {r1['ok']} {r1['reason']} ({time.time()-t0:.0f} s)")
            # the disc stays in the rack; use the next piece next time
            mine = [m for m in mine if m != piece]
            continue
        # back to the next free slot of ours (so every slot gets used)
        free = [s for s in own_slots[k:] + own_slots[:k] if t.occupant(s) is None]
        k = (k + 1) % len(own_slots)
        back = free[0] if free else src
        r2 = t.do_move(arm_id, piece, back) if r1["ok"] else {"ok": False, "reason": "not run"}
        ok = bool(r1["ok"] and r2["ok"])
        why = "" if ok else ("there: " + r1["reason"] if not r1["ok"] else "back: " + r2["reason"])
        rows[plid] = {"sim": ok, "why": why, "error_m": r1.get("error_m")}
        rows.setdefault(back, {"sim": r2["ok"], "why": "" if r2["ok"] else r2["reason"], "error_m": r2.get("error_m")})
        if r2["ok"]:
            rows[back] = {"sim": True, "why": "", "error_m": r2.get("error_m")}
        log(f"arm {arm_id} {piece} {src} -> {plid} -> {back}: {r1['ok']} {r2['ok']} {why} ({time.time()-t0:.0f} s)")
        if not r1["ok"] or not r2["ok"]:
            # put things straight for the next test: a piece left off its slot stays where it fell
            mine = [m for m in mine if t.piece_place(m) in own_slots] or mine
    # own slots never used as a destination: test by moving a piece into each from wherever it sits
    for s in own_slots:
        if s in rows:
            continue
        piece = next((pid for pid in mine if t.piece_place(pid) in own_slots and t.piece_place(pid) != s), None)
        if piece is None or t.occupant(s) is not None:
            rows[s] = {"sim": None, "why": "slot holds a piece at the start; picking from it is tested"
                       if t.occupant(s) is not None else "no piece to test with"}
            continue
        r = t.do_move(arm_id, piece, s)
        rows[s] = {"sim": r["ok"], "why": "" if r["ok"] else r["reason"], "error_m": r.get("error_m")}
        log(f"arm {arm_id} {piece} -> slot {s}: {r['ok']} {r['reason']}")
    return rows


def run_arm(scene, arm_id, out, seed=0, config=None):
    from edwin_sim.scene import Table

    t = Table.build(scene, seed=seed, cameras=False, **(config or {}))
    t.reach = None
    res = {"scene": scene, "arm": arm_id, "config": config or {}, "ik": {}, "sim": {}}
    for plid, pl in t.places.items():
        if pl.kind in ("top", "out"):
            continue
        ok, why = ik_check(t, arm_id, plid)
        res["ik"][plid] = {"ok": ok, "why": why}
    res["sim"] = sim_check_arm(t, arm_id)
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
    outdir = os.path.join(HERE, "reach")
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


def project_top(xyz, res=960, h=1.30, fov=28.0):
    f = (res / 2) / math.tan(math.radians(fov / 2))
    x, y, z = xyz
    return int(round(res / 2 + f * x / (h - z))), int(round(res / 2 - f * y / (h - z)))


def draw_reach(t, by, arms):
    import cv2

    img = np.ascontiguousarray(t.render("top")[:, :, :3]).copy()
    col = {a: tuple(int(255 * c) for c in L.COLORS[L.ARM_COLORS[a]]) for a in arms}
    for plid, d in by.items():
        pl = t.places[plid]
        z = pl.z if pl.kind != "column" else pl.z
        u, v = project_top((pl.xy[0], pl.xy[1], z))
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
    ap.add_argument("--shots", default=os.path.expanduser("~/edwin-coord/shots"))
    a = ap.parse_args()
    if a.merge:
        files = sorted(set(sum([glob.glob(f) for f in a.merge], [])))
        rows = merge(a.scene, files, os.path.join(a.shots, a.scene))
        n = sum(1 for r in rows if r["reachable"])
        print(json.dumps({"scene": a.scene, "rows": len(rows), "reachable": n}))
    else:
        run_arm(a.scene, a.arm, a.out, config=json.loads(a.config))


if __name__ == "__main__":
    main()
