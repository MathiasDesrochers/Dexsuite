"""Lane G, step 7: robot.hand_drive implicit vs explicit, checked on CPU (the saturated-finger term, code review section 3).

  python -m scripts.p2p.g.hand_drive_check --out <json> [--set key=value ...]

Per mode, in the Play env (eval DR off, the hand in the air above the table, the arm held at its default pose):
1. **Saturated acceleration:** env e (e = 0..15) commands hand joint e to its upper limit from rest at 0 (the drive
   saturates at the cap); one physics step; acceleration = velocity / dt. Explicit should reach torque / inertia.
2. **Step response:** env e commands hand joint e to half its upper limit; 0.5 s of physics steps; per joint the time to
   90 % of the step, the overshoot, the final error, and whether it settles (no growing oscillation).
3. **Random actions:** 64 envs, 300 control steps of uniform actions with training DR; every state finite, sim errors,
   seconds per control step.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch


def build(mode, n, extra, dr_on=False):
    from dexsuite.environments.p2p.play import P2PPlayEnv
    from scripts.p2p.eval_policy import EVAL_DR_OFF

    over = {} if dr_on else dict(EVAL_DR_OFF)
    over["robot.hand_drive"] = mode
    over.update(extra)
    env = P2PPlayEnv(num_envs=n, cfg=over, seed=0)
    env.reset()
    return env


def physics_steps(env, k):
    for _ in range(k):
        env._apply_action()
        env._physics_step()
    env._refresh()


def probe(mode, extra):
    env = build(mode, 16, extra)
    dt = env.cfg.sim.dt
    lo, hi = env._joint_lower[7:], env._joint_upper[7:]
    out = {}
    # 1. saturated acceleration from rest
    env._reset_idx(torch.arange(16, device=env.device))
    env._refresh()
    tgt = env._cur_targets.clone()
    tgt[:, 7:] = 0.0
    for e in range(16):
        tgt[e, 7 + e] = hi[e]
    env._cur_targets[:] = tgt
    env._prev_targets[:] = tgt
    v0 = env.joint_vel_raw[:, 7:].clone()
    physics_steps(env, 1)
    acc = [(float(env.joint_vel_raw[e, 7 + e]) - float(v0[e, e])) / dt for e in range(16)]
    out["sat_acc_rad_s2"] = [round(a, 1) for a in acc]
    # 2. step response to half the upper limit
    env._reset_idx(torch.arange(16, device=env.device))
    env._refresh()
    tgt = env._cur_targets.clone()
    tgt[:, 7:] = 0.0
    step = torch.zeros(16, device=env.device)
    for e in range(16):
        step[e] = 0.5 * hi[e]
        tgt[e, 7 + e] = step[e]
    env._cur_targets[:] = tgt
    env._prev_targets[:] = tgt
    traj = []
    for _ in range(60):
        physics_steps(env, 1)
        traj.append([float(env.joint_pos_raw[e, 7 + e]) for e in range(16)])
    traj = np.array(traj)
    rows = []
    for e in range(16):
        s = float(step[e])
        x = traj[:, e]
        t90 = next((i + 1 for i, xi in enumerate(x) if xi >= 0.9 * s), None)
        late = x[40:]
        rows.append({"t90_s": round(t90 * dt, 4) if t90 else None, "overshoot_pct": round(100 * max(0.0, x.max() - s) / s, 1),
                     "final_err_rad": round(float(x[-1] - s), 4), "late_swing_rad": round(float(late.max() - late.min()), 4)})
    out["step"] = rows
    out["finite"] = bool(np.isfinite(traj).all())
    env.close()
    return out


def rollout(mode, extra):
    env = build(mode, 64, extra, dr_on=True)
    t0 = time.time()
    bad = 0
    for _ in range(300):
        env.step((torch.rand(64, env.num_actions, device=env.device) * 2 - 1))
        bad += int((~torch.isfinite(env.joint_pos_raw)).any(-1).sum())
    res = {"s_per_control_step": round((time.time() - t0) / 300, 4), "nonfinite_env_steps": bad,
           "sim_error_counts": dict(getattr(env, "sim_error_counts", {}) or {})}
    env.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    import yaml
    import genesis as gs

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning", performance_mode=True)
    from dexsuite.environments.p2p import _franka_leap as fl

    extra = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        extra[k] = yaml.safe_load(v)
    res = {"joints": list(fl.HAND_JOINTS), "set": extra}
    for mode in ("implicit", "explicit"):
        res[mode] = probe(mode, extra)
        res[mode]["rollout"] = rollout(mode, extra)
        print("DRIVE", mode, json.dumps(res[mode]), flush=True)
    imp, exp_ = res["implicit"]["sat_acc_rad_s2"], res["explicit"]["sat_acc_rad_s2"]
    res["sat_acc_ratio_implicit_over_explicit"] = [round(a / b, 3) if b else None for a, b in zip(imp, exp_)]
    print("RATIO", res["sat_acc_ratio_implicit_over_explicit"], flush=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
