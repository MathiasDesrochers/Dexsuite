"""Lane TD, TD0b: the objects' printed masses (tasks spec 1-4, 12-05), read back from the built Genesis scenes.

Usage: python -m scripts.p2p.mass_check --out <json> [--play-envs 1000]

- Play: builds the port's Play with one env per block (1,000 by default) and reads every env's block mass from
  Genesis' link info, in their env order (env i holds block i mod 1,000), against the pool's printed mass;
  reports min, median, mean and max (g) and the largest difference.
- PreciseAssembly: builds bigpeg.tol10mm and flipblock.tol4mm (4 envs each) and reads the object's mass.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch


def object_masses(env) -> np.ndarray:
    """The object link's mass per env, in the env's policy order."""
    m = env.solver.get_links_inertial_mass(links_idx=[env._obj_link_global])
    m = torch.as_tensor(m).reshape(-1) if torch.as_tensor(m).dim() <= 1 else torch.as_tensor(m)[:, 0]
    m = m.reshape(-1).cpu()
    if m.numel() == 1:
        return np.full(env.num_envs, float(m))
    # Genesis env g holds policy env _g_inv[g]; the policy env i lives in Genesis env _g[i].
    return m[env._g.cpu()].numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--play-envs", type=int, default=1000)
    args = ap.parse_args()

    from dexsuite.environments.p2p.play import P2PPlayEnv
    from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv

    rep = {}
    env = P2PPlayEnv(num_envs=args.play_envs, cfg={})
    got = object_masses(env) * 1000
    want = env.pool.masses[np.arange(args.play_envs) % len(env.pool)] * 1000
    rep["play"] = {
        "envs": args.play_envs, "blocks": len(env.pool),
        "genesis_g": {"min": round(float(got.min()), 2), "median": round(float(np.median(got)), 2),
                      "mean": round(float(got.mean()), 2), "max": round(float(got.max()), 2)},
        "pool_g": {"min": round(float(want.min()), 2), "median": round(float(np.median(want)), 2),
                   "mean": round(float(want.mean()), 2), "max": round(float(want.max()), 2)},
        "max_abs_diff_g": round(float(np.abs(got - want).max()), 4),
        "infill_range": list(env.cfg.assets.block_infill_range),
        "infill_min_max": [round(float(env.pool.infills.min()), 4), round(float(env.pool.infills.max()), 4)],
        "entity_rho0": env._rho0,
    }
    print("TD0b play", json.dumps(rep["play"]), flush=True)
    del env
    rep["precise_assembly"] = {}
    for prob in ("bigpeg.tol10mm", "flipblock.tol4mm"):
        env = P2PPreciseAssemblyEnv(num_envs=4, cfg={"precise_assembly.problem": prob})
        got = object_masses(env) * 1000
        rep["precise_assembly"][prob] = {
            "genesis_g": [round(float(v), 2) for v in got], "rule_g": round(env.problem.object_mass * 1000, 2),
            "effective_density": round(env.problem.object_density, 2), "env_object_mass_g": round(float(env._object_mass[0]) * 1000, 2),
        }
        print("TD0b", prob, json.dumps(rep["precise_assembly"][prob]), flush=True)
        del env
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    main()
