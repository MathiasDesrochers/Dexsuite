"""Lane D, step 5 (D5): their rl_games SAPG training the ported tasks in Genesis, as their train.py does.

Usage:
  python -m scripts.p2p.train_sapg --task p2p_play --num-envs 4096 --max-epochs 20 --run-dir <dir> [--out <json>]
      [--agent scripts/p2p/cfg/PlaySAPG.yaml] [--seed 42] [--set termination.success_steps=10 ...]

Their pipeline (isaacsimenvs/train.py): Isaac Lab env -> isaaclab_rl.RlGamesVecEnvWrapper (clips actions and
observations, routes "policy" -> obs and "critic" -> states, adds extras["time_outs"] = truncated) -> registered
as "rlgpu" -> rl_games.torch_runner.Runner with their observers, train_dir = the run dir. This script keeps it,
with the Genesis env in place of the Isaac one and ``P2PRlGamesVecEnv`` in place of Isaac Lab's wrapper (same
behaviour, rewritten here because isaaclab_rl needs Isaac Lab). The agent YAML is theirs, verbatim
(scripts/p2p/cfg/PlaySAPG.yaml); what this script sets is what their train.py and their docstring set from
the command line: num_actors = num_envs, the minibatch size (their docstring: 4,096 envs -> 16,384, i.e. 4
minibatches of the 16-step horizon), max_epochs, train_dir, device, seed.

Lane TD adds (12-05): --max-hours, a wall-clock budget counted from the script's launch (build included, as lane
R's timeout around their train.py; --started-at carries a retry's original launch): at the first epoch past it
the recorder sets rl_games' max_epochs to that epoch, so rl_games saves its last_<name>_ep_<E> checkpoint and stops
(the same files as the 5 k^2 ones, so the final checkpoint is the highest epoch); and --load-mode (their train.py's
--checkpoint_load_mode, resume by default as lane R's Stage 2).

It also records, for the lane's D5 row: every scalar rl_games writes (losses, fps), the wall clock, torch's peak
GPU memory, and the process's GPU memory as nvidia-smi sees it (sampled every 2 s).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch


# ----------------------------------------------------------------------------------------------------------
# The vector-env wrapper (isaaclab_rl.rl_games.RlGamesVecEnvWrapper's behaviour)
# ----------------------------------------------------------------------------------------------------------


class P2PRlGamesVecEnv:
    def __init__(self, env, rl_device: str, clip_obs: float, clip_actions: float):
        import gym

        self.env = env
        self.device = env.device
        self._rl_device = rl_device
        self._clip_obs = clip_obs
        self._clip_actions = clip_actions
        self.num_envs = env.num_envs
        self.observation_space = gym.spaces.Box(-clip_obs, clip_obs, (env.num_obs,), dtype=np.float32)
        self.state_space = gym.spaces.Box(-clip_obs, clip_obs, (env.num_states,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-clip_actions, clip_actions, (env.num_actions,), dtype=np.float32)

    def get_number_of_agents(self) -> int:
        return 1

    def get_env_info(self) -> dict:
        return {
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "state_space": self.state_space,
        }

    def _process_obs(self, obs_dict):
        obs = obs_dict["policy"].clamp(-self._clip_obs, self._clip_obs).to(self._rl_device)
        states = obs_dict["critic"].clamp(-self._clip_obs, self._clip_obs).to(self._rl_device)
        return {"obs": obs, "states": states}

    def reset(self):
        obs_dict, _ = self.env.reset()
        return self._process_obs(obs_dict)

    def step(self, actions):
        actions = actions.detach().clone().to(self.device)
        actions = torch.clamp(actions, -self._clip_actions, self._clip_actions)
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        extras["time_outs"] = truncated.to(self._rl_device)
        obs = self._process_obs(obs_dict)
        dones = (terminated | truncated).to(self._rl_device)
        return obs, rew.to(self._rl_device), dones, extras

    def close(self):
        self.env.close()


class _GpuEnv:
    """rl_games IVecEnv, as isaaclab_rl.rl_games.RlGamesGpuEnv: forwards to the registered env."""

    def __init__(self, config_name, num_actors, **kwargs):
        from rl_games.common import env_configurations

        self.env = env_configurations.configurations[config_name]["env_creator"](**kwargs)

    def step(self, actions):
        return self.env.step(actions)

    def reset(self):
        return self.env.reset()

    def has_action_masks(self):
        return False

    def get_number_of_agents(self):
        return self.env.get_number_of_agents()

    def get_env_info(self):
        return self.env.get_env_info()

    def seed(self, seed):
        pass

    def set_train_info(self, env_frames, *args, **kwargs):
        pass

    def get_env_state(self):
        return None

    def set_env_state(self, env_state):
        pass


def register_rlgames_env(wrapped, name: str = "rlgpu") -> None:
    from rl_games.common import env_configurations, vecenv

    vecenv.register("P2PGenesisRlgWrapper", lambda config_name, num_actors, **kw: _GpuEnv(config_name, num_actors, **kw))
    env_configurations.register(name, {"vecenv_type": "P2PGenesisRlgWrapper", "env_creator": lambda **kw: wrapped})


# ----------------------------------------------------------------------------------------------------------
# Their observers (isaacsimenvs/utils/rlgames_utils.py @ f67ef45: EnvStatsAlgoObserver, MultiObserver),
# loaded from their clone so the logging is theirs; plus a recorder for the D5 numbers.
# ----------------------------------------------------------------------------------------------------------


def their_observers(play2perfect_root: str):
    import importlib.util

    path = Path(play2perfect_root) / "isaacsimenvs" / "utils" / "rlgames_utils.py"
    spec = importlib.util.spec_from_file_location("p2p_their_rlgames_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EnvStatsAlgoObserver, mod.MultiObserver


class _RecordingWriter:
    def __init__(self, inner, store: dict):
        self._inner, self._store = inner, store

    def add_scalar(self, tag, value, step=None, *a, **kw):
        try:
            v = float(value.item() if hasattr(value, "item") else value)
        except Exception:  # noqa: BLE001
            v = None
        self._store.setdefault(tag, []).append((int(step) if step is not None else None, v))
        return self._inner.add_scalar(tag, value, step, *a, **kw)

    def __getattr__(self, item):
        return getattr(self._inner, item)


def make_recorder(max_hours: float = 0.0, keep_scalars: bool = True, progress_file: str = "", t_start: float = 0.0,
                  save_every_hours: float = 0.0):
    from rl_games.common.algo_observer import AlgoObserver

    class D5Recorder(AlgoObserver):
        def __init__(self):
            super().__init__()
            self.scalars: dict = {}
            self.epochs: list = []
            self.t0 = time.time()
            self.t_first = None
            self.budget_hit = None
            self.t_saved = None

        def after_init(self, algo):
            self.algo = algo
            if keep_scalars:
                algo.writer = _RecordingWriter(algo.writer, self.scalars)

        def after_print_stats(self, frame, epoch_num, total_time):
            now = time.time()
            if self.t_first is None:
                self.t_first = now
            self.epochs.append({"epoch": int(epoch_num), "frame": int(frame), "total_time_s": float(total_time),
                                "wall_s": now - self.t0})
            if progress_file and (len(self.epochs) % 50 == 1):
                with open(progress_file, "a") as fh:
                    fh.write(json.dumps(self.epochs[-1]) + "\n")
            if save_every_hours > 0:  # wall-clock checkpoints, named as rl_games' 5 k^2 ones (evals pick both)
                if self.t_saved is None:
                    self.t_saved = now
                elif now - self.t_saved >= save_every_hours * 3600.0:
                    self.t_saved = now
                    name = self.algo.config["name"]
                    self.algo.save(os.path.join(self.algo.nn_dir, f"last_{name}_ep_{int(epoch_num)}_rew_wall"))
            if max_hours > 0 and self.budget_hit is None and now - (t_start or self.t0) >= max_hours * 3600.0:
                self.budget_hit = int(epoch_num)
                self.algo.max_epochs = int(epoch_num)  # rl_games saves last_<name>_ep_<E> and stops this epoch
                print(f"TD_BUDGET {max_hours} h reached at epoch {epoch_num}", flush=True)

    return D5Recorder()


class GpuSampler(threading.Thread):
    """Max GPU memory of this process (MiB) as nvidia-smi lists it, and of the whole card."""

    def __init__(self, period: float = 2.0):
        super().__init__(daemon=True)
        self.period, self.pid = period, os.getpid()
        self.proc_max = 0
        self.card_max = 0
        self.stop = False

    def run(self):
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                for line in out.strip().splitlines():
                    pid, mem = [x.strip() for x in line.split(",")]
                    if int(pid) == self.pid:
                        self.proc_max = max(self.proc_max, int(mem))
                card = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=10).stdout
                self.card_max = max(self.card_max, int(card.strip().splitlines()[0]))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.period)


# ----------------------------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="p2p_play", choices=("p2p_play", "p2p_precise_assembly"))
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--minibatch-size", type=int, default=0, help="0: 4 minibatches of the horizon (num_envs*16/4)")
    ap.add_argument("--agent", default="", help="rl_games YAML (default: theirs for the task, vendored in scripts/p2p/cfg)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--name", default="0_play_sapg")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rl-device", default="cuda:0")
    ap.add_argument("--play2perfect", default=os.path.expandvars("$P2P/play2perfect"))
    ap.add_argument("--set", nargs="*", default=[], help="env cfg overrides, key=value (YAML values)")
    ap.add_argument("--agent-set", nargs="*", default=[], help="agent YAML overrides, dotted key=value (tests only)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--load-mode", default="resume", choices=("resume", "weights"))
    ap.add_argument("--max-hours", type=float, default=0.0, help="wall-clock budget from launch, build included (0: off)")
    ap.add_argument("--save-frequency", type=int, default=0, help="their save_frequency (5: checkpoints at 5 k^2)")
    ap.add_argument("--started-at", type=float, default=0.0, help="unix time the budget counts from (default: now)")
    ap.add_argument("--save-every-hours", type=float, default=0.0,
                    help="also a checkpoint every this many wall-clock hours (0: off; lane TD's long fine-tunes, 0.5)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    t_launch = args.started_at or time.time()

    import yaml
    from omegaconf import OmegaConf
    from rl_games.torch_runner import Runner


    here = Path(__file__).resolve().parent
    agent_path = args.agent or str(here / "cfg" / ("PlaySAPG.yaml" if args.task == "p2p_play" else "PreciseAssemblySAPG.yaml"))
    agent = OmegaConf.load(agent_path)
    # Their YAML refers to the env's scene (num_actors: ${....env.scene.num_envs}); set what train.py resolves.
    agent.params.config.num_actors = args.num_envs
    agent.params.config.full_experiment_name = args.name
    agent.params.config.name = args.name
    agent.params.config.max_epochs = args.max_epochs
    agent.params.config.minibatch_size = args.minibatch_size or (args.num_envs * agent.params.config.horizon_length // 4)
    agent.params.config.central_value_config.minibatch_size = agent.params.config.minibatch_size
    agent.params.seed = args.seed
    agent.params.config.train_dir = args.run_dir
    if args.save_frequency:
        agent.params.config.save_frequency = args.save_frequency
    agent.params.config.device = args.rl_device
    agent.params.config.device_name = args.rl_device
    for kv in args.agent_set:
        k, v = kv.split("=", 1)
        OmegaConf.update(agent, k, yaml.safe_load(v), merge=False)
    agent_cfg = OmegaConf.to_container(agent, resolve=True)

    overrides = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        overrides[k] = yaml.safe_load(v)

    import genesis as gs

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning", performance_mode=True)
    if args.task == "p2p_play":
        from dexsuite.environments.p2p.play import P2PPlayEnv as Env
    else:
        from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv as Env

    sampler = GpuSampler()
    sampler.start()
    t0 = time.time()
    env = Env(num_envs=args.num_envs, cfg=overrides, seed=args.seed)
    t_build = time.time() - t0
    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_act = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = P2PRlGamesVecEnv(env, args.rl_device, clip_obs, clip_act)
    register_rlgames_env(wrapped)

    EnvStats, Multi = their_observers(args.play2perfect)
    long_run = args.max_hours > 0
    rec = make_recorder(args.max_hours, keep_scalars=not long_run,
                        progress_file=str(Path(args.run_dir) / "progress.jsonl") if long_run else "", t_start=t_launch,
                        save_every_hours=args.save_every_hours)
    runner = Runner(Multi([EnvStats(), rec]))
    Path(args.run_dir).mkdir(parents=True, exist_ok=True)
    runner.load(agent_cfg)
    runner.reset()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    status = "ok"
    try:
        runner.run({"train": True, "play": False, "checkpoint": args.checkpoint, "checkpoint_load_mode": args.load_mode})
    except SystemExit:
        pass
    except Exception as e:  # noqa: BLE001
        status = f"error: {type(e).__name__}: {e}"
        import traceback

        traceback.print_exc()
    t_train = time.time() - t1
    time.sleep(2.5)
    sampler.stop = True

    def last(tag):
        v = rec.scalars.get(tag)
        return v[-1][1] if v else None

    def series(tag):
        return [x[1] for x in rec.scalars.get(tag, [])]

    a_l, c_l = series("losses/a_loss"), series("losses/c_loss")
    frames = rec.epochs[-1]["frame"] if rec.epochs else None
    res = {
        "task": args.task,
        "num_envs": args.num_envs,
        "status": status,
        "epochs_done": len(rec.epochs),
        "minibatch_size": agent_cfg["params"]["config"]["minibatch_size"],
        "build_s": t_build,
        "train_wall_s": t_train,
        "frames": frames,
        "env_steps_per_s_wall": (frames / t_train) if frames else None,
        "step_fps_last": last("performance/step_fps"),
        "step_inference_rl_update_fps_last": last("performance/step_inference_rl_update_fps"),
        "a_loss": a_l,
        "c_loss": c_l,
        "losses_finite": bool(a_l) and all(np.isfinite(a_l)) and all(np.isfinite(c_l)),
        "torch_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
        "proc_gpu_peak_mib": sampler.proc_max,
        "card_gpu_peak_mib": sampler.card_max,
        "max_hours": args.max_hours,
        "budget_hit_epoch": rec.budget_hit,
        "first_epoch_wall_s": (rec.t_first - t_launch) if rec.t_first else None,
        "launched_at": t_launch,
        "object_ang_capped": int(getattr(env, "_ang_capped", 0)),
        "checkpoint": args.checkpoint,
        "load_mode": args.load_mode,
        "save_every_hours": args.save_every_hours,
        "epochs": rec.epochs,
    }
    print("TRAIN_SAPG " + json.dumps({k: v for k, v in res.items() if k != "epochs"}))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
