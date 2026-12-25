# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Drive the warehouse course using only the latest 360° OvRTX lidar scan."""

import argparse
import time
from collections.abc import Mapping

import gymnasium as gym
import torch
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import validate

from isaaclab_rl.entrypoints.common import request_determinism

from isaaclab_tasks.contrib.lidar_navigation.mdp import clean_arrival
from isaaclab_tasks.contrib.lidar_navigation.policy import GapFollower
from isaaclab_tasks.utils import parse_env_cfg, setup_preset_cli


def main() -> None:
    """Run a bounded navigation demo, headless unless a viewer is requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    task_id = "IsaacContrib-Navigation-Lidar"
    parser.add_argument("--task", default=task_id, choices=[task_id])
    parser.add_argument("--num_envs", type=int, default=None, help="Number of parallel robots (default: 1024).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--num_steps", type=int, default=64, help="Number of control steps.")
    mode.add_argument("--evaluate", action="store_true", help="Score each robot's first episode and exit.")
    parser.add_argument("--real-time", action="store_true", help="Pace the rollout at simulation speed.")
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser)
    if args.evaluate and args.real_time:
        parser.error("--real-time cannot be used with --evaluate")
    if args.num_steps < 1:
        parser.error("--num_steps must be positive")

    try:
        cfg = parse_env_cfg(args.task, num_envs=args.num_envs, device=args.device, overrides=overrides)
        # Use the same entrance-only resets as PPO playback without capping the scripted batch at 50.
        num_envs = cfg.scene.num_envs
        cfg.play_mode()
        cfg.scene.num_envs = num_envs
        validate(cfg)
    except ValueError as exc:
        parser.error(str(exc))
    if cfg.scene.num_envs < 1:
        parser.error("--num_envs must be positive")
    request_determinism(args, cfg)
    with launch_simulation(cfg, args):
        # Launch resolves one entry per active backend. Avoid uploading the batch's scans to the host.
        if cfg.scene.num_envs == 1:
            for viewer in cfg.sim.visualizer_cfgs:
                if isinstance(viewer.backend, NewtonGLBackendCfg):
                    viewer.backend.show_lidar_hits = True
        with gym.make(args.task, cfg=cfg) as env, torch.inference_mode():
            controller = GapFollower(env.unwrapped.device)
            if not args.evaluate:
                _rollout(env, controller, args.num_steps, args.real_time)
                return

            from isaaclab_rl.entrypoints.backends.play_rsl_rl import score_policy
            from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

            episodes, reward, seconds, endings = score_policy(RslRlVecEnvWrapper(env), _GapFollowerPolicy(controller))
            print(f"{episodes} episodes, mean reward {reward:.3f}, mean duration {seconds:.3f} s")
            for name, fraction in endings.items():
                print(f"  {name}: {fraction:.2%}")


def _rollout(env: gym.Env, controller: GapFollower, num_steps: int, real_time: bool) -> None:
    """Drive the robots and count clean arrivals and collisions across all episodes."""
    task = env.unwrapped
    obs, _ = env.reset()
    successes = torch.zeros((), dtype=torch.int32, device=task.device)
    collisions = torch.zeros_like(successes)
    for step in range(num_steps):
        if not task.sim.is_running():
            break
        if real_time:
            start = time.perf_counter()
        scan = obs["policy"]
        actions = controller(scan)
        if step in (0, num_steps - 1):
            front, left, right = scan[0, [0, 90, 270]].tolist()
            speed, turn = actions[0].tolist()
            print(
                f"Step {step}, robot 0: ranges [m] front={front:.2f}, left={left:.2f}, right={right:.2f};"
                f" speed={speed:.2f} m/s, turn={turn:.2f} rad/s"
            )
        obs, _, _, _, _ = env.step(actions)
        successes += clean_arrival(task).sum()
        collisions += task.termination_manager.get_term("collision").sum()
        if real_time:
            time.sleep(max(0.0, task.step_dt - (time.perf_counter() - start)))
    print(f"Robots: {task.num_envs} | Arrivals: {successes.item()} | Collisions: {collisions.item()}")


class _GapFollowerPolicy:
    """Adapt the stateless controller to the same first-episode evaluator as PPO."""

    def __init__(self, controller: GapFollower) -> None:
        self.controller = controller

    def __call__(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.controller(obs["policy"])

    def reset(self, dones: torch.Tensor) -> None:
        """The controller has no state to clear between episodes."""


if __name__ == "__main__":
    main()
