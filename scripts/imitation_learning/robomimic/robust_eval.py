# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to evaluate a trained policy from robomimic across multiple evaluation settings.

This script loads a trained robomimic policy and evaluates it in an Isaac Lab environment
across multiple lighting evaluation settings and seeds. It saves the results
to a specified output directory.
"""

import argparse
import copy
import random
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.envs.utils._manual_success import _prepare_success_term

from isaaclab_tasks.contrib.stack.mdp.stack_events import LIGHTING_SETTINGS
from isaaclab_tasks.utils import parse_env_cfg

parser = argparse.ArgumentParser(description="Evaluate robomimic policy for Isaac Lab environment.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--input_dir", type=Path, required=True, help="Directory containing models to evaluate.")
parser.add_argument(
    "--start_epoch", type=int, default=100, help="Epoch of the checkpoint to start the evaluation from."
)
parser.add_argument("--horizon", type=int, default=400, help="Step horizon of each rollout.")
parser.add_argument("--num_rollouts", type=int, default=15, help="Number of rollouts for each setting.")
parser.add_argument("--num_seeds", type=int, default=3, help="Number of random seeds to evaluate.")
parser.add_argument("--seeds", nargs="+", type=int, default=None, help="List of specific seeds to use.")
parser.add_argument(
    "--log_dir", type=Path, default="/tmp/policy_evaluation_results", help="Directory to write results to."
)
parser.add_argument("--log_file", type=str, default="results", help="Name of output file.")
parser.add_argument(
    "--output_vis_file", type=str, default="visuals.hdf5", help="File path to export recorded episodes."
)
parser.add_argument(
    "--norm_factor_min", type=float, default=None, help="Optional: minimum value of the normalization factor."
)
parser.add_argument(
    "--norm_factor_max", type=float, default=None, help="Optional: maximum value of the normalization factor."
)

add_launcher_args(parser)


def rollout(policy, env: gym.Env, success_term, args: argparse.Namespace, device: torch.device) -> tuple[bool, dict]:
    """Perform a single rollout of the policy in the environment.

    Args:
        policy: The robomimic policy to evaluate.
        env: The environment to evaluate in.
        success_term: The success termination term, evaluated each step to detect task success.
        args: Rollout horizon and optional action normalization bounds.
        device: The device to run the policy on.

    Returns:
        terminated: Whether the rollout terminated successfully.
        traj: The trajectory of the rollout.
    """
    policy.start_episode()
    obs_dict, _ = env.reset()
    traj = dict(actions=[], obs=[], next_obs=[])

    for _ in range(args.horizon):
        # Prepare policy observations
        obs = copy.deepcopy(obs_dict["policy"])
        for ob in obs:
            obs[ob] = torch.squeeze(obs[ob])

        # Check if environment image observations
        if hasattr(env.cfg, "image_obs_list"):
            # Process image observations for robomimic inference
            for image_name in env.cfg.image_obs_list:
                if image_name in obs_dict["policy"].keys():
                    # Convert from hwc uint8 to chw normalized float
                    image = torch.squeeze(obs_dict["policy"][image_name])
                    image = image.permute(2, 0, 1).clone().float()
                    image = image / 255.0
                    image = image.clip(0.0, 1.0)
                    obs[image_name] = image

        traj["obs"].append(obs)

        # Compute actions
        actions = policy(obs)

        # Unnormalize actions if normalization factors are provided
        if args.norm_factor_min is not None and args.norm_factor_max is not None:
            actions = ((actions + 1) * (args.norm_factor_max - args.norm_factor_min)) / 2 + args.norm_factor_min

        actions = torch.from_numpy(actions).to(device=device).view(1, env.action_space.shape[1])

        # Apply actions
        obs_dict, _, terminated, truncated, _ = env.step(actions)
        obs = obs_dict["policy"]

        # Record trajectory
        traj["actions"].append(actions.tolist())
        traj["next_obs"].append(obs)

        if bool(success_term.func(env, **success_term.params)[0]):
            return True, traj
        elif terminated or truncated:
            return False, traj

    return False, traj


def evaluate_model(
    model: Path, env: gym.Env, success_term, args: argparse.Namespace, device: torch.device, seed: int
) -> Iterator[bool]:
    """Yield each trial outcome as soon as its rollout finishes."""
    from robomimic.utils.file_utils import policy_from_checkpoint

    torch.manual_seed(seed)
    env.seed(seed)
    random.seed(seed)
    policy, _ = policy_from_checkpoint(ckpt_path=str(model), device=device, verbose=False)
    for trial in range(args.num_rollouts):
        print(f"[Model: {model.name}] Starting trial {trial}")
        success, _ = rollout(policy, env, success_term, args, device)
        yield success


def evaluate_models(env: gym.Env, success_term, args: argparse.Namespace, device: torch.device) -> None:
    """Write trials and summaries in order to one line-buffered log per seed."""
    models = [
        path
        for path in args.input_dir.iterdir()
        if path.is_file() and int(path.name.split(".")[0].split("_")[-1]) >= args.start_epoch
    ]
    seeds = random.sample(range(10000), args.num_seeds) if args.seeds is None else args.seeds
    for seed in seeds:
        path = args.log_dir / f"{args.log_file}_seed_{seed}"
        path.parent.mkdir(parents=True, exist_ok=True)
        scores = {setting: {} for setting in LIGHTING_SETTINGS}
        with path.open("w", buffering=1) as file:
            for setting in LIGHTING_SETTINGS:
                env.cfg.eval_type = setting
                header = f"Evaluation setting: {setting}\n" + "=" * 80
                print(header)
                print(header, file=file, end="\n\n")

                for model in models:
                    label = f"[Model: {model.name}]"
                    results = []
                    for trial, success in enumerate(evaluate_model(model, env, success_term, args, device, seed)):
                        results.append(success)
                        message = f"{label} Trial {trial}: {success}"
                        print(message, file=file)
                        print(message)

                    successes = results.count(True)
                    rate = successes / len(results)
                    scores[setting][model.name] = rate
                    summary = (
                        f"{label} Successful trials: {successes}, out of {len(results)} trials\n"
                        f"{label} Success rate: {rate}\n"
                        f"{label} Results: {results}"
                    )
                    print(summary, file=file)
                    print("-" * 80 + "\n", file=file)
                    print(f"\n{summary}\n")
                    env.reset()

                print("=" * 80 + "\n", file=file)
                env.reset()

            overall = {m.name: sum(row[m.name] for row in scores.values()) / len(scores) for m in models}
            print("\nResults Summary (success rate):", file=file)
            for setting, rates in {"overall": overall, **scores}.items():
                print(f"\nSetting: {setting}", file=file)
                for model, rate in rates.items():
                    print(f"{model}: {rate}", file=file)
                best = max(rates, key=rates.get)
                print(f"\nBest model for setting {setting} is {best} with success rate {rates[best]}", file=file)


def main() -> None:
    """Launch the task and evaluate every checkpoint across the requested seeds."""
    args, overrides = parser.parse_known_args()
    from robomimic.utils.torch_utils import get_torch_device

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1, overrides=overrides)
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.terminations.time_out = None
    env_cfg.recorders = None
    success_term = _prepare_success_term(env_cfg)
    env_cfg.eval_mode = True

    with launch_simulation(env_cfg, args), closing(gym.make(args.task, cfg=env_cfg).unwrapped) as env:
        evaluate_models(env, success_term, args, get_torch_device(try_to_use_cuda=False))


if __name__ == "__main__":
    main()
