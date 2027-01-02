# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Replay recorded demonstrations in Isaac Lab environments."""

import argparse
import contextlib
import logging
import os
import sys

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks
from isaaclab.envs.utils._manual_success import _prepare_success_term
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler
from isaaclab.utils.string import string_to_callable
from isaaclab.visualizers import add_key_callbacks

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

logger = logging.getLogger(__name__)

State = dict[str, "State | torch.Tensor | np.ndarray"]

args_cli: argparse.Namespace
"""Parsed command line, set by :func:`_parse_args`."""


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser, including the simulation launcher arguments."""
    parser = argparse.ArgumentParser(description="Replay demonstrations in Isaac Lab environments.")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to replay episodes.")
    parser.add_argument("--task", type=str, default=None, help="Force to use the specified task.")
    parser.add_argument(
        "--select_episodes",
        type=int,
        nargs="+",
        default=[],
        help="A list of episode indices to be replayed. Keep empty to replay all in the dataset file.",
    )
    parser.add_argument(
        "--dataset_file", type=str, default="datasets/dataset.hdf5", help="Dataset file to be replayed."
    )
    parser.add_argument(
        "--validate_states",
        action="store_true",
        default=False,
        help="Compare the recorded state with every field in the replayed scene. Requires --num_envs 1.",
    )
    parser.add_argument(
        "--validate_success_rate",
        action="store_true",
        default=False,
        help="Validate the replay success rate using the task environment termination criteria",
    )
    parser.add_argument(
        "--reset_sim_buffer_each_episode",
        action="store_true",
        default=False,
        help=(
            "Before loading each episode's initial state, call env.sim.reset() to clear"
            " simulation buffers. Only valid with --num_envs 1."
        ),
    )

    parser.add_argument(
        "--external_callback", default=None, help="Fully qualified path to an externally defined callback."
    )
    add_launcher_args(parser)
    return parser


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` (default ``sys.argv[1:]``) into :data:`args_cli`; Hydra task overrides stay in ``sys.argv``."""
    global args_cli
    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    parser = _build_parser()
    args_cli, hydra_args = setup_preset_cli(parser)
    # The task's physics, cameras and visualizers decide whether Kit runs; the pause/resume keys work
    # with any visualizer.

    # Call an external callback if requested.
    if args_cli.external_callback:
        remaining = string_to_callable(args_cli.external_callback, separator=".")()
        if remaining is not None:
            _, hydra_args = setup_preset_cli(parser, remaining)
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


is_paused = False


def play_cb():
    global is_paused
    is_paused = False


def pause_cb():
    global is_paused
    is_paused = True


def _numpy_to_tensor(value: np.ndarray | np.generic, device: torch.device) -> torch.Tensor:
    # Torch cannot wrap a reversed view, even if the reversed dimension has size one.
    if any(stride < 0 for stride in value.strides):
        value = value.copy()
    return torch.as_tensor(value, device=device)


def compare_states(state_from_dataset: State, runtime_state: State, runtime_env_index: int) -> tuple[bool, str]:
    """Compare one recorded step with one environment, allowing an absolute error of 0.01.

    The scene defines the fields to check. EpisodeData retains a leading dimension of size one
    for the recorded step. Unbatched fields are also accepted.

    Returns:
        Whether the states match and the first differing component of each field.
        Missing asset groups are reported alongside other mismatches.

    Raises:
        KeyError: If a recorded group lacks an asset or field.
        ValueError: If field shapes differ.
    """
    mismatches = []

    def compare(recorded, runtime):
        if isinstance(runtime, dict):
            for key, value in runtime.items():
                keys.append(key)
                compare(recorded[key], value)
                keys.pop()
            return

        actual = runtime[runtime_env_index]
        if isinstance(runtime, np.ndarray):
            actual = _numpy_to_tensor(actual, recorded.device)
        if isinstance(recorded, np.ndarray):
            recorded = _numpy_to_tensor(recorded, actual.device)
        if recorded.shape == (1, *actual.shape):
            recorded = recorded[0]
        if recorded.shape != actual.shape:
            raise ValueError(
                f"Shape mismatch for {'.'.join(keys)}: dataset {tuple(recorded.shape)}, runtime {tuple(actual.shape)}"
            )

        matches = (recorded - actual).abs() <= 0.01
        if matches.all():
            return

        # Report one component even when an entire mesh differs.
        index = tuple(torch.nonzero_static(~matches, size=1)[0].tolist())
        path = "".join(f'["{key}"]' for key in keys) + "".join(f"[{i}]" for i in index)
        mismatches.append(f"\tState {path} differs: dataset {recorded[index].item()}, runtime {actual[index].item()}")

    for group, assets in runtime_state.items():
        if not assets:
            continue
        if group not in state_from_dataset:
            mismatches.append(f'\tCannot validate "{group}": missing from the recorded step.')
            continue
        keys = [group]
        compare(state_from_dataset[group], assets)
    return not mismatches, "\n".join(mismatches)


def replay_episodes_loop(  # noqa: C901
    env,
    dataset_file_handler: HDF5DatasetFileHandler,
    episode_names: list[str],
    episode_count: int,
    episode_indices_to_replay: list[int],
    num_envs: int,
    success_term,
    state_validation_enabled: bool,
    idle_action: torch.Tensor,
    reset_sim_buffer_each_episode: bool,
) -> tuple[int, int, list[int]]:
    """Run the replay loop until all selected episodes finish or the app exits.

    Returns:
        Tuple of (replayed_episode_count, recorded_episode_count, failed_demo_ids).
    """
    replayed_episode_count = 0
    recorded_episode_count = 0
    failed_demo_ids: list[int] = []
    pending = (index for index in episode_indices_to_replay if index < episode_count)
    active: dict[int, tuple[int, EpisodeData]] = {}
    first_step = True

    with contextlib.suppress(KeyboardInterrupt), torch.inference_mode():
        while env.sim.is_running():
            actions = idle_action.clone()
            for env_id in range(num_envs):
                if env_id in active:
                    index, episode = active[env_id]
                    action = episode.get_next_action()
                    if action is not None:
                        actions[env_id] = action
                        continue

                    del active[env_id]
                    if success_term is not None:
                        if bool(success_term.func(env, **success_term.params)[env_id]):
                            recorded_episode_count += 1
                            plural = "s" if recorded_episode_count > 1 else ""
                            print(
                                f"Successfully replayed {recorded_episode_count} episode{plural} out"
                                f" of {replayed_episode_count} demos."
                            )
                        elif index not in failed_demo_ids:
                            failed_demo_ids.append(index)

                index = next(pending, None)
                if index is None:
                    continue
                replayed_episode_count += 1
                print(f"{replayed_episode_count:4}: Loading #{index} episode to env_{env_id}")
                episode = dataset_file_handler.load_episode(episode_names[index], env.device)
                active[env_id] = index, episode
                if reset_sim_buffer_each_episode:
                    env.sim.reset()
                env.reset_to(episode.get_initial_state(), torch.tensor([env_id], device=env.device), is_relative=True)
                actions[env_id] = episode.get_next_action()

            if not active:
                break
            while is_paused and not first_step:
                env.sim.step_visualization()
            env.step(actions)
            first_step = False

            if state_validation_enabled:
                index, episode = active[0]
                if "states" not in episode.data:
                    continue
                step = episode.next_action_index - 1
                recorded = episode.get_state(step)
                if recorded is None:
                    raise ValueError(f"Incomplete recorded state at action {step} in episode {index}")
                matched, log = compare_states(recorded, env.scene.get_state(is_relative=True), 0)
                result = "matched." if matched else "mismatched."
                print(f"Validating states at action-index: {step:4}\t- {result}")
                if log:
                    print(log)

    return replayed_episode_count, recorded_episode_count, failed_demo_ids


def main():
    """Replay episodes loaded from a file."""
    # Load dataset
    if not os.path.exists(args_cli.dataset_file):
        raise FileNotFoundError(f"The dataset file {args_cli.dataset_file} does not exist.")
    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(args_cli.dataset_file)
    episode_count = dataset_file_handler.get_num_episodes()

    if episode_count == 0:
        print("No episodes found in the dataset.")
        exit()

    episode_indices_to_replay = list(args_cli.select_episodes)
    if len(episode_indices_to_replay) == 0:
        episode_indices_to_replay = list(range(episode_count))

    if args_cli.task is None:
        args_cli.task = dataset_file_handler.get_env_name()
    if not args_cli.task:
        raise ValueError("Task/env name was not specified nor found in the dataset.")
    env_name = args_cli.task.split(":")[-1]

    num_envs = args_cli.num_envs
    if args_cli.reset_sim_buffer_each_episode and num_envs != 1:
        raise ValueError(
            "--reset_sim_buffer_each_episode is only supported with a single environment (--num_envs 1). "
            f"Got num_envs={num_envs}. Use --num_envs 1 or disable --reset_sim_buffer_each_episode."
        )

    env_cfg, _ = resolve_task_config(env_name, "")
    env_cfg.scene.num_envs = num_envs
    if args_cli.reset_sim_buffer_each_episode and hasattr(env_cfg.sim.physics, "reload_stage_on_reset"):
        env_cfg.sim.physics.reload_stage_on_reset = True

    # extract success checking function to invoke in the main loop
    success_term = _prepare_success_term(env_cfg, disable_terminations=True)
    if not args_cli.validate_success_rate:
        success_term = None
    elif success_term is None:
        print(
            "No success termination term was found in the environment."
            " Will not be able to mark recorded demos as successful."
        )

    # Replay applies recorded actions without automatic episode resets.
    env_cfg.recorders = {}

    with contextlib.closing(dataset_file_handler), launch_simulation(env_cfg, args_cli):
        replay_dataset(env_cfg, dataset_file_handler, episode_count, episode_indices_to_replay, success_term)


def replay_dataset(
    env_cfg,
    dataset_file_handler: HDF5DatasetFileHandler,
    episode_count: int,
    episode_indices_to_replay: list[int],
    success_term,
):
    """Create the environment and replay the selected episodes of the dataset."""
    num_envs = args_cli.num_envs

    state_validation_enabled = args_cli.validate_states and num_envs == 1
    if args_cli.validate_states and num_envs > 1:
        logger.warning("State validation is only supported with a single environment. Skipping state validation.")

    with gym.make(args_cli.task, cfg=env_cfg) as wrapped:
        env = wrapped.unwrapped
        if hasattr(env_cfg, "idle_action"):
            idle_action = torch.tensor(env_cfg.idle_action, device=env.device).repeat(num_envs, 1)
        else:
            idle_action = torch.zeros(env.action_space.shape, device=env.device)

        env.reset()
        add_key_callbacks(env.sim.visualizers, {"N": play_cb, "B": pause_cb})
        print('Press "B" to pause and "N" to resume the replayed actions.')

        episode_names = list(dataset_file_handler.get_episode_names())
        replayed_episode_count, recorded_episode_count, failed_demo_ids = replay_episodes_loop(
            env,
            dataset_file_handler,
            episode_names,
            episode_count,
            episode_indices_to_replay,
            num_envs,
            success_term,
            state_validation_enabled,
            idle_action,
            args_cli.reset_sim_buffer_each_episode,
        )

    plural_trailing_s = "s" if replayed_episode_count > 1 else ""
    print(f"Finished replaying {replayed_episode_count} episode{plural_trailing_s}.")

    # Print success statistics only if validation was enabled
    if success_term is not None:
        print(f"Successfully replayed: {recorded_episode_count}/{replayed_episode_count}")

        # Print failed demo IDs if any
        if failed_demo_ids:
            print(f"\nFailed demo IDs ({len(failed_demo_ids)} total):")
            print(f"  {sorted(failed_demo_ids)}")


def run_replay_demos_cli(argv: list[str] | None = None) -> int:
    """Replay recorded demonstrations from the command line.

    Args:
        argv: Command-line arguments, excluding the program name. Defaults to ``sys.argv[1:]``.
            ``sys.argv`` is restored on return.

    Returns:
        The process exit code, 0 once the replay ends.
    """
    # tasks from installed downstream projects, including for the script and ``isaaclab teleop``
    load_external_tasks()
    original_argv = sys.argv
    try:
        _parse_args(argv)
        main()
    finally:
        sys.argv = original_argv
    return 0
