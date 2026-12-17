# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Replay recorded demonstrations in Isaac Lab environments."""

import argparse
import contextlib
import importlib.util
import logging
import os
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks
from isaaclab.envs.utils._manual_success import _prepare_success_term
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler
from isaaclab.utils.string import string_to_callable

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

logger = logging.getLogger(__name__)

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
        help=(
            "Validate if the states, if available, match between loaded from datasets and replayed. Only valid if"
            " --num_envs is 1."
        ),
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
is_paused = False


def play_cb():
    global is_paused
    is_paused = False


def pause_cb():
    global is_paused
    is_paused = True


def compare_states(state_from_dataset, runtime_state, runtime_env_index) -> (bool, str):
    """Compare states from dataset and runtime.

    Args:
        state_from_dataset: State from dataset.
        runtime_state: State from runtime.
        runtime_env_index: Index of the environment in the runtime states to be compared.

    Returns:
        bool: True if states match, False otherwise.
        str: Log message if states don't match.
    """
    states_matched = True
    output_log = ""
    for asset_type in ["articulation", "rigid_object"]:
        for asset_name in runtime_state[asset_type].keys():
            for state_name in runtime_state[asset_type][asset_name].keys():
                runtime_asset_state = runtime_state[asset_type][asset_name][state_name][runtime_env_index]
                dataset_asset_state = state_from_dataset[asset_type][asset_name][state_name]
                if len(dataset_asset_state.shape) == len(runtime_asset_state.shape) + 1:
                    # Episode states keep their batch dimension (one row per recorded step).
                    dataset_asset_state = dataset_asset_state[0]
                if len(dataset_asset_state) != len(runtime_asset_state):
                    raise ValueError(f"State shape of {state_name} for asset {asset_name} don't match")
                for i in range(len(dataset_asset_state)):
                    if abs(dataset_asset_state[i] - runtime_asset_state[i]) > 0.01:
                        states_matched = False
                        output_log += f'\tState ["{asset_type}"]["{asset_name}"]["{state_name}"][{i}] don\'t match\r\n'
                        output_log += f"\t  Dataset:\t{dataset_asset_state[i]}\r\n"
                        output_log += f"\t  Runtime: \t{runtime_asset_state[i]}\r\n"
    return states_matched, output_log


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
    current_episode_indices: list[int | None] = [None] * num_envs
    failed_demo_ids: list[int] = []

    with contextlib.suppress(KeyboardInterrupt) and torch.inference_mode():
        while env.sim.is_running():
            env_episode_data_map = {index: EpisodeData() for index in range(num_envs)}
            first_loop = True
            has_next_action = True
            episode_ended = [False] * num_envs
            while has_next_action:
                # initialize actions with idle action so those without next action will not move
                actions = idle_action.clone()
                has_next_action = False
                for env_id in range(num_envs):
                    env_next_action = env_episode_data_map[env_id].get_next_action()
                    if env_next_action is None:
                        # check if the episode is successful after the whole episode_data is
                        if (
                            (success_term is not None)
                            and (current_episode_indices[env_id]) is not None
                            and (not episode_ended[env_id])
                        ):
                            if bool(success_term.func(env, **success_term.params)[env_id]):
                                recorded_episode_count += 1
                                plural_trailing_s = "s" if recorded_episode_count > 1 else ""

                                print(
                                    f"Successfully replayed {recorded_episode_count} episode{plural_trailing_s} out"
                                    f" of {replayed_episode_count} demos."
                                )
                            else:
                                # if not successful, add to failed demo IDs list
                                cid = current_episode_indices[env_id]
                                if cid is not None and cid not in failed_demo_ids:
                                    failed_demo_ids.append(cid)

                            episode_ended[env_id] = True

                        next_episode_index = None
                        while episode_indices_to_replay:
                            next_episode_index = episode_indices_to_replay.pop(0)

                            if next_episode_index < episode_count:
                                episode_ended[env_id] = False
                                break
                            next_episode_index = None

                        if next_episode_index is not None:
                            replayed_episode_count += 1
                            current_episode_indices[env_id] = next_episode_index
                            print(f"{replayed_episode_count:4}: Loading #{next_episode_index} episode to env_{env_id}")
                            episode_data = dataset_file_handler.load_episode(
                                episode_names[next_episode_index], env.device
                            )
                            env_episode_data_map[env_id] = episode_data
                            # Set initial state for the new episode
                            initial_state = episode_data.get_initial_state()
                            if reset_sim_buffer_each_episode:
                                env.sim.reset()
                            env.reset_to(initial_state, torch.tensor([env_id], device=env.device), is_relative=True)
                            # Get the first action for the new episode
                            env_next_action = env_episode_data_map[env_id].get_next_action()
                            has_next_action = True
                        else:
                            continue
                    else:
                        has_next_action = True
                    actions[env_id] = env_next_action
                if not has_next_action:
                    # Stop before stepping once every environment has exhausted its recorded actions.
                    break
                if first_loop:
                    first_loop = False
                else:
                    while is_paused:
                        env.sim.render()
                        continue
                env.step(actions)

                if state_validation_enabled:
                    state_from_dataset = env_episode_data_map[0].get_next_state()
                    if state_from_dataset is not None:
                        print(
                            f"Validating states at action-index: {env_episode_data_map[0].next_state_index - 1:4}",
                            end="",
                        )
                        current_runtime_state = env.scene.get_state(is_relative=True)
                        states_matched, comparison_log = compare_states(state_from_dataset, current_runtime_state, 0)
                        if states_matched:
                            print("\t- matched.")
                        else:
                            print("\t- mismatched.")
                            print(comparison_log)
            break

    return replayed_episode_count, recorded_episode_count, failed_demo_ids


def main():
    """Replay episodes loaded from a file."""
    global is_paused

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

    if env_name not in gym.registry and importlib.util.find_spec("isaaclab_mimic") is not None:
        if env_name == "Isaac-G1-SteeringWheel-Locomanipulation":
            importlib.import_module("isaaclab_mimic.locomanipulation_sdg.envs")
        elif gym.envs.registration.parse_env_id(env_name)[1].endswith(("-Mimic", "-Skillgen")):
            importlib.import_module("isaaclab_mimic.envs")

    env_cfg, _ = resolve_task_config(env_name, "")
    env_cfg.scene.num_envs = num_envs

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

    with launch_simulation(env_cfg, args_cli):
        replay_dataset(env_cfg, dataset_file_handler, episode_count, episode_indices_to_replay, success_term)


def replay_dataset(
    env_cfg,
    dataset_file_handler: HDF5DatasetFileHandler,
    episode_count: int,
    episode_indices_to_replay: list[int],
    success_term,
):
    """Create the environment and replay the selected episodes of the dataset."""
    from isaaclab.visualizers import add_key_callbacks

    num_envs = args_cli.num_envs

    # create environment from loaded config
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    # Determine if state validation should be conducted
    state_validation_enabled = False
    if args_cli.validate_states and num_envs == 1:
        state_validation_enabled = True
    elif args_cli.validate_states and num_envs > 1:
        logger.warning("State validation is only supported with a single environment. Skipping state validation.")

    # Get idle action (idle actions are applied to envs without next action)
    if hasattr(env_cfg, "idle_action"):
        idle_action = torch.tensor(env_cfg.idle_action, device=env.unwrapped.device).repeat(num_envs, 1)
    else:
        idle_action = torch.zeros(env.action_space.shape)

    # reset before starting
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

    # Close environment after replay in complete
    plural_trailing_s = "s" if replayed_episode_count > 1 else ""
    print(f"Finished replaying {replayed_episode_count} episode{plural_trailing_s}.")

    # Print success statistics only if validation was enabled
    if success_term is not None:
        print(f"Successfully replayed: {recorded_episode_count}/{replayed_episode_count}")

        # Print failed demo IDs if any
        if failed_demo_ids:
            print(f"\nFailed demo IDs ({len(failed_demo_ids)} total):")
            print(f"  {sorted(failed_demo_ids)}")

    env.close()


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
