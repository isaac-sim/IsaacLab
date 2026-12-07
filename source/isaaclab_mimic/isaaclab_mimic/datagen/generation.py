# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import sys
import traceback
from typing import Any

import torch

from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLMimicEnv
from isaaclab.envs.mdp.recorders import record_initial_state, record_post_step, record_pre_step
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils.datasets import DatasetExportMode, EpisodeRecorder, EpisodeRecorderCfg

from isaaclab_mimic.datagen.data_generator import DataGenerator
from isaaclab_mimic.datagen.datagen_info_pool import DataGenInfoPool

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

# global variable to keep track of the data generation statistics
num_success = 0
num_failures = 0
num_attempts = 0


def generation_step(env: ManagerBasedRLEnv, action: torch.Tensor) -> tuple:
    """Advance a demonstration; generation and annotation loops own capture and reset."""
    env.step_physics(action)
    env.episode_length_buf += 1
    env.common_step_counter += 1
    env.reset_buf = env.termination_manager.compute()
    env.reset_terminated = env.termination_manager.terminated
    env.reset_time_outs = env.termination_manager.time_outs
    env.reward_buf = env.reward_manager.compute(dt=env.step_dt)
    env.command_manager.compute(dt=env.step_dt)
    if "interval" in env.event_manager.active_terms:
        env.event_manager.apply(mode="interval", dt=env.step_dt)
    for recorder in env.video_recorders:
        recorder.step()
    env.obs_buf = env.observation_manager.compute(update_history=True)
    return env.obs_buf, env.reward_buf, env.reset_terminated, env.reset_time_outs, env.extras


def get_datagen_info(env: ManagerBasedRLMimicEnv, action: torch.Tensor) -> dict:
    """Read the pre-action poses and targets used to annotate Mimic demonstrations.

    Args:
        env: Mimic environment before applying the requested action.
        action: Batched actions with shape (num_envs, action_dim).

    Returns:
        Object poses, end-effector poses, and requested target poses.
    """
    return {
        "object_pose": env.get_object_poses(),
        "eef_pose": {name: env.get_robot_eef_pose(eef_name=name) for name in env.cfg.subtask_configs},
        "target_eef_pose": env.action_to_target_eef_pose(action),
    }


async def run_data_generator(
    env: ManagerBasedRLMimicEnv,
    env_id: int,
    env_reset_queue: asyncio.Queue,
    env_action_queue: asyncio.Queue,
    data_generator: DataGenerator,
    success_term: TerminationTermCfg,
    pause_subtask: bool = False,
    motion_planner: Any = None,
):
    """Run mimic data generation from the given data generator in the specified environment index.

    Args:
        env: The environment to run the data generator on.
        env_id: The environment index to run the data generation on.
        env_reset_queue: The asyncio queue to send environment (for this particular env_id) reset requests to.
        env_action_queue: The asyncio queue to send actions to for executing actions.
        data_generator: The data generator instance to use.
        success_term: The success termination term to use.
        pause_subtask: Whether to pause the subtask during generation.
        motion_planner: The motion planner to use.
    """
    global num_success, num_failures, num_attempts
    while True:
        try:
            results = await data_generator.generate(
                env_id=env_id,
                success_term=success_term,
                env_reset_queue=env_reset_queue,
                env_action_queue=env_action_queue,
                pause_subtask=pause_subtask,
                motion_planner=motion_planner,
            )
        except Exception as e:
            sys.stderr.write(traceback.format_exc())
            sys.stderr.flush()
            raise e

        if bool(results["success"]):
            num_success += 1
        else:
            num_failures += 1
        num_attempts += 1


def env_loop(
    env: ManagerBasedRLMimicEnv,
    env_reset_queue: asyncio.Queue,
    env_action_queue: asyncio.Queue,
    shared_datagen_info_pool: DataGenInfoPool,
    asyncio_event_loop: asyncio.AbstractEventLoop,
    data_gen_tasks: asyncio.Future | None = None,
    *,
    recorder: EpisodeRecorder,
):
    """Main asyncio loop for the environment.

    Args:
        env: The environment to run the main step loop on.
        env_reset_queue: The asyncio queue to handle reset request the environment.
        env_action_queue: The asyncio queue to handle actions to for executing actions.
        shared_datagen_info_pool: The shared datagen info pool that stores source demo info.
        asyncio_event_loop: The main asyncio event loop.
        data_gen_tasks: The gathered async data generation future. When provided, the loop
            will exit early if all tasks finish unexpectedly (e.g. due to an unhandled exception).
        recorder: Episode storage owned by this generation workflow.
    """
    global num_success, num_failures, num_attempts
    env_id_tensor = torch.tensor([0], dtype=torch.int64, device=env.device)
    prev_num_attempts = 0
    # simulate environment -- run everything in inference mode
    with contextlib.suppress(KeyboardInterrupt) and torch.inference_mode():
        while True:
            # check if any environment needs to be reset while waiting for actions
            while env_action_queue.qsize() != env.num_envs:
                asyncio_event_loop.run_until_complete(asyncio.sleep(0))
                if data_gen_tasks is not None and data_gen_tasks.done():
                    exc = data_gen_tasks.exception()
                    if exc is not None:
                        raise exc
                    return
                while not env_reset_queue.empty():
                    env_id_tensor[0] = env_reset_queue.get_nowait()
                    env.reset(env_ids=env_id_tensor)
                    record_initial_state(recorder, env, env_id_tensor)
                    env_reset_queue.task_done()

            actions = torch.zeros(env.action_space.shape, device=env.device)
            get_tasks = [env_action_queue.get() for _ in range(env.num_envs)]
            results = asyncio_event_loop.run_until_complete(asyncio.gather(*get_tasks))
            for env_id, action in results:
                actions[env_id] = action

            # perform action on environment
            record_pre_step(recorder, env, actions)
            env.step(actions)
            record_post_step(recorder, env)
            if env.sim.consume_reset_request():
                recorder.export_episodes()
                env.reset()
                record_initial_state(recorder, env)

            # mark done so the data generators can continue with the step results
            for i in range(env.num_envs):
                env_action_queue.task_done()

            if prev_num_attempts != num_attempts:
                prev_num_attempts = num_attempts
                generated_sucess_rate = 100 * num_success / num_attempts if num_attempts > 0 else 0.0
                print("")
                print("*" * 50, "\033[K")
                print(
                    f"{num_success}/{num_attempts} ({generated_sucess_rate:.1f}%) successful demos generated by"
                    " mimic\033[K"
                )
                print("*" * 50, "\033[K")

                # termination condition is on enough successes if @guarantee_success or enough attempts otherwise
                generation_guarantee = env.cfg.datagen_config.generation_guarantee
                generation_num_trials = env.cfg.datagen_config.generation_num_trials
                check_val = num_success if generation_guarantee else num_attempts
                if check_val >= generation_num_trials:
                    print(f"Reached {generation_num_trials} successes/attempts. Exiting.")
                    break

                # with the success guarantee on, nothing else bounds the run: a task that rarely
                # succeeds retries forever. max_num_failures is the opt-in bound on that. Without the
                # guarantee the check above already stops on generation_num_trials attempts, so the
                # cap has nothing to add and must not cut a fixed-attempt run short.
                max_num_failures = env.cfg.datagen_config.max_num_failures
                if generation_guarantee and max_num_failures is not None and num_failures >= max_num_failures:
                    print(
                        f"Reached {num_failures} failures (max_num_failures={max_num_failures}) after"
                        f" {num_success}/{generation_num_trials} successes. Exiting."
                    )
                    break

            # check that simulation is stopped or not
            if env.sim.is_stopped():
                break

    # Do not close env here: async data generator tasks may still be running.
    # Caller must close env after cancelling and awaiting those tasks.


def setup_env_config(
    env_name: str,
    output_dir: str,
    output_file_name: str,
    num_envs: int,
    device: str,
    generation_num_trials: int | None = None,
    recorder_cfg: EpisodeRecorderCfg | None = None,
    dataset_compression: bool = True,
    env_cfg: Any | None = None,
) -> tuple[Any, Any, EpisodeRecorderCfg]:
    """Configure the environment for data generation.

    Args:
        env_name: Name of the environment
        output_dir: Directory to save output
        output_file_name: Name of output file
        num_envs: Number of environments to run
        device: Device to run on
        generation_num_trials: Optional override for number of trials
        recorder_cfg: Dataset output settings. Overrides the environment's Mimic output settings.
        dataset_compression: Whether to enable dataset compression
        env_cfg: Environment configuration to configure in place, e.g. the one passed to
            :func:`~isaaclab.app.launch_simulation`. Parsed from *env_name* when None.

    Returns:
        tuple containing:
            - env_cfg: The environment configuration
            - success_term: The success termination condition
            - recorder_cfg: Dataset output settings owned by the generation workflow.

    Raises:
        NotImplementedError: If no success termination term found
    """
    if env_cfg is None:
        env_cfg = parse_env_cfg(env_name, device=device, num_envs=num_envs)

    if generation_num_trials is not None:
        env_cfg.datagen_config.generation_num_trials = generation_num_trials

    env_cfg.env_name = env_name

    # Extract success checking function
    success_term = None
    if hasattr(env_cfg.terminations, "success"):
        success_term = env_cfg.terminations.success
        env_cfg.terminations.success = None
    else:
        raise NotImplementedError("No success termination term was found in the environment.")

    # Configure for data generation
    env_cfg.terminations = None
    env_cfg.step_fn = generation_step
    env_cfg.observations.policy.concatenate_terms = False

    # Setup recorders
    if recorder_cfg is None:
        recorder_cfg = env_cfg.mimic_recorder_config
    recorder_cfg = recorder_cfg if recorder_cfg is not None else EpisodeRecorderCfg()
    recorder_cfg.dataset_export_dir_path = output_dir
    recorder_cfg.dataset_filename = output_file_name

    recorder_cfg.dataset_compression = dataset_compression

    if env_cfg.datagen_config.generation_keep_failed:
        recorder_cfg.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_FAILED_IN_SEPARATE_FILES
    else:
        recorder_cfg.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY

    return env_cfg, success_term, recorder_cfg


def setup_async_generation(
    env: Any,
    num_envs: int,
    input_file: str,
    success_term: Any,
    pause_subtask: bool = False,
    motion_planners: Any = None,
    *,
    recorder: EpisodeRecorder,
) -> dict[str, Any]:
    """Setup async data generation tasks.

    Args:
        recorder: Episode storage owned by the calling workflow.
        env: The environment instance
        num_envs: Number of environments to run
        input_file: Path to input dataset file
        success_term: Success termination condition
        pause_subtask: Whether to pause after subtasks
        motion_planners: Motion planner instances for all environments

    Returns:
        Dictionary with the data generation asyncio tasks (``"tasks"``), the event loop (``"event_loop"``),
        the reset and action queues (``"reset_queue"``, ``"action_queue"``) and the shared datagen info pool
        (``"info_pool"``).
    """
    asyncio_event_loop = asyncio.get_event_loop()
    env_reset_queue = asyncio.Queue()
    env_action_queue = asyncio.Queue()
    shared_datagen_info_pool = DataGenInfoPool(env, env.cfg, env.device)
    shared_datagen_info_pool.load_from_dataset_file(input_file)
    print(f"Loaded {shared_datagen_info_pool.num_datagen_infos} to datagen info pool")

    # Create and schedule data generator tasks
    data_generator = DataGenerator(env=env, recorder=recorder, src_demo_datagen_info_pool=shared_datagen_info_pool)
    data_generator_asyncio_tasks = []
    for i in range(num_envs):
        env_motion_planner = motion_planners[i] if motion_planners else None
        task = asyncio_event_loop.create_task(
            run_data_generator(
                env,
                i,
                env_reset_queue,
                env_action_queue,
                data_generator,
                success_term,
                pause_subtask=pause_subtask,
                motion_planner=env_motion_planner,
            )
        )
        data_generator_asyncio_tasks.append(task)

    return {
        "tasks": data_generator_asyncio_tasks,
        "event_loop": asyncio_event_loop,
        "reset_queue": env_reset_queue,
        "action_queue": env_action_queue,
        "info_pool": shared_datagen_info_pool,
    }
