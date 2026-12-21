# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runner construction shared by RSL-RL entrypoints and benchmarks."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

from isaaclab.utils import to_dict

from ...rsl_rl import RslRlSuperMimicRunnerCfg
from ...rsl_rl.vecenv_wrapper import RslRlShacVecEnvWrapper, RslRlVecEnvWrapper

if TYPE_CHECKING:
    from rsl_rl.runners import OnPolicyRunner

    from ...rsl_rl import RslRlBaseRunnerCfg


@runtime_checkable
class CheckpointedEnv(Protocol):
    """An environment whose training progress, such as its curricula's, checkpoints keep, as
    :class:`~isaaclab_experimental.envs.MDP2RLEnv` does."""

    def checkpoint(self) -> dict[str, torch.Tensor]: ...

    def restore(self, saved: dict[str, torch.Tensor]) -> None: ...


@runtime_checkable
class LoggedEnv(Protocol):
    """An environment whose logs a logger reads once per iteration, as :class:`~isaaclab_experimental.envs.MDP2RLEnv`
    does: the means of its ``extras["log"]`` over the iteration's steps, and the images that are due."""

    def read_logs(self) -> dict[str, torch.Tensor]: ...

    def read_images(self) -> dict[str, torch.Tensor]: ...


def _log_env(runner: OnPolicyRunner, it: int, loss_dict: dict, stats_dict: dict) -> None:
    """Replace the step logs that the runner's logger kept by their means over the iteration, and add the images."""
    env = runner.env.unwrapped
    logs = env.read_logs()
    if runner.logger.writer is not None:
        runner.logger.ep_extras[:] = [logs]
        runner.logger.images.update(env.read_images())


class _EnvStateRunner:
    """Runner mixin that keeps the environment's training progress in its checkpoints, as ``infos["env_state"]``."""

    def save(self, path: str, infos: dict | None = None) -> None:
        super().save(path, {**(infos or {}), "env_state": self.env.unwrapped.checkpoint()})

    def load(self, path: str, *args: Any, **kwargs: Any) -> dict | None:
        infos = super().load(path, *args, **kwargs)
        if infos and "env_state" in infos:
            self.env.unwrapped.restore(infos["env_state"])
        return infos


def configure_rsl_rl_env_cfg(env_cfg: Any, agent_cfg: RslRlBaseRunnerCfg, *, inference: bool = False) -> None:
    """Enable terminal observations requested by the agent before creating the environment.

    Args:
        env_cfg: Environment configuration to update in place.
        agent_cfg: Runner configuration that may require pre-reset observations.
    """
    if agent_cfg.compute_final_obs:
        env_cfg.compute_final_obs = True
    # PPO and distillation copy the observations they keep before the next step overwrites the env's buffers.
    if agent_cfg.algorithm.class_name in ("PPO", "Distillation") and hasattr(env_cfg, "copy_observations"):
        env_cfg.copy_observations = False

    if isinstance(agent_cfg, RslRlSuperMimicRunnerCfg):
        agent_cfg.algorithm.task_cfg.configure_env(env_cfg, agent_cfg, inference=inference)
        for term in agent_cfg.separate_goal_terms:
            setattr(env_cfg.observations.policy, term, None)
        if "history" in agent_cfg.obs_groups["actor"]:
            env_cfg.observations.policy.history_length = agent_cfg.algorithm.history_length
            env_cfg.observations.policy.flatten_history_dim = False


def wrap_rsl_rl_env(env: Any, agent_cfg: RslRlBaseRunnerCfg) -> RslRlVecEnvWrapper:
    """Adapt the simulator observations and actions to the configured runner."""
    if isinstance(agent_cfg, RslRlSuperMimicRunnerCfg):
        return RslRlShacVecEnvWrapper(
            env, agent_cfg.clip_actions, use_reference_action=agent_cfg.algorithm.use_reference_action
        )
    return RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)


def create_rsl_rl_runner(
    env: Any, agent_cfg: RslRlBaseRunnerCfg, log_dir: str | None = None, *, inference: bool = False
) -> OnPolicyRunner:
    """Construct the configured runner using native RSL-RL callable resolution.

    A cosine learning-rate schedule without ``num_schedule_updates`` spans this run's
    ``max_iterations`` times ``num_updates`` critic updates. For training, the checkpoints of a
    :class:`CheckpointedEnv` keep its training progress, which loading one restores, and the logger
    reads the logs and images of a :class:`LoggedEnv` once per iteration.

    Args:
        env: Wrapped RSL-RL vector environment.
        agent_cfg: Runner configuration whose ``class_name`` selects the runner.
        log_dir: Directory for logs and checkpoints, or None to disable logging.
        inference: Whether the runner only loads and runs a policy, which disables CUDA graph capture.

    Returns:
        The constructed runner.
    """
    from rsl_rl.utils import resolve_callable

    from ...rsl_rl import compile_symmetry

    cfg = to_dict(agent_cfg)
    alg_cfg = cfg["algorithm"]
    # An algorithm configuration declares symmetry_cfg when its algorithm takes one. Training calls the augmentation
    # function even with both symmetry losses off, to log the mirror loss; a loaded policy never does.
    if alg_cfg.get("symmetry_cfg") is not None:
        symmetry = agent_cfg.algorithm.symmetry_cfg
        symmetry.validate()
        if inference:
            alg_cfg["symmetry_cfg"] = None
        else:
            alg_cfg["symmetry_cfg"] = {
                "use_data_augmentation": symmetry.use_data_augmentation,
                "use_mirror_loss": symmetry.use_mirror_loss,
                "mirror_loss_coeff": symmetry.mirror_loss_coeff,
                "data_augmentation_func": symmetry.data_augmentation_func
                or compile_symmetry(symmetry, env, agent_cfg.device),
            }
    if inference and "use_cuda_graph" in alg_cfg:
        alg_cfg["use_cuda_graph"] = False
    # RSL-RL captures the PPO update only on a single GPU.
    if alg_cfg.get("class_name") == "PPO" and int(os.getenv("WORLD_SIZE", "1")) > 1:
        alg_cfg["use_cuda_graph"] = False
    if alg_cfg.get("learning_rate_schedule") == "cosine" and alg_cfg.get("num_schedule_updates") is None:
        alg_cfg["num_schedule_updates"] = cfg["max_iterations"] * alg_cfg["num_updates"]
    runner_class = resolve_callable(agent_cfg.class_name)
    if not inference and isinstance(env.unwrapped, CheckpointedEnv):
        runner_class = type(runner_class.__name__, (_EnvStateRunner, runner_class), {})
    runner = runner_class(env, cfg, log_dir=log_dir, device=agent_cfg.device)
    if not inference and isinstance(env.unwrapped, LoggedEnv):
        runner.iteration_callbacks.append(_log_env)
    return runner


def rsl_rl_load_cfg(runner: OnPolicyRunner, resume_optimizer_state: bool) -> dict | None:
    """Return the checkpoint selection for continued training.

    Args:
        runner: Runner whose algorithm defines the default checkpoint selection.
        resume_optimizer_state: Whether to restore the checkpoint's policy optimizer state and learning rate.

    Returns:
        Native RSL-RL load selection, or None for its ordinary checkpoint behavior.
    """
    if resume_optimizer_state:
        return None
    return {**runner.alg.get_default_load_cfg(), "optimizer": False}
