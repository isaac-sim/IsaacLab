# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(cfg=NewtonCfg())

import gymnasium as gym
import pytest
import torch

import isaaclab.sim as sim_utils

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

pytestmark = [pytest.mark.isaacsim_ci, pytest.mark.kitless]


def test_newton_cartpole_env_determinism():
    """Check deterministic stepping for a Newton environment."""
    # One small CUDA-only case at a quarter of the default steps bounds Newton kernel compilation and test runtime.
    _test_environment_determinism(
        "Isaac-Cartpole",
        "cuda",
        num_steps=25,
        physics_preset_name="newton_mjwarp",
        deterministic_mode="run_to_run",
    )


def test_newton_cartpole_camera_env_determinism():
    """Check deterministic stepping for the camera env behind ``--deterministic``.

    Goes through :attr:`~isaaclab.physics.PhysicsCfg.deterministic`, the request that flag sets, so
    this covers Newton's translation of it as well as the resulting stepping. ``Isaac-Cartpole-Camera``
    is the task the flag was reported broken on, and it exercises the renderer feeding observations.
    """
    _test_environment_determinism(
        "Isaac-Cartpole-Camera",
        "cuda",
        num_steps=25,
        physics_preset_name="newton_mjwarp",
        renderer_preset_name="newton_warp",
        deterministic=True,
    )


def _test_environment_determinism(
    task_name: str,
    device: str,
    *,
    num_steps: int = 100,
    physics_preset_name: str | None = None,
    renderer_preset_name: str | None = None,
    deterministic_mode: str | None = None,
    deterministic: bool = False,
):
    """Check deterministic environment creation."""
    num_envs = 2
    obs_1, rew_1 = _obtain_transition_tuples(
        task_name,
        num_envs,
        device,
        num_steps,
        physics_preset_name=physics_preset_name,
        renderer_preset_name=renderer_preset_name,
        deterministic_mode=deterministic_mode,
        deterministic=deterministic,
    )
    obs_2, rew_2 = _obtain_transition_tuples(
        task_name,
        num_envs,
        device,
        num_steps,
        physics_preset_name=physics_preset_name,
        renderer_preset_name=renderer_preset_name,
        deterministic_mode=deterministic_mode,
        deterministic=deterministic,
    )

    torch.testing.assert_close(rew_1, rew_2)
    for key in obs_1.keys():
        torch.testing.assert_close(obs_1[key], obs_2[key])


def _obtain_transition_tuples(
    task_name: str,
    num_envs: int,
    device: str,
    num_steps: int,
    *,
    physics_preset_name: str | None = None,
    renderer_preset_name: str | None = None,
    deterministic_mode: str | None = None,
    deterministic: bool = False,
) -> tuple[dict, torch.Tensor]:
    """Run random actions and obtain transition tuples after fixed number of steps."""
    sim_utils.create_new_stage()
    try:
        if physics_preset_name is None:
            env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs)
        else:
            env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")
            presets = tuple(name for name in (physics_preset_name, renderer_preset_name) if name is not None)
            env_cfg = resolve_presets(env_cfg, selected=presets)
            env_cfg.sim.device = device
            env_cfg.scene.num_envs = num_envs
        if deterministic_mode is not None:
            assert isinstance(env_cfg.sim.physics, NewtonCfg)
            env_cfg.sim.physics.deterministic_mode = deterministic_mode
            if isinstance(env_cfg.sim.physics.solver_cfg, MJWarpSolverCfg):
                # MJWarp's internal tactile sensor kernel mixes atomic reduction families, which Warp's
                # deterministic code generation does not support. Isaac Lab sensors do not use this data.
                env_cfg.sim.physics.solver_cfg.disable_sensors = True
        if deterministic:
            # The backend-agnostic request; NewtonManager derives the mode and the MJWarp prerequisite.
            env_cfg.sim.physics.deterministic = True
        env_cfg.seed = 42
        env = gym.make(task_name, cfg=env_cfg)
    except Exception as e:
        if "env" in locals() and hasattr(env, "_is_closed"):
            env.close()
        else:
            if hasattr(e, "obj") and hasattr(e.obj, "_is_closed"):
                e.obj.close()
        pytest.fail(f"Failed to set-up the environment for task {task_name}. Error: {e}")

    env.unwrapped.sim._app_control_on_stop_handle = None  # type: ignore

    obs, _ = env.reset()
    with torch.inference_mode():
        for _ in range(num_steps):
            actions = 2 * torch.rand(env.action_space.shape, device=env.unwrapped.device) - 1
            obs, rewards = env.step(actions)[:2]

    env.close()

    return obs, rewards
