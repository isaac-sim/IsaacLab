# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared test utilities for Isaac Lab environments."""

import os
from collections.abc import Collection

import gymnasium as gym
import pytest
import torch

import isaaclab.sim as sim_utils
from isaaclab.app import validate_launch
from isaaclab.app.settings_manager import get_settings_manager
from isaaclab.envs.mdp.actions.actions_cfg import OperationalSpaceControllerActionCfg
from isaaclab.envs.utils.spaces import sample_space
from isaaclab.physics import PhysicsCfg
from isaaclab.sim import SimulationContext

from isaaclab_tasks.utils.hydra import collect_presets, resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

# Native crashes cannot be contained by xfail because the process exits before pytest records an
# outcome, so these tasks are skipped in every environment smoke suite.
SKIP_TASKS: dict[str, str] = {
    "Isaac-Lift-Soft-Franka": "Temporarily skipped because the soft-lift environment can crash the test process.",
    "Isaac-Lift-Soft-Franka-Camera": (
        "Temporarily skipped because the soft-lift camera environment can crash the test process."
    ),
}

SINGLE_ENVIRONMENT_TASKS = (
    "Isaac-Cartpole",
    "Isaac-Reach-Franka",
    "Isaac-Reorient-Cube-Shadow",
    "Isaac-Velocity-Rough-AnymalD",
)


def _task_tier(task_spec) -> str | None:
    """Return ``"core"`` or ``"contrib"`` based on the task's env-config entry-point module.

    Core tasks register their config under :mod:`isaaclab_tasks.core` and contributed
    tasks under :mod:`isaaclab_tasks.contrib`. Returns ``None`` if the tier cannot be
    determined from the registered entry point.
    """
    entry = task_spec.kwargs.get("env_cfg_entry_point")
    if isinstance(entry, str):
        module = entry.split(":")[0]
        if module.startswith("isaaclab_tasks.core"):
            return "core"
        if module.startswith("isaaclab_tasks.contrib"):
            return "contrib"
    return None


def setup_environment(
    multi_agent: bool | None = None,
    physics_preset_name: str | None = None,
    tier: str | None = None,
    exclude_task_names: Collection[str] = (),
) -> list[str]:
    """
    Acquire all registered Isaac environment task IDs with optional filters.

    Args:
        multi_agent:
            - True: include only multi-agent environments
            - False: include only single-agent environments
            - None: include all environments regardless of agent type
        physics_preset_name: Include only environments that explicitly provide this physics preset.
        tier:
            - "core": include only core environments (registered under ``isaaclab_tasks.core``).
            - "contrib": include only contributed environments (registered under ``isaaclab_tasks.contrib``).
            - None: include all environments regardless of tier.
        exclude_task_names: Registered task IDs to omit from the result.

    Returns:
        A sorted list of task IDs matching the selected filters.
    """
    # disable interactive mode for wandb for automate environments
    os.environ["WANDB_DISABLED"] = "true"

    # acquire all Isaac environment names
    registered_tasks = []
    for task_spec in gym.registry.values():
        # only consider Isaac environments
        if "Isaac" not in task_spec.id:
            continue

        # apply core/contrib tier filter
        if tier is not None and _task_tier(task_spec) != tier:
            continue

        if task_spec.id in exclude_task_names:
            continue

        # apply multi agent filter
        if multi_agent is not None:
            # parse config
            env_cfg = parse_env_cfg(task_spec.id)
            if (multi_agent is True and not hasattr(env_cfg, "possible_agents")) or (
                multi_agent is False and hasattr(env_cfg, "possible_agents")
            ):
                continue
        # if None: no filter

        if physics_preset_name is not None:
            raw_cfg = load_cfg_from_registry(task_spec.id, "env_cfg_entry_point")
            physics_preset_groups = collect_presets(raw_cfg).values()
            if not any(
                physics_preset_name in preset_group and isinstance(preset_group[physics_preset_name], PhysicsCfg)
                for preset_group in physics_preset_groups
            ):
                continue

        registered_tasks.append(task_spec.id)

    # sort environments alphabetically
    registered_tasks.sort()

    # this flag is necessary to prevent a bug where the simulation gets stuck randomly when running many environments
    get_settings_manager().set("/physics/cooking/ujitsoCollisionCooking", False)

    print(">>> All registered environments:", registered_tasks)

    return [
        pytest.param(task_id, marks=pytest.mark.skip(reason=SKIP_TASKS[task_id])) if task_id in SKIP_TASKS else task_id
        for task_id in registered_tasks
    ]


def variant_family(task_name: str) -> tuple[str, str]:
    """Return the task package and robot directory an environment's configuration is defined in.

    Tasks keep per-robot configurations under ``<task package>/config/<robot>/``; a task without that layout is
    its own robot. Nested robot directories, such as OpenArm's unimanual and bimanual configurations, are kept.
    """
    entry_point = gym.spec(task_name).kwargs["env_cfg_entry_point"]
    module = entry_point.partition(":")[0] if isinstance(entry_point, str) else entry_point.__module__
    parts = module.split(".")
    if "config" not in parts[:-1]:
        return ".".join(parts[:-1]), ""
    config_index = parts.index("config")
    return ".".join(parts[:config_index]), ".".join(parts[config_index + 1 : -1])


def split_family_sample(task_params: list, distinct_env_classes: bool = False) -> list:
    """Mark all but one task per variant family as nightly.

    The merge tier steps one task per task package and robot directory: the shortest task ID, preferring rows
    that are not skipped and rough-terrain variants, which also exercise the height scanner. The shortest
    ``-Direct`` and ``-Camera`` tasks are added so both code paths stay covered. Every other task runs nightly.

    Args:
        task_params: Task IDs or ``pytest.param`` rows to split.
        distinct_env_classes: Also split families by the registered environment class, so every Direct
            environment implementation (own observations, rewards and resets) is stepped once before merge
            even when it shares a configuration directory with a manager-based sibling.
    """

    def task_id(param) -> str:
        return getattr(param, "values", (param,))[0]

    def sort_key(param) -> tuple:
        name = task_id(param)
        return (bool(getattr(param, "marks", ())), "-Rough-" not in name, len(name), name)

    families: dict[tuple[str, ...], list] = {}
    for param in task_params:
        key = variant_family(task_id(param))
        if distinct_env_classes:
            key = (*key, str(gym.spec(task_id(param)).entry_point))
        families.setdefault(key, []).append(param)
    sample = {task_id(min(params, key=sort_key)) for params in families.values()}
    for tag in ("-Direct", "-Camera"):
        tagged = [param for param in task_params if tag in task_id(param)]
        if tagged and not any(tag in name for name in sample):
            sample.add(task_id(min(tagged, key=sort_key)))

    result = []
    for param in task_params:
        if task_id(param) in sample:
            result.append(param)
        else:
            marks = (*getattr(param, "marks", ()), pytest.mark.nightly)
            result.append(pytest.param(task_id(param), marks=marks, id=task_id(param)))
    return result


def _fire_all_interval_events_once(env) -> None:
    """Force every interval-mode event term to fire once.

    Invokes :meth:`~isaaclab.managers.EventManager.apply` with ``mode="interval"``
    and a ``dt`` larger than any plausible ``interval_range_s`` upper bound, so the
    trigger condition trips for every term in a single call. The manager re-samples
    ``time_left`` from each term's original ``interval_range_s`` after firing, so
    subsequent ``env.step()`` calls observe original interval timing.

    No-op for envs without an :class:`~isaaclab.managers.EventManager` or
    without any ``interval``-mode terms.

    Args:
        env: A constructed env instance.
    """
    event_manager = getattr(env.unwrapped, "event_manager", None)
    if event_manager is None:
        return
    if "interval" not in event_manager.available_modes:
        return
    # Pass a very large dt for (time_left -= dt) to be less than 1e-6
    event_manager.apply("interval", dt=1e9)


def _configure_osc_smoke_actions(env, actions: torch.Tensor) -> None:
    """Replace absolute OSC targets with matching task commands.

    Random samples from an unbounded action space are not valid absolute poses: their
    quaternions are not normalized and their positions may be unreachable. When an
    operational-space action term has a unique pose command for the same asset and
    body, this helper tracks that command with the controller's nominal gains.

    Args:
        env: A constructed manager-based environment.
        actions: The sampled actions to update in place.
    """
    action_manager = getattr(env.unwrapped, "action_manager", None)
    command_manager = getattr(env.unwrapped, "command_manager", None)
    if action_manager is None or command_manager is None:
        return

    action_offset = 0
    for term_name, term_dim in zip(action_manager.active_terms, action_manager.action_term_dim):
        action_term = action_manager.get_term(term_name)
        action_cfg = action_term.cfg
        if not isinstance(action_cfg, OperationalSpaceControllerActionCfg):
            action_offset += term_dim
            continue

        controller_cfg = action_cfg.controller_cfg
        if "pose_abs" not in controller_cfg.target_types or action_cfg.task_frame_rel_path is not None:
            action_offset += term_dim
            continue

        pose_commands = []
        for command_name in command_manager.active_terms:
            command_term = command_manager.get_term(command_name)
            if (
                getattr(command_term.cfg, "asset_name", None) == action_cfg.asset_name
                and getattr(command_term.cfg, "body_name", None) == action_cfg.body_name
                and command_term.command.shape[1] == 7
            ):
                pose_commands.append(command_term.command)
        if len(pose_commands) != 1:
            action_offset += term_dim
            continue

        command_offset = 0
        for target_type in controller_cfg.target_types:
            if target_type == "pose_abs":
                pose_command = pose_commands[0]
                actions[:, action_offset + command_offset : action_offset + command_offset + 3] = (
                    pose_command[:, :3] / action_cfg.position_scale
                )
                actions[:, action_offset + command_offset + 3 : action_offset + command_offset + 7] = (
                    pose_command[:, 3:] / action_cfg.orientation_scale
                )
                command_offset += 7
            elif target_type in ("pose_rel", "wrench_abs"):
                command_offset += 6

        if controller_cfg.impedance_mode in ("variable_kp", "variable"):
            stiffness = torch.as_tensor(controller_cfg.motion_stiffness_task, device=actions.device)
            actions[:, action_offset + command_offset : action_offset + command_offset + 6] = (
                stiffness / action_cfg.stiffness_scale
            )
            command_offset += 6
        if controller_cfg.impedance_mode == "variable":
            damping_ratio = torch.as_tensor(controller_cfg.motion_damping_ratio_task, device=actions.device)
            actions[:, action_offset + command_offset : action_offset + command_offset + 6] = (
                damping_ratio / action_cfg.damping_ratio_scale
            )

        action_offset += term_dim


def _check_random_actions(
    task_name: str,
    device: str,
    num_envs: int,
    num_steps: int = 10,
    multi_agent: bool = False,
    physics_preset_name: str | None = None,
):
    """Run random actions and check environments return valid signals.

    Args:
        task_name: Name of the environment.
        device: Device to use (e.g., 'cuda').
        num_envs: Number of environments.
        num_steps: Number of simulation steps.
        multi_agent: Whether the environment is multi-agent.
        physics_preset_name: Name of the physics preset to apply (e.g., 'newton_mjwarp').
            If None, uses the environment's default physics.
    """
    sim_utils.create_new_stage()

    # reset the rtx sensors setting to False
    get_settings_manager().set("/isaaclab/render/rtx_sensors", False)
    env = None
    try:
        # Parse the requested physics preset before resolving the config. ``parse_env_cfg`` resolves every preset to
        # its default, so applying a physics override afterwards cannot replace the already-resolved configuration.
        if physics_preset_name is not None:
            env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")
            env_cfg = resolve_presets(env_cfg, selected=(physics_preset_name,))
            env_cfg.sim.device = device
            if num_envs is not None:
                env_cfg.scene.num_envs = num_envs
        else:
            env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs)
        reset_event = getattr(env_cfg.events, "reset_strategies", None)
        if reset_event is not None and "state_table_size" in reset_event.params:
            table_size = min(32, reset_event.params["state_table_size"])
            if "variant_context" in reset_event.params:
                variants = getattr(env_cfg.events, reset_event.params["variant_context"]).params["variant_names"]
                choice = reset_event.params["reset_term"].params["terms"][reset_event.params["state_tag_term"]]
                table_size = max(table_size, len(variants) * len(choice.params["terms"]))
            reset_event.params["state_table_size"] = table_size
            if task_name == "IsaacContrib-NIST-Franka":
                # Exercise every label/variant reset path; small runs have too few settled poses to screen them all.
                reset_event.params["acceptance_conditions"] = {}
        # filter based off multi agents mode and create env
        if multi_agent:
            if not hasattr(env_cfg, "possible_agents"):
                print(f"[INFO]: Skipping {task_name} as it is not a multi-agent task")
                return
        else:
            if hasattr(env_cfg, "possible_agents"):
                print(f"[INFO]: Skipping {task_name} as it is a multi-agent task")
                return

        # TODO: Selecting the MJWarp preset routes through the Newton backend, which does not yet
        # support multi-asset spawning; some combinations fail config validation here with a
        # ValueError. Consider filtering invalid combinations in setup_environment() rather than
        # forgiving them at runtime. See PR #5097 commit fb2c74a3862 for a workaround that caught
        # the error and called pytest.skip().
        # Direct construction needs the same runtime resolution as the normal launcher before scene cloning.
        validate_launch(env_cfg, {"visualizer": []})
        env = gym.make(task_name, cfg=env_cfg)

        # disable control on stop
        env.unwrapped.sim._app_control_on_stop_handle = None  # type: ignore

        # reset environment
        obs, _ = env.reset()

        _assert_valid_signals(obs)

        _fire_all_interval_events_once(env)

        # simulate environment for num_steps
        with torch.inference_mode():
            for _ in range(num_steps):
                # sample actions according to the defined space
                if multi_agent:
                    actions = {
                        agent: sample_space(
                            env.unwrapped.action_spaces[agent], device=env.unwrapped.device, batch_size=num_envs
                        )
                        for agent in env.unwrapped.possible_agents
                    }
                else:
                    actions = sample_space(
                        env.unwrapped.single_action_space, device=env.unwrapped.device, batch_size=num_envs
                    )
                    _configure_osc_smoke_actions(env, actions)
                _assert_valid_signals(*env.step(actions)[:4], multi_agent=multi_agent)

    finally:
        # Always ensure cleanup happens, regardless of success or failure
        if env is not None:
            env.close()

        # Clear the simulation context singleton (also closes the USD context stage)
        SimulationContext.clear_instance()


def _check_valid_tensor(data: torch.Tensor | dict | tuple | list, finite: bool = False) -> bool:
    """Check that data holds no NaN values, and with ``finite`` no infinite values either.

    Args:
        data: Data buffer, or a nested container of buffers.
        finite: Whether infinite values are also invalid.

    Returns:
        True if the data is valid.
    """
    if isinstance(data, torch.Tensor):
        return bool(torch.all(torch.isfinite(data))) if finite else not torch.any(torch.isnan(data))
    elif isinstance(data, (tuple, list)):
        return all(_check_valid_tensor(value, finite) for value in data)
    elif isinstance(data, dict):
        return all(_check_valid_tensor(value, finite) for value in data.values())
    else:
        raise ValueError(f"Input data of invalid type: {type(data)}.")


def _assert_valid_signals(obs, rewards=None, terminated=None, truncated=None, *, multi_agent: bool = False) -> None:
    """Assert that an environment step returned valid signals.

    Observations may legitimately hold infinite values (ray-cast misses, lidar no-returns), so they are only checked
    for NaN. Rewards and done flags must be finite.
    """
    assert _check_valid_tensor(obs), f"NaN in observations: {obs}"
    for name, data in (("rewards", rewards), ("terminated", terminated), ("truncated", truncated)):
        if data is None:
            continue
        values = data.values() if multi_agent else (data,)
        for value in values:
            assert _check_valid_tensor(value, finite=True), f"Non-finite {name}: {value}"


def assert_deterministic(task_name: str, device: str, num_steps: int, **kwargs) -> None:
    """Build and step an environment twice with the same seed and check both runs agree.

    Every step's signals are also checked for validity, so the call doubles as a smoke test.

    Args:
        task_name: Name of the environment.
        device: Device to use (e.g., 'cuda').
        num_steps: Number of environment steps per run.
        **kwargs: Forwarded to :func:`_obtain_transition_tuples`.
    """
    obs_1, rew_1 = _obtain_transition_tuples(task_name, device, num_steps, **kwargs)
    obs_2, rew_2 = _obtain_transition_tuples(task_name, device, num_steps, **kwargs)
    torch.testing.assert_close(rew_1, rew_2)
    for key in obs_1.keys():
        torch.testing.assert_close(obs_1[key], obs_2[key])


def _obtain_transition_tuples(
    task_name: str,
    device: str,
    num_steps: int,
    *,
    num_envs: int = 2,
    physics_preset_name: str | None = None,
    deterministic_mode: str | None = None,
    deterministic: bool = False,
) -> tuple[dict, torch.Tensor]:
    """Step a seeded environment with seeded random actions and return the last observations and rewards."""
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    sim_utils.create_new_stage()
    env = None
    try:
        if physics_preset_name is None:
            env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs)
        else:
            env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")
            if physics_preset_name == "isaacsim_physx":
                # Contrib lift has a direct OvPhysX config; retain its tuning when switching to Kit PhysX.
                from isaaclab_isaacsim.physics import PhysxCfg
                from isaaclab_ov.physics import OvPhysxCfg

                if isinstance(env_cfg.sim.physics, OvPhysxCfg):
                    env_cfg.sim.physics = PhysxCfg(
                        **{
                            name: value
                            for name, value in vars(env_cfg.sim.physics).items()
                            if name != "class_type" and name in PhysxCfg.__dataclass_fields__ and value is not None
                        }
                    )
            env_cfg = resolve_presets(env_cfg, selected=(physics_preset_name,))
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
        validate_launch(env_cfg, {"visualizer": []})
        env = gym.make(task_name, cfg=env_cfg)
        env.unwrapped.sim._app_control_on_stop_handle = None  # type: ignore

        obs, _ = env.reset()
        _assert_valid_signals(obs)
        generator = torch.Generator(device=env.unwrapped.device).manual_seed(0)
        with torch.inference_mode():
            for _ in range(num_steps):
                actions = 2 * torch.rand(env.action_space.shape, device=env.unwrapped.device, generator=generator) - 1
                obs, rewards, terminated, truncated, _ = env.step(actions)
                _assert_valid_signals(obs, rewards, terminated, truncated)
        return obs, rewards
    finally:
        if env is not None:
            env.close()
        SimulationContext.clear_instance()
