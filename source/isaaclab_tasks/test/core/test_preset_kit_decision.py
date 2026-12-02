# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for preset resolution and Kit decision logic.

These tests verify that given presets (e.g. ``presets=newton_mjwarp,ovrtx``),
the config-based logic correctly decides whether Isaac Sim Kit is needed.
No Kit/GPU required — safe for CI and beginners.
"""

import sys
from types import SimpleNamespace

import gymnasium as gym
import pytest
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_ov.physics import OvPhysxCfg

from isaaclab.app import validate_launch
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab.physics import PhysicsCfg, PhysxAutoCfg
from isaaclab.utils.string import string_to_callable

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_tasks.utils.hydra import (
    collect_presets,
    resolve_presets,
    resolve_task_runs,
)
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

_CAMERA_PRESETS_TASK = "Isaac-Cartpole-Camera-Direct"
_FRANKA_DEFORMABLE_TASKS = (
    "Isaac-Lift-Cloth-Franka",
    "Isaac-Lift-Cloth-Franka-Camera",
    "Isaac-Lift-Soft-Franka",
    "Isaac-Lift-Soft-Franka-Camera",
)


def _physics_cfg(value):
    return value if isinstance(value, PhysicsCfg) else getattr(value, "physics", None)


def _resolve_with_presets(presets: str):
    """Resolve env_cfg with given presets. Modifies sys.argv temporarily."""
    return _resolve_with_args(f"presets={presets}")


def _resolve_with_args(*args: str):
    """Resolve env_cfg with the given Hydra-style args. Modifies sys.argv temporarily."""
    old_argv = sys.argv.copy()
    try:
        sys.argv = [sys.argv[0], *args]
        env_cfg, _ = resolve_task_config(_CAMERA_PRESETS_TASK, "rl_games_cfg_entry_point")
        return env_cfg
    finally:
        sys.argv = old_argv


def test_camera_cli_size_overrides_update_observation_space(monkeypatch: pytest.MonkeyPatch):
    """A composed camera config exposes CLI dimensions before the env derives its Gym space."""
    from isaaclab_tasks.core.cartpole.cartpole_direct_camera_env import CartpoleCameraEnv, CartpoleEnv

    env_cfg = _resolve_with_args(
        "env.scene.tiled_camera.height=45",
        "env.scene.tiled_camera.width=80",
        "env.frame_stack=1",
    )

    class FakeScene(dict):
        num_envs = 2

    def fake_parent_init(self, cfg, *_args, **_kwargs):
        self.cfg = cfg
        self.scene = FakeScene(robot=SimpleNamespace(), tiled_camera=SimpleNamespace())
        self.sim = SimpleNamespace(device="cpu")
        self._configure_gym_env_spaces()
        self._is_closed = True

    monkeypatch.setattr(CartpoleEnv, "__init__", fake_parent_init)
    env = CartpoleCameraEnv(env_cfg)

    assert env.cfg.observation_space == [3, 45, 80]
    assert env.single_observation_space["policy"].shape == (3, 45, 80)
    assert env.observation_space.shape == (2, 3, 45, 80)


@pytest.fixture(scope="module")
def registered_env_cfgs():
    """Every registered task's spec and unresolved env config, loaded once for the registry-wide checks."""
    return [
        (task_id, task_spec, load_cfg_from_registry(task_id, "env_cfg_entry_point"))
        for task_id, task_spec in gym.registry.items()
        if task_id.startswith(("Isaac-", "IsaacContrib-")) and "env_cfg_entry_point" in task_spec.kwargs
    ]


def test_registered_task_physx_presets_keep_auto_selection_explicit(registered_env_cfgs):
    """PhysX defaults are concrete while ``physx`` remains the automatic selector."""

    for task_id, _, env_cfg in registered_env_cfgs:
        presets = collect_presets(env_cfg)
        has_auto_physx = any(isinstance(_physics_cfg(fields.get("physx")), PhysxAutoCfg) for fields in presets.values())
        for path, fields in presets.items():
            location = f"{task_id}:{path}"
            physics_fields = {name: _physics_cfg(value) for name, value in fields.items()}
            if any(isinstance(value, PhysxCfg) for value in physics_fields.values()):
                auto_cfg = physics_fields.get("physx")
                isaacsim_cfg = physics_fields.get("isaacsim_physx")
                default_cfg = physics_fields.get("default")
                assert isinstance(auto_cfg, PhysxAutoCfg), location
                assert isinstance(isaacsim_cfg, PhysxCfg), location
                assert not isinstance(default_cfg, PhysxAutoCfg), location
                if isinstance(default_cfg, PhysxCfg):
                    assert default_cfg == isaacsim_cfg, location
                assert auto_cfg.isaacsim_physx == isaacsim_cfg, location
                # The deformable lift tasks enable OvPhysX only through the concrete selector.
                if task_id not in _FRANKA_DEFORMABLE_TASKS or path != "sim.physics":
                    assert auto_cfg.ovphysx == physics_fields.get("ovphysx"), location
            elif has_auto_physx and "physx" in fields:
                assert fields.get("isaacsim_physx") == fields["physx"], location


@pytest.mark.parametrize("task_id", ["Isaac-Lift-Cloth-Franka", "Isaac-Lift-Soft-Franka"])
def test_franka_deformable_ovphysx_requires_explicit_selection(task_id):
    """The OvPhysX opt-out is available explicitly while ``physics=physx`` keeps using Isaac Sim."""
    explicit_cfg, _ = resolve_task_config(task_id, None, overrides=["physics=ovphysx"])
    validate_launch(explicit_cfg)
    assert isinstance(explicit_cfg.sim.physics, OvPhysxCfg)
    assert explicit_cfg.sim.physics.disable_compiled_stage_cache

    auto_cfg, _ = resolve_task_config(task_id, None, overrides=["physics=physx"])
    validate_launch(auto_cfg)
    assert isinstance(auto_cfg.sim.physics, PhysxCfg)


def test_franka_cabinet_ik_preserves_newton_asset_variant():
    """The IK robot override retains the cabinet task's backend-aware asset selection."""
    task_id = "IsaacContrib-Open-Drawer-Franka-IK-Abs"
    cfg = resolve_presets(load_cfg_from_registry(task_id, "env_cfg_entry_point"), selected=("newton_mjwarp",))

    assert cfg.scene.robot.spawn.variants["Physics"] == "mujoco"


def test_registered_manager_based_configs_name_their_env_class(registered_env_cfgs):
    """A manager-based task's ``class_type`` constructs the env class its registration names."""

    for task_id, task_spec, env_cfg in registered_env_cfgs:
        if isinstance(env_cfg, ManagerBasedEnvCfg):
            assert string_to_callable(str(env_cfg.class_type)) is string_to_callable(task_spec.entry_point), task_id


def test_physx_and_isaacsim_physx_presets_conflict():
    """``physx`` and ``isaacsim_physx`` are distinct choices even when both use PhysxCfg."""
    with pytest.raises(ValueError, match="Conflicting global presets"):
        _resolve_with_presets("physx,isaacsim_physx")


def test_resolve_task_runs_lists_each_launchable_combination_once():
    """OvPhysX and OVRTX never pair with Kit, env-config checks apply, and a selector folds into its target."""
    runs = resolve_task_runs(_CAMERA_PRESETS_TASK)

    pairs = {(physics, renderer) for physics, renderer, _ in runs}
    assert {("ovphysx", "ovrtx"), ("isaacsim_physx", "isaacsim_rtx")} <= pairs
    assert not {("isaacsim_physx", "ovrtx"), ("ovphysx", "isaacsim_rtx")} & pairs
    # The Warp renderer cannot produce shaded images; the env config rejects that pairing.
    assert ("newton_mjwarp", "newton_warp", "simple_shading_full_mdl") not in runs
    # ``physx`` and ``rtx`` select a concrete backend, so they resolve to a run already listed.
    assert not {"physx", "rtx"} & {name for physics, renderer, _ in runs for name in (physics, renderer)}
