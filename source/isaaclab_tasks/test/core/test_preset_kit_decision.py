# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for preset resolution.

These tests verify that given presets (e.g. ``presets=newton_mjwarp,ovrtx``) resolve to the
expected configurations. No GPU required.
"""

import sys
from types import SimpleNamespace
from unittest import mock

import gymnasium as gym
import pytest
from isaaclab_ov.physics import OvPhysxCfg

from isaaclab.app import validate_launch
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab.utils import configclass, to_dict
from isaaclab.utils.string import string_to_callable

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_tasks.utils.hydra import (
    PresetTarget,
    enumerate_task_presets,
    preset,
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


def _resolve_with_args(*args: str):
    """Resolve env_cfg with the given Hydra-style args. Modifies sys.argv temporarily."""
    with mock.patch.object(sys, "argv", [sys.argv[0], *args]):
        return resolve_task_config(_CAMERA_PRESETS_TASK, "rl_games_cfg_entry_point")[0]


def test_resolve_task_config_applies_plain_scalar_override():
    """Plain ``env.*=value`` overrides should resolve without requiring Hydra composition."""
    env_cfg = _resolve_with_args("env.scene.num_envs=123")
    assert env_cfg.scene.num_envs == 123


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


def test_rtx_is_a_typed_selector():
    """``renderer=rtx`` is exposed as a renderer selector."""
    preset_map = enumerate_task_presets(_CAMERA_PRESETS_TASK)

    assert preset_map is not None
    assert "rtx" in preset_map[PresetTarget.RENDERER]


@pytest.mark.parametrize("task_id", _FRANKA_DEFORMABLE_TASKS)
def test_franka_deformable_ovphysx_requires_explicit_selection(task_id):
    """The OvPhysX variant is available through its explicit selector."""
    explicit_cfg, _ = resolve_task_config(task_id, None, overrides=["physics=ovphysx"])
    validate_launch(explicit_cfg)
    assert isinstance(explicit_cfg.sim.physics, OvPhysxCfg)
    assert explicit_cfg.sim.physics.disable_compiled_stage_cache


def test_keyboard_so101_ovphysx_preset() -> None:
    """Verify OvPhysX selects the matching keyboard and robot assets."""
    cfg, _ = resolve_task_config("IsaacContrib-Keyboard-SO101", None, overrides=("presets=ovphysx",))

    assert isinstance(cfg.sim.physics, OvPhysxCfg)
    assert {asset.partition_mode for asset in cfg.scene.keyboard.spawn.assets_cfg} == {"fixed_dof"}
    assert cfg.scene.robot.spawn.variants["Physics"] == "physx"


@pytest.mark.parametrize(
    "task_id", ["IsaacContrib-Open-Drawer-Franka-IK-Abs", "IsaacContrib-Open-Drawer-Franka-IK-Rel"]
)
def test_franka_cabinet_ik_preserves_newton_asset_variant(task_id):
    """The IK robot override retains the cabinet task's backend-aware asset selection."""
    cfg = resolve_presets(load_cfg_from_registry(task_id, "env_cfg_entry_point"), selected=("newton_mjwarp",))

    assert cfg.scene.robot.spawn.base.variants["Physics"] == "mujoco"
    assert cfg.scene.robot.spawn.parts["Gripper"].asset.variants["Physics"] == "mujoco"


def test_registered_manager_based_configs_name_their_env_class():
    """A manager-based task's ``class_type`` constructs the env class its registration names."""

    for task_id, task_spec in gym.registry.items():
        if not task_id.startswith(("Isaac-", "IsaacContrib-")) or "env_cfg_entry_point" not in task_spec.kwargs:
            continue
        env_cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
        if isinstance(env_cfg, ManagerBasedEnvCfg):
            assert string_to_callable(str(env_cfg.class_type)) is string_to_callable(task_spec.entry_point), task_id


def test_resolve_task_runs_lists_each_launchable_combination_once():
    """Each launchable combination is listed once, env-config checks apply, and a selector folds into its target."""
    template = load_cfg_from_registry(_CAMERA_PRESETS_TASK, "env_cfg_entry_point")
    before = to_dict(template)
    with mock.patch("isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry", return_value=template) as load_cfg:
        runs = resolve_task_runs(f"isaaclab_tasks:{_CAMERA_PRESETS_TASK}")
    load_cfg.assert_called_once()
    assert to_dict(template) == before

    pairs = {(physics, renderer) for physics, renderer, _ in runs}
    assert ("ovphysx", "ovrtx") in pairs
    # The Warp renderer cannot produce shaded images; the env config rejects that pairing.
    assert ("newton_mjwarp", "newton_warp", "simple_shading_full_mdl") not in runs
    # ``physx`` and ``rtx`` select a concrete backend, so they resolve to a run already listed.
    assert not {"physx", "rtx"} & {name for physics, renderer, _ in runs for name in (physics, renderer)}


def test_preset_aliases_share_validation_only_for_equivalent_types():
    """Equal fields can belong to different validators. Build and validate equivalent choices at most once."""
    checked = []
    copied = []

    @configclass
    class Accepted:
        value: int = 1

        def __copy__(self):
            copied.append(type(self))
            return type(self)(value=self.value)

        def validate_config(self):
            checked.append(type(self))

    @configclass
    class Rejected(Accepted):
        def validate_config(self):
            super().validate_config()
            raise ValueError("unsupported")

    cfg = preset(default=Accepted(), accepted=Accepted(), rejected=Rejected())
    with mock.patch("isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry", return_value=cfg):
        assert resolve_task_runs("Test") == [(None, None, "accepted")]
    assert checked == [Accepted, Rejected]
    assert copied.count(Accepted) <= 1


def test_preset_resolution_preserves_dict_space_fields():
    """A Gym Dict space exposes child spaces by key, not as attributes of the space."""

    @configclass
    class EnvCfg:
        observation_space = gym.spaces.Dict({"camera": gym.spaces.Discrete(2)})

        def validate_config(self):
            assert self.observation_space["camera"].n == 2
            assert not hasattr(self.observation_space, "camera")

    with mock.patch("isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry", return_value=EnvCfg()):
        assert resolve_task_runs("Test") == [(None, None, None)]
