# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Standalone physics and renderer aliases preserve configuration identity across launches."""

import argparse
from collections import namedtuple

import pytest
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import (
    OVRTXRendererCfg,
)

from isaaclab.app import validate_launch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

_CAMERA_PRESETS_TASK = "Isaac-Cartpole-Camera-Direct"


# ---------------------------------------------------------------------------
# Invalid: OVRTX renderer + Isaac Sim / Kit
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Invalid: OvPhysX physics + Isaac Sim / Kit
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Valid combinations: must NOT raise
# ---------------------------------------------------------------------------


def test_default_newton_plus_ovrtx_is_valid():
    """The default Newton backend supports the default OVRTX renderer."""
    env_cfg, _ = resolve_task_config(_CAMERA_PRESETS_TASK, None, overrides=["presets=ovrtx"])

    assert isinstance(env_cfg.sim.physics, NewtonCfg)
    validate_launch(env_cfg)

    assert isinstance(env_cfg.scene.tiled_camera.renderer_cfg, OVRTXRendererCfg)


def test_explicit_auto_physx_plus_ovrtx_resolves_to_ovphysx():
    """The ``physx`` preset remains automatic when paired with OVRTX."""
    env_cfg, _ = resolve_task_config(_CAMERA_PRESETS_TASK, None, overrides=["presets=physx,ovrtx"])

    assert isinstance(env_cfg.sim.physics, OvPhysxCfg)

    validate_launch(env_cfg)

    assert isinstance(env_cfg.sim.physics, OvPhysxCfg)
    assert isinstance(env_cfg.scene.tiled_camera.renderer_cfg, OVRTXRendererCfg)


def test_default_preset_is_valid():
    """The default preset (Newton + Newton renderer) is supported."""
    env_cfg, _ = resolve_task_config(_CAMERA_PRESETS_TASK, None, overrides=["presets=default"])
    validate_launch(env_cfg)


def test_rtx_with_default_newton_is_valid_and_resolves_to_ovrtx():
    """The RTX selector resolves to OVRTX with the default Newton backend."""
    env_cfg, _ = resolve_task_config(_CAMERA_PRESETS_TASK, None, overrides=["presets=rtx"])
    validate_launch(env_cfg)

    assert isinstance(env_cfg.sim.physics, NewtonCfg)
    assert isinstance(env_cfg.scene.tiled_camera.renderer_cfg, OVRTXRendererCfg)


def test_renderer_selector_physx_rtx_is_valid_and_resolves_to_ovphysx_and_ovrtx():
    """The automatic PhysX and RTX selectors choose kitless backends without Kit signals."""
    env_cfg, _ = resolve_task_config(_CAMERA_PRESETS_TASK, None, overrides=["physics=physx", "renderer=rtx"])

    assert isinstance(env_cfg.sim.physics, OvPhysxCfg)

    validate_launch(env_cfg)

    assert isinstance(env_cfg.sim.physics, OvPhysxCfg)
    assert isinstance(env_cfg.scene.tiled_camera.renderer_cfg, OVRTXRendererCfg)


def test_rtx_with_ovphysx_is_valid_and_resolves_to_ovrtx():
    """The RTX preset chooses OVRTX for an OvPhysX kitless run."""
    env_cfg, _ = resolve_task_config(_CAMERA_PRESETS_TASK, None, overrides=["presets=ovphysx,rtx"])
    validate_launch(env_cfg)

    assert isinstance(env_cfg.scene.tiled_camera.renderer_cfg, OVRTXRendererCfg)


@pytest.mark.parametrize(
    "presets, expected_renderer",
    [("physx,rtx", OVRTXRendererCfg)],
)
def test_repeated_launch_preserves_selected_configs_and_aliases(presets, expected_renderer):
    """Replace shared renderer references without rebuilding unrelated named tuples."""
    env_cfg, _ = resolve_task_config(_CAMERA_PRESETS_TASK, None, overrides=[f"presets={presets}"])
    assembly = namedtuple("Assembly", "socket")("fixture")
    tree = {"env": env_cfg, "renderers": (env_cfg.scene.tiled_camera.renderer_cfg,), "assemblies": (assembly,)}
    args = argparse.Namespace()
    configs = validate_launch(tree, args)
    physics, renderer = env_cfg.sim.physics, env_cfg.scene.tiled_camera.renderer_cfg
    assert isinstance(renderer, expected_renderer)
    assert sum(node is renderer for node in configs) == 1
    assert sum(node is physics for node in configs) == 1
    assert tree["renderers"][0] is renderer
    assert tree["assemblies"][0] is assembly
    validate_launch(tree, args)
    assert env_cfg.sim.physics is physics and env_cfg.scene.tiled_camera.renderer_cfg is renderer
