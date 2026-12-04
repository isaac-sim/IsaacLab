# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for OVPhysX and OVRTX camera-task preset resolution."""

import sys

import pytest
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import OVRTXRendererCfg

from isaaclab.sim import MultiAssetSpawnerCfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config


@pytest.mark.parametrize(
    "task_name,presets",
    [
        ("Isaac-Reorient-Cube-Shadow-Camera-Direct", "ovphysx,ovrtx,rgb"),
        ("Isaac-Reorient-KukaAllegro-Camera", "ovphysx,ovrtx,rgb64,single_camera"),
        ("Isaac-Lift-KukaAllegro-Camera", "ovphysx,ovrtx,rgb64,single_camera"),
    ],
)
def test_ovphysx_camera_preset_resolves_kitless(task_name: str, presets: str):
    """OVPhysX camera presets should select kitless physics and rendering backends.

    For the Kuka tasks, ``ovphysx`` alone must also select the supported object, event, and curriculum configs.
    """
    old_argv = sys.argv.copy()
    try:
        sys.argv = [sys.argv[0], f"presets={presets}"]
        env_cfg, _ = resolve_task_config(task_name, "rsl_rl_cfg_entry_point")
    finally:
        sys.argv = old_argv

    camera_cfg = (
        env_cfg.scene.tiled_camera
        if task_name == "Isaac-Reorient-Cube-Shadow-Camera-Direct"
        else env_cfg.scene.base_camera
    )

    assert isinstance(env_cfg.sim.physics, OvPhysxCfg)
    assert isinstance(camera_cfg.renderer_cfg, OVRTXRendererCfg)
    assert camera_cfg.renderer_cfg.minimal_only is False

    if task_name != "Isaac-Reorient-Cube-Shadow-Camera-Direct":
        robot_asset_cfg = env_cfg.events.robot_physics_material.params["asset_cfg"]
        object_asset_cfg = env_cfg.events.object_physics_material.params["asset_cfg"]

        assert isinstance(env_cfg.scene.object.spawn, MultiAssetSpawnerCfg)
        assert robot_asset_cfg.body_names == ".*"
        assert object_asset_cfg.body_names == ".*"
        assert env_cfg.events.variable_gravity is not None
        assert env_cfg.curriculum.gravity_adr is not None


@pytest.mark.kitless
@pytest.mark.parametrize(
    "task, presets, camera_name, size",
    [
        ("Isaac-Lift-KukaAllegro-Camera", "cube,single_camera,simple_shading_full_mdl64", "base_camera", 64),
        ("IsaacContrib-Reorient-Cube-Shadow-Camera-Benchmark-Direct", "simple_shading_full_mdl", "tiled_camera", 120),
    ],
)
def test_minimal_renderer_preset_opts_camera_benchmarks_in(task, presets, camera_name, size):
    """The explicit renderer selector reaches both benchmark camera layouts without selecting their outputs."""
    env_cfg, _ = resolve_task_config(
        task, None, overrides=["physics=newton_mjwarp", "renderer=ovrtx_minimal", f"presets={presets}"]
    )
    camera = getattr(env_cfg.scene, camera_name)
    assert isinstance(camera.renderer_cfg, OVRTXRendererCfg)
    assert camera.renderer_cfg.minimal_only is True
    assert camera.data_types == ["simple_shading_full_mdl"]
    assert (camera.width, camera.height) == (size, size)
