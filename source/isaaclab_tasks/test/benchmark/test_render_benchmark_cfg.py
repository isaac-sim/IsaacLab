# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the ``Isaac-RenderBenchmark-Franka-Cabinet`` task's registration and presets.

No Kit/GPU required: these only load and resolve the config through the registry, the same way
:mod:`scripts.benchmarks.benchmark_renderer` selects a preset before launching a run.
"""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import gymnasium as gym
import pytest
import torch
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import OVRTXRendererCfg
from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg

from isaaclab.app import validate_launch
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.schemas import MassCfg, UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
from isaaclab.utils import replace
from isaaclab.utils.math import convert_camera_frame_orientation_convention, quat_apply

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.benchmark.render_benchmark.render_benchmark_env import RenderBenchmarkEnv
from isaaclab_tasks.benchmark.render_benchmark.render_benchmark_env_cfg import _read_benchmark_mode
from isaaclab_tasks.utils.hydra import collect_presets, resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

_TASK = "Isaac-RenderBenchmark-Franka-Cabinet"


def _load_cfg():
    return load_cfg_from_registry(_TASK, "env_cfg_entry_point")


def test_default_scene_and_articulations():
    cfg = _load_cfg()

    assert cfg.decimation == 2
    assert cfg.episode_length_s == pytest.approx(60.0)
    assert cfg.scene.num_envs == 4
    assert cfg.scene.robot.prim_path == "{ENV_REGEX_NS}/Robot"
    assert cfg.scene.cabinet.prim_path == "{ENV_REGEX_NS}/Cabinet"
    assert cfg.joint_animation_amplitude == pytest.approx(0.4)
    assert cfg.benchmark_mode is None
    assert gym.spec(_TASK).disable_env_checker is True


@pytest.mark.parametrize("mode", [None, "render", "physics_render", "invalid"])
def test_benchmark_mode_from_environment(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv("BENCHMARK_MODE", raising=False)
    else:
        monkeypatch.setenv("BENCHMARK_MODE", mode)
    if mode == "invalid":
        with pytest.raises(ValueError, match="Unknown BENCHMARK_MODE"):
            _read_benchmark_mode()
    else:
        assert _read_benchmark_mode() == mode


@pytest.mark.parametrize(
    ("mode", "lazy_sensor_update", "error"),
    [
        ("render", False, "lazy_sensor_update=True"),
        ("physics_render", False, None),
        ("render", True, None),
    ],
)
def test_render_mode_rejects_rendering_before_direct_pose(monkeypatch, mode, lazy_sensor_update, error):
    """Direct posing requires camera rendering to follow the joint writes."""
    cfg = replace(resolve_presets(_load_cfg(), selected=()), benchmark_mode=mode)
    cfg.scene.lazy_sensor_update = lazy_sensor_update

    def initialize(self, *args, **kwargs):
        self.scene = {"tiled_camera": None}

    close = Mock()
    monkeypatch.setattr(DirectRLEnv, "__init__", initialize)
    monkeypatch.setattr(DirectRLEnv, "close", close)

    if error:
        with pytest.raises(ValueError, match=error):
            RenderBenchmarkEnv(cfg)
    else:
        RenderBenchmarkEnv(cfg)


@pytest.mark.parametrize("mode", [None, "render", "physics_render"])
def test_benchmark_mode_orders_joint_updates_and_rendering(mode):
    """Direct poses follow physics; actuator targets precede it. The camera and lidar are read last."""
    events = Mock()
    articulation = events.articulation
    articulation.data.default_joint_pos.torch = torch.zeros(1, 2)
    articulation.data.soft_joint_pos_limits.torch = torch.tensor([[[-1.0, 1.0], [-1.0, 1.0]]])
    camera_data = Mock()
    type(camera_data).output = PropertyMock(side_effect=lambda: events.render())
    lidar = Mock()
    type(lidar).data = PropertyMock(side_effect=lambda: events.capture_lidar())
    env = SimpleNamespace(
        cfg=replace(_load_cfg(), benchmark_mode=mode, write_image_to_file=False),
        sim=events.sim,
        num_envs=1,
        device="cpu",
        _anim_time=0.0,
        _anim_phases={"robot": torch.zeros(1, 2)},
        scene=SimpleNamespace(articulations={"robot": articulation}, sensors={"lidar": lidar}),
        _cameras=[SimpleNamespace(data=camera_data)],
    )
    for name in ("_animation_targets", "_request_joint_targets", "_pose_joints_directly"):
        setattr(env, name, partial(getattr(RenderBenchmarkEnv, name), env))

    RenderBenchmarkEnv._pre_physics_step(env, actions=None)
    events.physics()
    RenderBenchmarkEnv._get_observations(env)

    if mode == "render":
        assert [entry[0] for entry in events.mock_calls] == [
            "physics",
            "articulation.write_joint_position_to_sim_index",
            "articulation.write_joint_velocity_to_sim_index",
            "sim.forward",
            "render",
            "capture_lidar",
        ]
        velocity = articulation.write_joint_velocity_to_sim_index.call_args.kwargs["velocity"]
        assert torch.equal(velocity, torch.zeros_like(velocity))
    elif mode == "physics_render":
        assert [entry[0] for entry in events.mock_calls] == [
            "articulation.actuators.target_command.set_position_index",
            "physics",
            "render",
            "capture_lidar",
        ]
    else:
        assert [entry[0] for entry in events.mock_calls] == ["physics", "render", "capture_lidar"]


@pytest.mark.parametrize("num_cameras", [-1, 0, 3])
def test_num_cameras_copies_the_configured_camera(monkeypatch, num_cameras):
    """Extra cameras copy the camera, overrides included, onto their own prims; zero removes the camera."""
    cfg = resolve_presets(_load_cfg(), selected=("ovrtx", "lidar_solid_state"))
    cfg.num_cameras = num_cameras
    cfg.scene.tiled_camera.update_period = 1.0 / 30.0
    camera = cfg.scene.tiled_camera

    def initialize(self, cfg, *args, **kwargs):
        # Like InteractiveScene, every scene entry that is not None becomes a scene element.
        self.scene = {name: entry for name, entry in vars(cfg.scene).items() if entry is not None}

    monkeypatch.setattr(DirectRLEnv, "__init__", initialize)
    monkeypatch.setattr(DirectRLEnv, "close", Mock())

    if num_cameras < 0:
        with pytest.raises(ValueError, match="num_cameras"):
            RenderBenchmarkEnv(cfg)
        return
    env = RenderBenchmarkEnv(cfg)

    assert [entry.prim_path for entry in env._cameras] == ["{ENV_REGEX_NS}/Camera" + s for s in ("", "1", "2")][
        :num_cameras
    ]
    for entry in env._cameras:
        assert entry.data_types == camera.data_types
        assert entry.update_period == pytest.approx(1.0 / 30.0)
        # Equal renderer configurations share one renderer.
        assert entry.renderer_cfg == camera.renderer_cfg
    assert cfg.scene.tiled_camera is camera
    assert not hasattr(cfg.scene, "tiled_camera_1")
    assert ("tiled_camera" in env.scene) == (num_cameras > 0)
    assert env.scene["lidar"].scan_type == "solidState"


def test_lidar_presets_aim_their_scans_at_the_workspace(render_benchmark_presets):
    """There is no lidar by default. The rotary lidar sweeps the horizon and the solid-state lidar shares the
    camera's view; lidar prims look along local ``-Z`` with ``+Y`` up, as the Cartpole lidar's mount does."""
    lidar_presets = render_benchmark_presets["scene.lidar"]
    rotary, solid_state = lidar_presets["lidar_rotary"], lidar_presets["lidar_solid_state"]
    camera = render_benchmark_presets["scene.tiled_camera"]["default"]

    assert lidar_presets["default"] is None
    assert (rotary.scan_type, rotary.instant_lidar, rotary.num_rays()) == ("rotary", False, 16 * 360)
    assert (solid_state.scan_type, solid_state.instant_lidar, solid_state.num_rays()) == ("solidState", True, 81 * 25)
    up = quat_apply(torch.tensor([rotary.offset.rot]), torch.tensor([[0.0, 1.0, 0.0]]))
    torch.testing.assert_close(up, torch.tensor([[0.0, 0.0, 1.0]]))
    camera_rot = convert_camera_frame_orientation_convention(
        torch.tensor([camera.offset.rot]), origin="world", target="opengl"
    )
    torch.testing.assert_close(torch.tensor([solid_state.offset.rot]), camera_rot, atol=1e-3, rtol=0.0)
    assert solid_state.offset.pos == camera.offset.pos


@pytest.mark.parametrize(
    ("presets", "expected_type", "expected_asset_physics"),
    [
        ((), NewtonCfg, "mujoco"),
        (("physx",), OvPhysxCfg, "physx"),
        (("ovphysx",), OvPhysxCfg, "physx"),
    ],
)
def test_physics_presets_resolve_to_expected_backend(presets, expected_type, expected_asset_physics):
    cfg = resolve_presets(_load_cfg(), selected=presets)

    assert isinstance(cfg.sim.physics, expected_type)
    assert cfg.scene.robot.spawn.variants["Physics"] == expected_asset_physics


@pytest.mark.parametrize("physics_preset", ["ovphysx", "physx"])
def test_ovphysx_presets_resolve_with_ovrtx(physics_preset):
    """Both PhysX presets select OvPhysX and support rendering without Kit."""
    cfg = resolve_presets(_load_cfg(), selected=(physics_preset, "ovrtx"))
    _, kit_sources = validate_launch(cfg)

    assert isinstance(cfg.sim.physics, OvPhysxCfg)
    assert isinstance(cfg.scene.tiled_camera.renderer_cfg, OVRTXRendererCfg)
    assert not kit_sources


@pytest.fixture(scope="module")
def render_benchmark_presets():
    """Collect every preset once, before any preset selection mutates the config in place."""
    return collect_presets(_load_cfg())


def test_camera_presets_resolve_to_expected_data_types(render_benchmark_presets):
    """Each camera preset requests the data type it is named after (``default`` is RGB)."""
    camera_presets = render_benchmark_presets["scene.tiled_camera"]
    assert set(camera_presets) == {
        "default",
        "rgb",
        "albedo",
        "depth",
        "simple_shading_constant_diffuse",
        "simple_shading_diffuse_mdl",
        "simple_shading_full_mdl",
    }
    for preset_name, resolved in camera_presets.items():
        assert resolved.data_types == (["rgb"] if preset_name == "default" else [preset_name])
        assert resolved.width > 0
        assert resolved.height > 0
        assert isinstance(resolved.renderer_cfg.newton_warp, NewtonWarpRendererCfg)


def test_camera_resolution_defaults_to_256():
    """``BENCHMARK_RENDER_RESOLUTION`` is read once at import, so its effect is process-scoped;
    this documents the default a fresh process gets when the env var is unset."""
    cfg = resolve_presets(_load_cfg(), selected=())

    assert cfg.scene.tiled_camera.width == 256
    assert cfg.scene.tiled_camera.height == 256


def test_ground_tile_matches_default_env_spacing():
    cfg = _load_cfg()

    assert cfg.scene.ground.spawn.size[:2] == (cfg.scene.env_spacing, cfg.scene.env_spacing)
    rigid_props = cfg.scene.ground.spawn.rigid_props
    assert next(f for f in rigid_props if isinstance(f, UsdPhysicsRigidBodyCfg)).kinematic_enabled is True
    assert next(f for f in rigid_props if isinstance(f, PhysxRigidBodyCfg)).disable_gravity is True
    assert isinstance(cfg.scene.ground.spawn.mass_props, MassCfg)
    assert cfg.scene.ground.spawn.mass_props.mass == pytest.approx(1.0)
    assert isinstance(cfg.scene.ground.spawn.collision_props, UsdPhysicsCollisionCfg)
