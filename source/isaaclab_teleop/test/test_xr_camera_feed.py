# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from types import SimpleNamespace

import isaaclab_teleop.camera_feed as camera_feed
import pytest
from isaaclab_ov.renderers import OVRTXRendererCfg
from isaaclab_teleop import IsaacTeleopCfg, XrCameraFeedCfg, XrCameraFeedLayoutCfg

from isaaclab.sensors import CameraCfg


def test_layout_preserves_positional_constructor():
    layout = XrCameraFeedLayoutCfg("horizontal", (0.1, 0.2), 0.9, 0.03, 3)
    camera_feed._validate_layout_cfg(layout)
    assert layout.mode == "horizontal"
    assert layout.max_columns == 3


def test_ovxr_feed_selection_preserves_order_shared_renderer_and_rate_limits():
    from isaaclab_teleop.ovxr_renderer import OvxrRendererCfg

    feeds = [
        XrCameraFeedCfg(camera_name="robot_pov_cam", max_update_hz=12.0),
        XrCameraFeedCfg(camera_name="wrist_cam", max_update_hz=0.0, offset_m=(0.1, -0.2), distance_m=0.9),
    ]
    cfg = _teleop_env_cfg(feeds, camera=_camera_cfg())
    cfg.scene.wrist_cam = _camera_cfg()
    original = cfg.scene.robot_pov_cam.renderer_cfg
    renderer = OvxrRendererCfg()
    with pytest.raises(ValueError, match="missing.*CameraCfg"):
        camera_feed.select_ovxr_camera_feeds(cfg, ["robot_pov_cam", "missing"], renderer)
    assert cfg.scene.robot_pov_cam.renderer_cfg is original
    assert not cfg.scene.robot_pov_cam.render_on_demand

    selected = camera_feed.select_ovxr_camera_feeds(cfg, ["wrist_cam", "robot_pov_cam"], renderer)
    assert cfg.scene.wrist_cam.render_on_demand and cfg.scene.robot_pov_cam.render_on_demand
    cameras = camera_feed.resolve_ovxr_camera_configs(selected, XrCameraFeedLayoutCfg(), max_fps=20.0)
    assert [camera.name for camera in cameras] == ["wrist_cam", "robot_pov_cam"]
    assert [camera.max_fps for camera in cameras] == [20.0, 12.0]
    # Panel configurations copy the sensor configuration; equal renderer configurations share one renderer.
    assert all(camera.camera_cfg.renderer_cfg == renderer for camera in cameras)
    assert all(camera.space == "head_locked" for camera in cameras)
    assert cameras[0].position == (0.1, -0.2, -0.9)


@pytest.mark.parametrize(
    "field,value,mode",
    [
        ("max_update_hz", -1.0, "manual"),
        ("max_update_hz", float("nan"), "manual"),
        ("max_update_hz", float("inf"), "manual"),
        ("distance_m", 0.0, "manual"),
        ("distance_m", -0.5, "manual"),
        ("offset_m", (0.0, 0.0, 1.0), "manual"),
        ("offset_m", (float("nan"), 0.0), "horizontal"),
    ],
)
def test_ovxr_rejects_invalid_feed_before_layout_conversion(field, value, mode):
    feed = XrCameraFeedCfg(camera_name="robot_pov_cam", **{field: value})
    selected = [(feed.camera_name, _camera_cfg(), feed)]
    with pytest.raises(ValueError, match=field):
        camera_feed.resolve_ovxr_camera_configs(selected, XrCameraFeedLayoutCfg(mode=mode), max_fps=20.0)


def _camera_cfg(renderer_cfg=None):
    renderer_cfg = renderer_cfg or OVRTXRendererCfg()
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        height=8,
        width=12,
        data_types=["rgb"],
        renderer_cfg=renderer_cfg,
    )


def _teleop_env_cfg(
    feeds,
    *,
    num_envs=1,
    camera=None,
    layout=None,
):
    scene = SimpleNamespace(num_envs=num_envs)
    if camera is not None:
        scene.robot_pov_cam = camera
    return SimpleNamespace(
        scene=scene,
        isaac_teleop=SimpleNamespace(
            xr_camera_feeds=feeds,
            xr_camera_feed_layout=layout or XrCameraFeedLayoutCfg(),
        ),
    )


def test_manual_layout_preserves_per_feed_transforms():
    cfgs = [
        XrCameraFeedCfg(camera_name="left", offset_m=(-0.4, 0.1), distance_m=0.7),
        XrCameraFeedCfg(camera_name="right", offset_m=(0.5, -0.2), distance_m=1.1),
    ]

    resolved = camera_feed._layout_feed_cfgs(cfgs, [(100, 50), (100, 50)], XrCameraFeedLayoutCfg())

    assert [(cfg.offset_m, cfg.distance_m) for cfg in resolved] == [
        ((-0.4, 0.1), 0.7),
        ((0.5, -0.2), 1.1),
    ]
    assert resolved is not cfgs


@pytest.mark.parametrize(
    ("layout", "expected"),
    [
        (
            XrCameraFeedLayoutCfg(mode="horizontal", panel_gap_m=0.1),
            [(-0.25, 0.0), (0.25, 0.0)],
        ),
        (
            XrCameraFeedLayoutCfg(mode="vertical", panel_gap_m=0.1),
            [(0.0, 0.15), (0.0, -0.15)],
        ),
        (
            XrCameraFeedLayoutCfg(mode="grid", panel_gap_m=0.1, max_columns=2),
            [(-0.25, 0.15), (0.25, 0.15), (0.0, -0.15)],
        ),
    ],
)
def test_automatic_layouts_preserve_order(layout, expected):
    count = len(expected)
    cfgs = [XrCameraFeedCfg(camera_name=str(index), panel_width_m=0.4) for index in range(count)]

    resolved = camera_feed._layout_feed_cfgs(cfgs, [(100, 50)] * count, layout)

    for cfg, expected_offset in zip(resolved, expected):
        assert cfg.offset_m == pytest.approx(expected_offset)


@pytest.mark.parametrize(
    ("layout", "match"),
    [
        (XrCameraFeedLayoutCfg(mode="diagonal"), "layout mode"),
        (XrCameraFeedLayoutCfg(distance_m=0.0), "distance_m"),
    ],
)
def test_invalid_layouts_fail_before_panel_creation(layout, match):
    with pytest.raises(ValueError, match=match):
        camera_feed._validate_layout_cfg(layout)


def test_isaac_teleop_default_has_no_camera_feeds():
    cfg = IsaacTeleopCfg(pipeline_builder=lambda: None)

    assert cfg.xr_camera_feeds == []


def test_ovxr_automatic_panels_use_shared_layout_without_mutating_feeds():
    feeds = [XrCameraFeedCfg(camera_name=name, panel_width_m=0.4) for name in ("left", "right")]
    selected = [(feed.camera_name, _camera_cfg(), feed) for feed in feeds]
    layout = XrCameraFeedLayoutCfg(
        mode="horizontal",
        center_offset_m=(0.1, -0.2),
        panel_gap_m=0.1,
        distance_m=1.2,
    )
    panels = camera_feed.resolve_ovxr_camera_configs(selected, layout, max_fps=20.0)
    assert panels[0].position == pytest.approx((-0.15, -0.2, -1.2))
    assert panels[1].position == pytest.approx((0.35, -0.2, -1.2))
    assert feeds[0].offset_m == XrCameraFeedCfg().offset_m


def test_remove_camera_configs_keeps_selected_sensors_but_drops_their_observations():
    """OVXR keeps selected PiP sensors for its renderer while no observation requests a second render."""
    from isaaclab_teleop import remove_camera_configs

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(
        "IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs", device="cpu", num_envs=1, overrides=["presets=rgb"]
    )
    assert hasattr(cfg.observations.policy, "left_wrist_cam")
    remove_camera_configs(cfg, keep=("robot_pov_cam", "left_wrist_cam"))
    assert hasattr(cfg.scene, "robot_pov_cam") and hasattr(cfg.scene, "left_wrist_cam")
    assert not hasattr(cfg.scene, "right_wrist_cam")
    for name in ("robot_pov_cam", "left_wrist_cam", "right_wrist_cam"):
        assert not hasattr(cfg.observations.policy, name)
    assert hasattr(cfg.observations.policy, "robot_joint_pos")


@pytest.mark.parametrize(
    ("device", "active_cuda_gpus", "keeps_ovrtx"),
    [("cuda:0", None, True), ("cpu", None, False), ("cuda:0", "1", False)],
)
def test_ovxr_recording_keeps_task_cameras_except_ovrtx_ones_it_cannot_render(
    device, active_cuda_gpus, keeps_ovrtx, caplog
):
    """Recorded demonstrations keep camera observations, except OVRTX cameras the session cannot render.

    OVRTX cameras are dropped with a warning on a CPU device and when the OVXR session renders on GPUs other
    than the simulation GPU.
    """
    import logging

    from isaaclab_newton.renderers import NewtonWarpRendererCfg
    from isaaclab_teleop.entrypoints._ovxr_launch import prepare_ovxr_launch

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    if active_cuda_gpus is not None:
        pytest.importorskip("isaaclab_teleop.ovxr_gpu_publication")
    cfg = parse_env_cfg(
        "IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs", device=device, num_envs=1, overrides=["presets=rgb"]
    )
    # The task's cameras render with OVRTX; this one renders on a CPU device as well.
    cfg.scene.right_wrist_cam.renderer_cfg = NewtonWarpRendererCfg()
    with caplog.at_level(logging.WARNING):
        prepare_ovxr_launch(cfg, 1, keep=("robot_pov_cam",), recording_device=device, active_cuda_gpus=active_cuda_gpus)

    assert hasattr(cfg.scene, "robot_pov_cam") and not hasattr(cfg.observations.policy, "robot_pov_cam")
    assert hasattr(cfg.scene, "right_wrist_cam") and hasattr(cfg.observations.policy, "right_wrist_cam")
    assert hasattr(cfg.scene, "left_wrist_cam") is keeps_ovrtx
    assert hasattr(cfg.observations.policy, "left_wrist_cam") is keeps_ovrtx
    assert ("left_wrist_cam" in caplog.text) is not keeps_ovrtx
    assert hasattr(cfg.observations.policy, "robot_joint_pos")
