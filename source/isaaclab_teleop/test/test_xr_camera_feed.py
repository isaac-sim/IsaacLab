# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, call

import isaaclab_teleop.camera_feed as camera_feed
import pytest
import torch
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
from isaaclab_teleop import IsaacTeleopCfg, XrCameraFeedCfg, XrCameraFeedLayoutCfg, XrCameraFeedSession

from isaaclab.sensors import CameraCfg
from isaaclab.utils.renderers import ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING


def test_layout_preserves_positional_constructor():
    layout = XrCameraFeedLayoutCfg("horizontal", "head_locked", (0.1, 0.2), 0.9, 0.03, 3)
    camera_feed._validate_layout_cfg(layout)
    assert layout.mode == "horizontal"
    assert layout.placement == "head_locked"
    assert layout.use_scene_partition is False

    # Existing SceneUI callers construct descriptors without the new opt-in flag.
    descriptor = asdict(camera_feed._panel_descriptor(XrCameraFeedCfg(camera_name="camera"), layout))
    descriptor.pop("use_scene_partition")
    assert camera_feed._PanelDescriptor(**descriptor).use_scene_partition is False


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

    selected = camera_feed.select_ovxr_camera_feeds(cfg, ["wrist_cam", "robot_pov_cam"], renderer)
    cameras = camera_feed.resolve_ovxr_camera_configs(
        selected, XrCameraFeedLayoutCfg(placement="head_locked"), max_fps=20.0
    )
    assert [camera.name for camera in cameras] == ["wrist_cam", "robot_pov_cam"]
    assert [camera.max_fps for camera in cameras] == [20.0, 12.0]
    # Panel configurations copy the sensor configuration; equal renderer configurations share one renderer.
    assert all(camera.camera_cfg.renderer_cfg == renderer for camera in cameras)
    assert all(camera.space == "head_locked" for camera in cameras)
    assert cameras[0].position == (0.1, -0.2, -0.9)


@pytest.mark.parametrize("placement", ["viewer_start", "world"])
def test_ovxr_rejects_unsupported_panel_placement(placement):
    selected = [("robot_pov_cam", _camera_cfg(), XrCameraFeedCfg(camera_name="robot_pov_cam"))]
    layout = XrCameraFeedLayoutCfg(placement=placement, world_position_m=(0.0, 0.8, 1.6))
    with pytest.raises(ValueError, match="require head_locked"):
        camera_feed.resolve_ovxr_camera_configs(selected, layout, max_fps=20.0)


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
        camera_feed.resolve_ovxr_camera_configs(
            selected, XrCameraFeedLayoutCfg(mode=mode, placement="head_locked"), max_fps=20.0
        )


@pytest.fixture
def isolated_settings(monkeypatch):
    values = {ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING: True}
    settings = SimpleNamespace(get=lambda key: values.get(key), set=lambda key, value: values.__setitem__(key, value))
    monkeypatch.setattr("isaaclab.app.settings_manager.get_settings_manager", lambda: settings)
    return values


@pytest.mark.parametrize("initial", [True, False])
def test_isolated_session_restores_global_and_camera_state(monkeypatch, isolated_settings, initial):
    isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] = initial
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", lambda: _FakePresenter())
    monkeypatch.setattr(camera_feed, "_XrCameraFeedManager", lambda *args: SimpleNamespace(close=lambda: None))
    renderer = IsaacRtxRendererCfg(enable_scene_partitioning=True)
    cfg = _teleop_env_cfg(
        [XrCameraFeedCfg(camera_name="robot_pov_cam")],
        camera=_camera_cfg(renderer),
        layout=XrCameraFeedLayoutCfg(use_scene_partition=True),
    )
    renderer = cfg.scene.robot_pov_cam.renderer_cfg
    first = XrCameraFeedSession.prepare(cfg, enabled=True, camera_rendering_enabled=True)
    second = XrCameraFeedSession.prepare(cfg, enabled=True, camera_rendering_enabled=True)
    prepared = XrCameraFeedSession.prepare(cfg, enabled=True, camera_rendering_enabled=True)
    try:
        assert isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] is initial
        first.bind(object())
        second.bind(object())
        assert isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] is False
        assert renderer.enable_scene_partitioning is False
        first.close()
        assert isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] is False
        assert renderer.enable_scene_partitioning is False
        second.close()
        # A prepared session still owns camera configuration, but not the global setting.
        assert isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] is initial
        assert renderer.enable_scene_partitioning is False
        # A later bind acquires the value left by renderer initialization after earlier owners close.
        isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] = not initial
        prepared.bind(object())
        assert isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] is False
    finally:
        first.close()
        second.close()
        prepared.close()
    assert isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] is not initial
    assert renderer.enable_scene_partitioning is True
    assert renderer.global_settings.show_all_partitions_by_default is None


@pytest.mark.parametrize(
    "raw_key",
    [
        ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING,
        "rtx.scenePartitioning.showAllPartitionsByDefault",
        "rtx_scenePartitioning_showAllPartitionsByDefault",
    ],
)
def test_isolation_rejects_raw_global_conflicts(monkeypatch, isolated_settings, raw_key):
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", lambda: _FakePresenter())
    renderer = IsaacRtxRendererCfg()
    renderer.global_settings.carb_settings = {raw_key: True}
    cfg = _teleop_env_cfg(
        [XrCameraFeedCfg(camera_name="robot_pov_cam")],
        camera=_camera_cfg(renderer),
        layout=XrCameraFeedLayoutCfg(use_scene_partition=True),
    )
    with pytest.raises(ValueError, match="showAllPartitionsByDefault"):
        XrCameraFeedSession.prepare(cfg, enabled=True, camera_rendering_enabled=True)
    assert isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] is True
    assert renderer.enable_scene_partitioning is True


def test_isolation_rejects_another_partitioning_camera(monkeypatch, isolated_settings):
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", lambda: _FakePresenter())
    cfg = _teleop_env_cfg(
        [XrCameraFeedCfg(camera_name="robot_pov_cam")],
        camera=_camera_cfg(),
        layout=XrCameraFeedLayoutCfg(use_scene_partition=True),
    )
    cfg.scene.other_camera = _camera_cfg(IsaacRtxRendererCfg(enable_scene_partitioning=True))
    with pytest.raises(ValueError, match="other_camera.*enable_scene_partitioning"):
        XrCameraFeedSession.prepare(cfg, enabled=True, camera_rendering_enabled=True)
    assert isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] is True


def test_isolation_accepts_effective_raw_false_and_unpartitioned_extra_camera(monkeypatch, isolated_settings):
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", lambda: _FakePresenter())
    renderer = IsaacRtxRendererCfg()
    renderer.global_settings.show_all_partitions_by_default = True
    renderer.global_settings.carb_settings = {ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING: False}
    cfg = _teleop_env_cfg(
        [XrCameraFeedCfg(camera_name="robot_pov_cam")],
        camera=_camera_cfg(renderer),
        layout=XrCameraFeedLayoutCfg(use_scene_partition=True),
    )
    cfg.scene.other_camera = _camera_cfg(IsaacRtxRendererCfg(enable_scene_partitioning=False))
    session = XrCameraFeedSession.prepare(cfg, enabled=True, camera_rendering_enabled=True)
    try:
        assert session.enabled
        assert isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] is True
    finally:
        session.close()


@pytest.mark.parametrize("at_bind", [True, False])
def test_isolation_acquired_only_when_binding(monkeypatch, isolated_settings, at_bind):
    """Kit can restore its startup settings during the first simulation reset."""
    key = ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING
    isolated_settings[key] = True
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", lambda: _FakePresenter())
    cfg = _teleop_env_cfg(
        [XrCameraFeedCfg(camera_name="robot_pov_cam")],
        camera=_camera_cfg(IsaacRtxRendererCfg(enable_scene_partitioning=True)),
        layout=XrCameraFeedLayoutCfg(use_scene_partition=True),
    )

    def create_manager(*args):
        # Isolation must be acquired before any panels or image sources are created.
        assert isolated_settings[key] is False
        assert cfg.scene.robot_pov_cam.renderer_cfg.enable_scene_partitioning is False
        return SimpleNamespace(close=lambda: None)

    manager_factory = Mock(side_effect=create_manager)
    monkeypatch.setattr(camera_feed, "_XrCameraFeedManager", manager_factory)
    session = XrCameraFeedSession.prepare(cfg, enabled=True, camera_rendering_enabled=True)
    try:
        assert isolated_settings[key] is True
        isolated_settings[key] = at_bind
        with session.bind(object()):
            assert session.enabled
            manager_factory.assert_called_once()
    finally:
        session.close()
    assert isolated_settings[key] is at_bind
    assert cfg.scene.robot_pov_cam.renderer_cfg.enable_scene_partitioning is True


@pytest.mark.parametrize("failure", ["environment", "bind", "bind_already_false", "close"])
def test_isolation_restores_after_initialization_failure(monkeypatch, isolated_settings, failure):
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", lambda: _FakePresenter())
    renderer = IsaacRtxRendererCfg(enable_scene_partitioning=True)
    cfg = _teleop_env_cfg(
        [XrCameraFeedCfg(camera_name="robot_pov_cam")],
        camera=_camera_cfg(renderer),
        layout=XrCameraFeedLayoutCfg(use_scene_partition=True),
    )
    renderer = cfg.scene.robot_pov_cam.renderer_cfg
    monkeypatch.setattr(camera_feed, "_XrCameraFeedManager", Mock(side_effect=RuntimeError("bind failure")))
    if failure == "close":
        manager = SimpleNamespace(close=Mock(side_effect=RuntimeError("close failure")))
        monkeypatch.setattr(camera_feed, "_XrCameraFeedManager", lambda *args: manager)
    with pytest.raises(RuntimeError), ExitStack() as cleanup:
        session = XrCameraFeedSession.prepare(cfg, enabled=True, camera_rendering_enabled=True)
        cleanup.callback(session.close)
        if failure == "environment":
            raise RuntimeError("environment failure")
        if failure == "bind_already_false":
            isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] = False
        session.bind(object())
    assert isolated_settings[ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING] is (failure != "bind_already_false")
    assert renderer.enable_scene_partitioning is True


def test_isolation_preserves_external_change_and_can_rebind(monkeypatch, isolated_settings):
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", lambda: _FakePresenter())
    monkeypatch.setattr(camera_feed, "_XrCameraFeedManager", lambda *args: SimpleNamespace(close=lambda: None))
    cfg = _teleop_env_cfg(
        [XrCameraFeedCfg(camera_name="robot_pov_cam")],
        camera=_camera_cfg(),
        layout=XrCameraFeedLayoutCfg(use_scene_partition=True),
    )
    key = ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING
    isolated_settings[key] = False
    session = XrCameraFeedSession.prepare(cfg, enabled=True, camera_rendering_enabled=True)
    session.bind(object())
    isolated_settings[key] = True
    session.close()
    assert isolated_settings[key] is True
    with session.bind(object()):
        assert isolated_settings[key] is False
    assert isolated_settings[key] is True


class _FakeImage:
    def __init__(self, height=8, width=12, *, device="cuda:0", data_ptr=100):
        self.dtype = torch.uint8
        self.ndim = 3
        self.shape = (height, width, 4)
        self.device = torch.device(device)
        self._data_ptr = data_ptr

    def data_ptr(self):
        return self._data_ptr


class _FakeBatch:
    def __init__(self, image):
        self.image = image
        self.ndim = 4
        self.shape = (1, *image.shape)

    def __getitem__(self, index):
        assert index == 0
        return self.image


class _FakeCamera:
    def __init__(self, image):
        self.output = {"rgba": SimpleNamespace(torch=_FakeBatch(image))}
        self.update_calls = []
        self.image_on_update = None
        self.data_reads = 0

    @property
    def data(self):
        self.data_reads += 1
        return SimpleNamespace(output=self.output)

    def update(self, dt, force_recompute=False):
        self.update_calls.append((dt, force_recompute))
        if self.image_on_update is not None:
            self.output["rgba"].torch = _FakeBatch(self.image_on_update)


class _FakeImageSource:
    def __init__(self, image=None):
        self.image = image
        self.expected_shapes = []
        self.closed = False

    def get_image(self, expected_shape):
        self.expected_shapes.append(expected_shape)
        return self.image

    def close(self):
        self.closed = True


class _FakePanel:
    def __init__(self, descriptor, width, height):
        self.descriptor = descriptor
        self.width = width
        self.height = height
        self.uploads = []
        self.closed = False

    def upload(self, image):
        self.uploads.append(image)

    def close(self):
        self.closed = True


class _FakeSubscription:
    def __init__(self, callback):
        self.callback = callback
        self.closed = False

    def publish(self):
        if not self.closed:
            self.callback(None)

    def close(self):
        self.closed = True


class _FakePresenter:
    def __init__(self, source_images=None):
        self.panels = []
        self.subscription = None
        self.staged = []
        self.prepare_calls = []
        self.source_images = source_images or {}
        self.sources = []
        self.source_cfgs = []
        self.validate_camera_partition = Mock()

    def create_image_source(self, name, _camera, cfg=None):
        source = _FakeImageSource(self.source_images.get(name))
        self.sources.append(source)
        self.source_cfgs.append(cfg)
        return source

    def prepare_upload_image(self, name, image, previous_source=None, previous_upload=None):
        self.prepare_calls.append((name, image, previous_source, previous_upload))
        return image

    def create_panel(self, descriptor, width, height, *, env_prim_path):
        assert env_prim_path == "/Lab/Cells/Cell0"
        panel = _FakePanel(descriptor, width, height)
        self.panels.append(panel)
        return panel

    def stage_upload_image(self, image, upload_image):
        self.staged.append((image, upload_image))

    def subscribe_to_frame_updates(self, callback):
        self.subscription = _FakeSubscription(callback)
        return self.subscription


def _camera_cfg(renderer_cfg=None):
    renderer_cfg = renderer_cfg or IsaacRtxRendererCfg()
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


def _manager(monkeypatch, cfgs, images, layout=None, source_images=None):
    cameras = {name: _FakeCamera(image) for name, image in images.items()}
    monkeypatch.setattr(camera_feed, "_camera_type", lambda: _FakeCamera)
    presenter = _FakePresenter(source_images)
    env = SimpleNamespace(scene=SimpleNamespace(sensors=cameras, env_prim_paths=["/Lab/Cells/Cell0"]))
    manager = camera_feed._XrCameraFeedManager(env, cfgs, layout or XrCameraFeedLayoutCfg(), presenter)
    return manager, presenter, cameras


def test_pip_rejects_multiple_environments_before_camera_creation(monkeypatch):
    env_cfg = _teleop_env_cfg([XrCameraFeedCfg(camera_name="robot_pov_cam")], num_envs=2, camera=_camera_cfg())
    load_presenter = Mock(return_value=_FakePresenter())
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", load_presenter)

    with pytest.raises(ValueError, match="exactly one environment"):
        XrCameraFeedSession.prepare(env_cfg, enabled=True, camera_rendering_enabled=True)

    load_presenter.assert_called_once_with()


def test_nonisolated_pip_preserves_camera_and_global_renderer_settings(monkeypatch):
    use_scene_partition = False
    renderer = IsaacRtxRendererCfg(enable_scene_partitioning=True)
    expected = renderer.copy()
    env_cfg = _teleop_env_cfg(
        [XrCameraFeedCfg(camera_name="robot_pov_cam")],
        camera=_camera_cfg(renderer),
        layout=XrCameraFeedLayoutCfg(use_scene_partition=use_scene_partition),
    )
    env_cfg.scene.other_camera = _camera_cfg(renderer.copy())
    presenter = _FakePresenter()
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", lambda: presenter)
    monkeypatch.setattr(camera_feed, "_camera_type", lambda: _FakeCamera)
    settings = SimpleNamespace(get=lambda key: True, set=Mock(side_effect=AssertionError("Global settings changed")))
    monkeypatch.setattr("isaaclab.app.settings_manager.get_settings_manager", lambda: settings)
    camera = _FakeCamera(_FakeImage())
    env = SimpleNamespace(scene=SimpleNamespace(sensors={"robot_pov_cam": camera}, env_prim_paths=["/Lab/Cells/Cell0"]))
    session = XrCameraFeedSession.prepare(env_cfg, enabled=True, camera_rendering_enabled=True)
    assert session.enabled
    assert env_cfg.scene.robot_pov_cam.renderer_cfg == expected
    with session.bind(env):
        assert presenter.panels[0].descriptor.use_scene_partition is use_scene_partition
        assert env_cfg.scene.robot_pov_cam.renderer_cfg == expected
    assert env_cfg.scene.robot_pov_cam.renderer_cfg == expected
    assert env_cfg.scene.other_camera.renderer_cfg == expected
    settings.set.assert_not_called()


def test_kitless_xr_with_configured_pip_preserves_multiple_environments(monkeypatch):
    env_cfg = _teleop_env_cfg(
        [XrCameraFeedCfg(camera_name="robot_pov_cam")],
        num_envs=2,
        camera=_camera_cfg(),
    )
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", lambda: None)

    session = XrCameraFeedSession.prepare(
        env_cfg,
        enabled=True,
        camera_rendering_enabled=True,
    )

    assert not session.enabled
    assert env_cfg.scene.num_envs == 2


def test_empty_camera_feed_selection_skips_pip(monkeypatch):
    # Without PiP feeds, XR keeps a multi-environment scene untouched.
    env_cfg = _teleop_env_cfg([], num_envs=2)
    load_presenter = Mock()
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", load_presenter)

    session = XrCameraFeedSession.prepare(env_cfg, enabled=True, camera_rendering_enabled=True)

    assert not session.enabled
    load_presenter.assert_not_called()
    assert vars(env_cfg.scene) == {"num_envs": 2}


@pytest.mark.parametrize("ray_reconstruction", [None, False, True])
def test_existing_camera_preserves_requested_render_policy(monkeypatch, ray_reconstruction):
    selected = _camera_cfg()
    requested = XrCameraFeedCfg(
        camera_name="robot_pov_cam",
        enable_dlss_ray_reconstruction=ray_reconstruction,
        dlss_exec_mode="quality",
    )
    env_cfg = _teleop_env_cfg([requested], camera=selected)
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", _FakePresenter)

    session = XrCameraFeedSession.prepare(env_cfg, enabled=True, camera_rendering_enabled=True)

    assert session.enabled
    assert env_cfg.scene.robot_pov_cam is selected
    assert session.requires_responsive_denoising is (ray_reconstruction is True)
    assert session._cfgs[0] is not requested
    assert session._cfgs[0].enable_dlss_ray_reconstruction is ray_reconstruction
    assert session._cfgs[0].dlss_exec_mode == "quality"
    assert requested.enable_dlss_ray_reconstruction is ray_reconstruction


@pytest.mark.parametrize(
    ("field_name", "value", "expected_error"),
    [
        pytest.param("enable_dlss_ray_reconstruction", 1, TypeError, id="non-bool-ray-reconstruction"),
        pytest.param("dlss_exec_mode", "ultra", ValueError, id="unknown-dlss-mode"),
    ],
)
def test_existing_camera_rejects_invalid_feed_render_policy(
    monkeypatch,
    field_name,
    value,
    expected_error,
):
    requested = XrCameraFeedCfg(camera_name="robot_pov_cam")
    setattr(requested, field_name, value)
    env_cfg = _teleop_env_cfg([requested], camera=_camera_cfg())
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", _FakePresenter)

    with pytest.raises(expected_error, match=field_name):
        XrCameraFeedSession.prepare(env_cfg, enabled=True, camera_rendering_enabled=True)


def test_session_refresh_publishes_buffer_refreshed_by_env_reset(monkeypatch):
    cfg = XrCameraFeedCfg(camera_name="robot_pov_cam", max_update_hz=0.0)
    before = _FakeImage(data_ptr=100)
    after = _FakeImage(data_ptr=200)
    manager, presenter, cameras = _manager(monkeypatch, [cfg], {"robot_pov_cam": before})
    cameras["robot_pov_cam"].image_on_update = after
    session = XrCameraFeedSession([cfg], None, None, requires_responsive_denoising=False)
    session._manager = manager
    session._bound = True

    session.refresh()

    assert presenter.panels[0].uploads == [after]


def test_camera_rendering_switch_disables_pip_before_presenter_load(monkeypatch):
    env_cfg = _teleop_env_cfg(
        [XrCameraFeedCfg(camera_name="robot_pov_cam")],
        num_envs=2,
        camera=_camera_cfg(),
    )
    load_presenter = Mock()
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", load_presenter)

    session = XrCameraFeedSession.prepare(env_cfg, enabled=True, camera_rendering_enabled=False)

    assert not session.enabled
    load_presenter.assert_not_called()


def test_feed_selection_requires_existing_rgb_camera(monkeypatch):
    monkeypatch.setattr(camera_feed, "_load_kit_scene_ui_presenter", _FakePresenter)
    missing = _teleop_env_cfg([XrCameraFeedCfg(camera_name="missing")])
    with pytest.raises(ValueError, match="not present"):
        XrCameraFeedSession.prepare(missing, enabled=True, camera_rendering_enabled=True)

    depth = _camera_cfg()
    depth.data_types = ["distance_to_image_plane"]
    env_cfg = _teleop_env_cfg([XrCameraFeedCfg(camera_name="robot_pov_cam")], camera=depth)
    with pytest.raises(ValueError, match="RGB or RGBA"):
        XrCameraFeedSession.prepare(env_cfg, enabled=True, camera_rendering_enabled=True)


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
        (XrCameraFeedLayoutCfg(placement="world"), "world_position_m"),
        (
            XrCameraFeedLayoutCfg(
                placement="world", world_position_m=(0.0, 0.0, 0.0), world_orientation_xyzw=(0, 0, 0, 0)
            ),
            "non-zero",
        ),
    ],
)
def test_invalid_layouts_fail_before_panel_creation(layout, match):
    with pytest.raises(ValueError, match=match):
        camera_feed._validate_layout_cfg(layout)


def test_manager_publishes_on_kit_frame_and_closes(monkeypatch):
    cfg = XrCameraFeedCfg(camera_name="robot_pov_cam", max_update_hz=0.0)
    image = _FakeImage()
    manager, presenter, _ = _manager(monkeypatch, [cfg], {"robot_pov_cam": image})

    assert presenter.prepare_calls == []
    presenter.subscription.publish()
    manager.close()

    assert presenter.panels[0].uploads == [image]
    assert presenter.prepare_calls == [("robot_pov_cam", image, image, image)]
    assert presenter.sources[0].expected_shapes == [image.shape, image.shape]
    assert presenter.sources[0].closed
    assert presenter.subscription.closed
    assert presenter.panels[0].closed


def test_manager_uses_camera_buffer_when_image_source_is_unavailable(monkeypatch):
    cfg = XrCameraFeedCfg(camera_name="robot_pov_cam", max_update_hz=0.0)
    image = _FakeImage(device="cpu")
    camera = _FakeCamera(image)
    monkeypatch.setattr(camera_feed, "_camera_type", lambda: _FakeCamera)
    presenter = _FakePresenter()
    presenter.create_image_source = Mock(return_value=None)
    env = SimpleNamespace(scene=SimpleNamespace(sensors={"robot_pov_cam": camera}, env_prim_paths=["/Lab/Cells/Cell0"]))
    manager = camera_feed._XrCameraFeedManager(env, [cfg], XrCameraFeedLayoutCfg(), presenter)

    presenter.subscription.publish()
    manager.close()

    assert presenter.panels[0].uploads == [image]
    assert presenter.staged == [(image, image)]


def test_manager_prefers_feed_owned_gpu_frame(monkeypatch):
    cfg = XrCameraFeedCfg(camera_name="robot_pov_cam", max_update_hz=0.0)
    fallback = _FakeImage(device="cpu", data_ptr=100)
    direct = _FakeImage(device="cuda:0", data_ptr=200)
    manager, presenter, cameras = _manager(
        monkeypatch,
        [cfg],
        {"robot_pov_cam": fallback},
        source_images={"robot_pov_cam": direct},
    )

    presenter.subscription.publish()
    manager.close()

    assert presenter.panels[0].uploads == [direct]
    assert presenter.staged == [(direct, direct)]
    assert cameras["robot_pov_cam"].data_reads == 1


def test_manager_refresh_rebinds_reset_camera_output(monkeypatch):
    cfg = XrCameraFeedCfg(camera_name="robot_pov_cam", max_update_hz=0.0)
    before = _FakeImage(data_ptr=100)
    after = _FakeImage(data_ptr=200)
    manager, presenter, cameras = _manager(monkeypatch, [cfg], {"robot_pov_cam": before})
    cameras["robot_pov_cam"].image_on_update = after

    manager.refresh()

    assert cameras["robot_pov_cam"].update_calls == [(0.0, True)]
    assert presenter.panels[0].uploads == [after]


@pytest.mark.parametrize("use_scene_partition", [False, True])
def test_manager_rebinds_source_when_camera_instance_changes(monkeypatch, use_scene_partition):
    cfg = XrCameraFeedCfg(
        camera_name="robot_pov_cam",
        enable_dlss_ray_reconstruction=True,
        dlss_exec_mode="quality",
        max_update_hz=0.0,
    )
    before = _FakeImage(data_ptr=100)
    after = _FakeImage(data_ptr=200)
    manager, presenter, cameras = _manager(
        monkeypatch, [cfg], {"robot_pov_cam": before}, XrCameraFeedLayoutCfg(use_scene_partition=use_scene_partition)
    )
    old_camera = cameras["robot_pov_cam"]
    old_source = presenter.sources[0]
    cameras["robot_pov_cam"] = _FakeCamera(after)

    manager.refresh()

    assert old_source.closed
    assert len(presenter.sources) == 2
    assert presenter.source_cfgs == [cfg, cfg]
    assert presenter.sources[1].expected_shapes == [after.shape]
    assert presenter.panels[0].uploads == [after]
    if use_scene_partition:
        assert presenter.validate_camera_partition.call_args_list == [
            call("robot_pov_cam", old_camera),
            call("robot_pov_cam", cameras["robot_pov_cam"]),
        ]
    else:
        presenter.validate_camera_partition.assert_not_called()
    manager.close()


def test_manager_can_refresh_reset_camera_without_publishing(monkeypatch):
    cfg = XrCameraFeedCfg(camera_name="robot_pov_cam", max_update_hz=0.0)
    before = _FakeImage(data_ptr=100)
    after = _FakeImage(data_ptr=200)
    manager, presenter, cameras = _manager(monkeypatch, [cfg], {"robot_pov_cam": before})
    cameras["robot_pov_cam"].image_on_update = after

    manager.refresh(publish=False)

    assert cameras["robot_pov_cam"].update_calls == [(0.0, True)]
    assert presenter.panels[0].uploads == []


def test_manager_recreates_panel_when_resolution_changes(monkeypatch):
    cfg = XrCameraFeedCfg(camera_name="robot_pov_cam", max_update_hz=0.0)
    before = _FakeImage(height=8, width=12)
    after = _FakeImage(height=10, width=16, data_ptr=200)
    manager, presenter, cameras = _manager(monkeypatch, [cfg], {"robot_pov_cam": before})
    cameras["robot_pov_cam"].output["rgba"].torch = _FakeBatch(after)

    manager.update()

    assert len(presenter.panels) == 2
    assert presenter.panels[0].closed
    assert presenter.panels[1].uploads == [after]


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_manager_rejects_invalid_update_rate(monkeypatch, value):
    cfg = XrCameraFeedCfg(camera_name="robot_pov_cam", max_update_hz=value)
    with pytest.raises(ValueError, match="max_update_hz"):
        _manager(monkeypatch, [cfg], {"robot_pov_cam": _FakeImage()})


def test_isaac_teleop_default_has_no_camera_feeds():
    cfg = IsaacTeleopCfg(pipeline_builder=lambda: None)

    assert cfg.xr_camera_feeds == []


def test_ovxr_automatic_panels_use_shared_layout_without_mutating_feeds():
    feeds = [XrCameraFeedCfg(camera_name=name, panel_width_m=0.4) for name in ("left", "right")]
    selected = [(feed.camera_name, _camera_cfg(), feed) for feed in feeds]
    layout = XrCameraFeedLayoutCfg(
        mode="horizontal",
        placement="head_locked",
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
    ("device", "active_cuda_gpus", "renderer", "keeps_ovrtx"),
    [
        ("cuda:0", None, None, True),
        ("cpu", None, None, False),
        ("cpu", None, "ovrtx", False),
        ("cuda:0", "1", None, False),
    ],
)
def test_ovxr_recording_keeps_task_cameras_except_ovrtx_ones_it_cannot_render(
    device, active_cuda_gpus, renderer, keeps_ovrtx, caplog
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
        "IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs",
        device=device,
        num_envs=1,
        overrides=["presets=rgb", *([f"renderer={renderer}"] if renderer else [])],
    )
    # The task's cameras render with OVRTX; this one renders on a CPU device as well.
    cfg.scene.right_wrist_cam.renderer_cfg = NewtonWarpRendererCfg()
    with caplog.at_level(logging.WARNING):
        prepare_ovxr_launch(
            cfg,
            "IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs",
            1,
            keep=("robot_pov_cam",),
            recording_device=device,
            active_cuda_gpus=active_cuda_gpus,
        )

    assert hasattr(cfg.scene, "robot_pov_cam") and not hasattr(cfg.observations.policy, "robot_pov_cam")
    assert hasattr(cfg.scene, "right_wrist_cam") and hasattr(cfg.observations.policy, "right_wrist_cam")
    assert hasattr(cfg.scene, "left_wrist_cam") is keeps_ovrtx
    assert hasattr(cfg.observations.policy, "left_wrist_cam") is keeps_ovrtx
    assert ("left_wrist_cam" in caplog.text) is not keeps_ovrtx
    assert hasattr(cfg.observations.policy, "robot_joint_pos")
