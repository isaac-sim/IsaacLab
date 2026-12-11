# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the renderer→camera output contract."""

import contextlib
import warnings
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.renderers import BaseRenderer
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors.camera import CameraCfg, CameraISPMode, TiledCameraCfg
from isaaclab.sensors.camera.camera_data import CameraData, RenderBufferKind, RenderBufferSpec
from isaaclab.sim import PinholeCameraCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import clone, instantiate, replace, validate
from isaaclab.utils.tensor_processors import TensorProcessor, TensorProcessorCfg
from isaaclab.utils.warp import ProxyArray

pytestmark = [pytest.mark.integration, pytest.mark.rendering]

_SPAWN = PinholeCameraCfg(
    focal_length=24.0,
    focus_distance=400.0,
    horizontal_aperture=20.955,
    clipping_range=(0.1, 1.0e5),
)


class _ScaleProcessor(TensorProcessor):
    """Scale one input into a persistent output and record lifecycle calls."""

    events: ClassVar[list[tuple]] = []
    masks: ClassVar[list[list[bool] | None]] = []

    def __init__(self, cfg: TensorProcessorCfg, data: dict[str, ProxyArray]) -> None:
        super().__init__(cfg)
        self._output = ProxyArray(wp.zeros_like(data[cfg.inputs[0]].warp))

    def __call__(self, data: dict[str, ProxyArray], env_mask: wp.array | None = None) -> dict[str, ProxyArray]:
        _ScaleProcessor.masks.append(None if env_mask is None else env_mask.numpy().tolist())
        torch.mul(data[self._cfg.inputs[0]].torch, self._cfg.params["scale"], out=self._output.torch)
        return {self._cfg.outputs[0]: self._output}

    def reset(self, env_ids=None, env_mask=None) -> None:
        _ScaleProcessor.events.append(("reset", self._cfg.outputs[0], env_ids))

    def close(self) -> None:
        _ScaleProcessor.events.append(("close", self._cfg.outputs[0]))


def test_camera_isp_is_resolved_during_construction(caplog, monkeypatch):
    """Authored, explicit, and deprecated ISP configurations are ready before physics or renderer initialization."""
    pytest.importorskip("isaaclab_newton")
    pytest.importorskip("newton")
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg
    from isaaclab_ppisp import PpispCfg, PpispProcessorCfg

    from pxr import Sdf, UsdGeom

    from isaaclab.renderers import RendererCfg
    from isaaclab.sensors.camera.camera_exposure import has_neutral_exposure

    sim_cfg = sim_utils.SimulationCfg(device="cpu", physics=NewtonCfg())
    with sim_utils.build_simulation_context(sim_cfg=sim_cfg) as sim:
        prim = UsdGeom.Camera.Define(sim.stage, "/World/AuthoredCamera").GetPrim()
        prim.CreateAttribute("ppisp:responsivity", Sdf.ValueTypeNames.Float).Set(3.0)
        prim.CreateAttribute("exposure", Sdf.ValueTypeNames.Float).Set(2.0)
        cfg = CameraCfg(
            prim_path="/World/AuthoredCamera", width=16, height=16, data_types=["rgb"], spawn=None,
            renderer_cfg=NewtonWarpRendererCfg(),
            tensor_processors=[PpispProcessorCfg(isp_cfg=CameraISPMode.AUTO_CAMERA)],
        )  # fmt: skip
        authored = instantiate(cfg, sim)
        with pytest.warns(FutureWarning, match="isp_cfg is deprecated"):
            spawned = instantiate(replace(
                cfg, prim_path="/World/SpawnedCamera", spawn=_SPAWN, tensor_processors=[],
                isp_cfg=PpispCfg(inputs={"exposureOffset": 2.0}),
            ), sim)  # fmt: skip
        without_isp = instantiate(replace(cfg, prim_path="/World/PlainCamera", spawn=_SPAWN), sim)
        # Deprecated discovery that finds no PPISP attributes leaves the camera's exposure unchanged.
        plain = UsdGeom.Camera.Define(sim.stage, "/World/DiscoveredPlainCamera").GetPrim()
        plain.CreateAttribute("exposure", Sdf.ValueTypeNames.Float).Set(2.0)
        with pytest.warns(FutureWarning, match="isp_cfg is deprecated"):
            discovered_plain = instantiate(replace(
                cfg, prim_path="/World/DiscoveredPlainCamera", tensor_processors=[], isp_cfg=CameraISPMode.AUTO_CAMERA,
            ), sim)  # fmt: skip
        rebuilt = instantiate(spawned.cfg, sim)
        # OVRTX applies the camera's exposure, so there the deprecated path neutralizes it. The renderer
        # itself is not needed to author the camera.
        with monkeypatch.context() as patched, pytest.warns(FutureWarning, match="isp_cfg is deprecated"):
            patched.setattr(
                type(sim), "get_or_create_backend", lambda self, cfg: SimpleNamespace(cleanup=lambda render_data: None)
            )
            rtx = instantiate(replace(
                cfg, prim_path="/World/RtxCamera", spawn=_SPAWN, tensor_processors=[],
                isp_cfg=PpispCfg(inputs={"exposureOffset": 2.0}), renderer_cfg=RendererCfg(renderer_type="ovrtx"),
            ), sim)  # fmt: skip
        # isp_cfg next to a PpispProcessorCfg would run PPISP twice, so camera construction rejects it.
        with pytest.warns(FutureWarning, match="isp_cfg is deprecated"), pytest.raises(ValueError, match="twice"):
            instantiate(replace(cfg, isp_cfg=PpispCfg()), sim)

        assert authored.cfg.tensor_processors[0].isp_cfg.inputs["responsivity"] == 3.0
        assert spawned.cfg.tensor_processors[0].isp_cfg.inputs["exposureOffset"] == 2.0
        assert spawned.cfg.tensor_processors[0].isp_cfg.inputs["responsivity"] == 1.0
        assert len(rebuilt.cfg.tensor_processors) == 1  # the deprecated value is forwarded once
        assert without_isp.cfg.tensor_processors == []  # discovery found no PPISP attributes
        # Removing a configured processor is reported; the deprecated discovery stays silent, as it was.
        removed = [record.getMessage() for record in caplog.records if "runs without PPISP" in record.getMessage()]
        assert len(removed) == 1 and "/World/PlainCamera" in removed[0]
        assert cfg.tensor_processors[0].isp_cfg is CameraISPMode.AUTO_CAMERA
        assert prim.GetAttribute("exposure").Get() == 2.0  # The default exposure keeps the authored value.
        # Newton applies no camera exposure, so the deprecated path leaves it alone, as it did before.
        assert spawned.cfg.exposure.mode == "default"
        assert not has_neutral_exposure(sim.stage.GetPrimAtPath("/World/SpawnedCamera"))
        assert rtx.cfg.exposure.mode == "neutral"
        assert has_neutral_exposure(sim.stage.GetPrimAtPath("/World/RtxCamera"))
        assert discovered_plain.cfg.exposure.mode == "default" and discovered_plain.cfg.tensor_processors == []
        assert plain.GetAttribute("exposure").Get() == 2.0
        assert all(not camera.is_initialized for camera in (authored, spawned, without_isp))
        # Scene authoring belongs to camera construction, without a second renderer lifecycle.
        assert not hasattr(BaseRenderer, "author_camera")
        assert not hasattr(BaseRenderer, "prepare_cameras")


def test_camera_async_ppisp_supports_explicit_and_legacy_configs(monkeypatch):
    """Both explicit and deprecated PPISP configurations support asynchronous rendering."""
    pytest.importorskip("isaaclab_newton")
    pytest.importorskip("newton")
    pytest.importorskip("isaaclab_ov")
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXRendererCfg
    from isaaclab_ppisp import PpispCfg, PpispProcessorCfg

    from isaaclab.sensors.camera import ExposureCfg

    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(device="cpu", physics=NewtonCfg())) as sim:
        # Construction authors USD and validates configs; this test does not render.
        monkeypatch.setattr(
            type(sim), "get_or_create_backend", lambda self, cfg: SimpleNamespace(cleanup=lambda render_data: None)
        )
        cfg = CameraCfg(
            prim_path="/World/AsyncCamera", width=16, height=16, data_types=["rgb"], spawn=_SPAWN,
            renderer_cfg=OVRTXRendererCfg(async_rendering=True), exposure=ExposureCfg(mode="neutral"),
            tensor_processors=[PpispProcessorCfg(isp_cfg=PpispCfg())],
        )  # fmt: skip
        explicit = instantiate(cfg, sim)
        legacy_cfg = replace(cfg, prim_path="/World/LegacyCamera", tensor_processors=[], isp_cfg=PpispCfg())
        with pytest.warns(FutureWarning, match="isp_cfg is deprecated"):
            legacy = instantiate(legacy_cfg, sim)
        assert len(explicit.cfg.tensor_processors) == len(legacy.cfg.tensor_processors) == 1
        assert explicit.cfg.renderer_cfg.async_rendering and legacy.cfg.renderer_cfg.async_rendering


@contextlib.contextmanager
def _newton_cube_scene(device: str, num_envs: int, **camera_kwargs):
    """Yield the mounted Newton camera, an ``rgb_hdr`` capture function, and their scene."""
    pytest.importorskip("isaaclab_newton")
    pytest.importorskip("newton")
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    sim_cfg = sim_utils.SimulationCfg(
        device=device, gravity=(0.0, 0.0, 0.0), physics=NewtonCfg(solver_cfg=MJWarpSolverCfg())
    )
    with sim_utils.build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene_cfg = InteractiveSceneCfg(num_envs=num_envs, env_spacing=2.0)
        scene_cfg.cube = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cube",
            spawn=sim_utils.CuboidCfg(
                size=(0.3, 0.3, 0.3),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                mass_props=sim_utils.MassCfg(mass=1.0),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            ),
        )
        scene_cfg.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Cube/Camera",
            width=32,
            height=32,
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 2.0), convention="opengl"),
            spawn=PinholeCameraCfg(clipping_range=(0.1, 10.0)),
            renderer_cfg=NewtonWarpRendererCfg(enable_ambient_lighting=False, create_default_light=False),
            **camera_kwargs,
        )
        scene = InteractiveScene(scene_cfg, sim)
        camera = scene["camera"]
        sim.reset()

        def capture() -> np.ndarray:
            sim.step(render=False)
            scene.update(sim.get_physics_dt())
            camera.update(sim.get_physics_dt(), force_recompute=True)
            return camera.data.output["rgb_hdr"].warp.numpy()

        yield camera, capture, scene


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_camera_tensor_processors_chain_and_replace_render_outputs(device):
    """Processors read render outputs and earlier results, and may replace a render output they read."""
    _ScaleProcessor.events.clear()
    _ScaleProcessor.masks.clear()
    # A processor may produce a name the camera cannot render; the next processor consumes it and replaces RGB.
    processors = [
        TensorProcessorCfg(
            func=_ScaleProcessor, inputs=["rgb_hdr"], outputs=["bounding_box_3d"], params={"scale": 0.5}
        ),
        TensorProcessorCfg(
            func=_ScaleProcessor, inputs=["bounding_box_3d"], outputs=["rgb_hdr"], params={"scale": 4.0}
        ),
    ]
    camera_kwargs = dict(
        data_types=["rgb_hdr", "bounding_box_3d"], background_color=(0.25, 0.5, 0.75), tensor_processors=processors
    )
    background = np.array([0.050876088, 0.21404114, 0.52252155])
    with _newton_cube_scene(device, 2, **camera_kwargs) as (camera, capture, scene):
        # Later captures read the new render rather than the published replacement.
        for _ in range(2):
            np.testing.assert_allclose(capture()[:, 0, 0], [2 * background] * 2, atol=1e-6)
        # env_mask reaches each processor once per capture with one flag per environment.
        assert set(camera.data.output) == set(camera.data.info) == {"rgb_hdr", "bounding_box_3d"}
        assert _ScaleProcessor.masks == [[True, True]] * 4
        positions = camera.data.pos_w.torch.clone()
        camera.reset(env_ids=[1])
        assert _ScaleProcessor.events == [("reset", "bounding_box_3d", [1]), ("reset", "rgb_hdr", [1])]

        # A sensor reset precedes the reset event that moves its parent. Only that camera
        # adopts the new pose; ordinary parent motion leaves frozen camera poses unchanged.
        poses = scene["cube"].data.root_link_pose_w.torch.clone()
        poses[:, 2] += 1.0
        scene["cube"].write_root_pose_to_sim_index(root_pose=poses)
        capture()
        positions[1, 2] += 1.0
        torch.testing.assert_close(camera.data.pos_w.torch, positions)
        poses[:, 2] += 1.0
        scene["cube"].write_root_pose_to_sim_index(root_pose=poses)
        capture()
        torch.testing.assert_close(camera.data.pos_w.torch, positions)
        camera.reset()
        camera.set_world_poses(positions[:1], env_ids=[0])
        capture()
        positions[1, 2] += 1.0
        torch.testing.assert_close(camera.data.pos_w.torch, positions)
        _ScaleProcessor.events.clear()
    assert _ScaleProcessor.events == [("close", "bounding_box_3d"), ("close", "rgb_hdr")]


@pytest.mark.parametrize("background", [None, (0.25, 0.5, 0.75)])
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_newton_hdr_background_preserves_unlit_geometry(background, device):
    """HDR misses use linear background color while unlit geometry remains black, including graph replay."""
    expected = (0.0, 0.0, 0.0) if background is None else (0.050876088, 0.21404114, 0.52252155)
    with _newton_cube_scene(device, 1, data_types=["rgb_hdr"], background_color=background) as (_, capture, _):
        for _ in range(2):
            pixels = capture()[0]
            np.testing.assert_allclose(pixels[16, 16], 0.0, atol=1e-6)
            np.testing.assert_allclose(pixels[0, 0], expected, atol=1e-6)


@pytest.mark.parametrize(
    "field_name,deprecated_value",
    [
        ("colorize_semantic_segmentation", False),
        ("colorize_instance_segmentation", False),
        ("semantic_filter", ["class"]),
        ("semantic_segmentation_mapping", {"class:cube": (1, 2, 3, 4)}),
        ("depth_clipping_behavior", "max"),
    ],
)
def test_camera_cfg_forwards_deprecated_fields_to_renderer_cfg(field_name, deprecated_value):
    """Deprecated CameraCfg field is forwarded to renderer_cfg with a warning."""
    kwargs = {
        "height": 64,
        "width": 64,
        "prim_path": "/World/Camera",
        "spawn": _SPAWN,
        "data_types": ["rgb"],
        field_name: deprecated_value,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = CameraCfg(**kwargs)

    deprecation_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any(f"CameraCfg.{field_name}" in str(w.message) for w in deprecation_warnings)
    assert getattr(cfg.renderer_cfg, field_name) == deprecated_value


def test_camera_cfg_default_does_not_warn_or_forward():
    """Default-valued deprecated fields stay silent."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = CameraCfg(
            height=64,
            width=64,
            prim_path="/World/Camera",
            spawn=_SPAWN,
            data_types=["rgb"],
        )

    deprecation_warnings = [
        w for w in caught if issubclass(w.category, DeprecationWarning) and "CameraCfg." in str(w.message)
    ]
    assert deprecation_warnings == []
    assert cfg.renderer_cfg.colorize_semantic_segmentation is True


def test_camera_cfg_copy_does_not_reforward_deprecated_fields():
    """Copying a cfg (as ``SensorBase`` does) keeps a renderer_cfg value set after forwarding."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        cfg = CameraCfg(
            height=64,
            width=64,
            prim_path="/World/Camera",
            spawn=_SPAWN,
            data_types=["rgb"],
            colorize_semantic_segmentation=False,
        )
    cfg.renderer_cfg.colorize_semantic_segmentation = True

    assert clone(cfg).renderer_cfg.colorize_semantic_segmentation is True


def test_tiled_camera_cfg_does_not_forward_deprecated_fields():
    """TiledCameraCfg skips CameraCfg's per-field forwarder."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = TiledCameraCfg(
            height=64,
            width=64,
            prim_path="/World/Camera",
            spawn=_SPAWN,
            data_types=["rgb"],
            colorize_semantic_segmentation=False,
        )

    tiled_warnings = [
        w for w in caught if issubclass(w.category, DeprecationWarning) and "TiledCameraCfg" in str(w.message)
    ]
    assert tiled_warnings

    field_warnings = [
        w for w in caught if issubclass(w.category, DeprecationWarning) and "CameraCfg.colorize_" in str(w.message)
    ]
    assert field_warnings == []

    assert cfg.renderer_cfg.colorize_semantic_segmentation is True


def test_newton_warp_supported_output_types_key_set():
    """Newton renderer and config publish one shared output contract."""
    pytest.importorskip("isaaclab_newton")
    pytest.importorskip("newton")
    from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer
    from isaaclab_newton.renderers.newton_warp_renderer_cfg import NewtonWarpRendererCfg

    renderer = NewtonWarpRenderer.__new__(NewtonWarpRenderer)
    renderer.cfg = NewtonWarpRendererCfg()
    specs = renderer.supported_output_types()

    assert specs == renderer.cfg.supported_output_types()
    assert set(specs.keys()) == {
        RenderBufferKind.RGB,
        RenderBufferKind.RGBA,
        RenderBufferKind.RGB_HDR,
        RenderBufferKind.ALBEDO,
        RenderBufferKind.DEPTH,
        RenderBufferKind.DISTANCE_TO_CAMERA,
        RenderBufferKind.DISTANCE_TO_IMAGE_PLANE,
        RenderBufferKind.NORMALS,
        RenderBufferKind.SEMANTIC_SEGMENTATION,
        RenderBufferKind.INSTANCE_SEGMENTATION,
    }
    assert specs[RenderBufferKind.RGB_HDR] == RenderBufferSpec(3, wp.float32)


def test_camera_cfg_validates_render_settings_and_outputs():
    """Camera config validation rejects malformed settings and unsupported outputs before startup."""
    pytest.importorskip("isaaclab_newton")
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    def make_cfg(data_type: str, *processors: TensorProcessorCfg) -> CameraCfg:
        return CameraCfg(
            height=64,
            width=64,
            prim_path="/World/Camera",
            spawn=_SPAWN,
            data_types=[data_type],
            renderer_cfg=NewtonWarpRendererCfg(),
            tensor_processors=list(processors),
        )

    def processor(source: str, output: str) -> TensorProcessorCfg:
        return TensorProcessorCfg(func=_ScaleProcessor, inputs=[source], outputs=[output])

    validate(make_cfg("rgb_hdr"))
    with pytest.raises(ValueError, match="simple_shading_full_mdl"):
        validate(make_cfg("simple_shading_full_mdl"))
    # Processor outputs are not requested from the renderer, but processor inputs are.
    validate(make_cfg("half", processor("rgb_hdr", "half")))
    with pytest.raises(ValueError, match="simple_shading_full_mdl"):
        validate(make_cfg("half", processor("simple_shading_full_mdl", "half")))
    # A processor input that no earlier processor produces is reported with the processor's name.
    with pytest.raises(ValueError, match=r"_ScaleProcessor reads \['half'\]"):
        validate(make_cfg("rgb_hdr", processor("half", "quarter"), processor("rgb_hdr", "half")))
    # A bare name is neither a class nor an import string, so it would fail only at the first capture.
    with pytest.raises(ValueError, match="import string"):
        validate(make_cfg("rgb_hdr", TensorProcessorCfg(func="ShadeDepth", inputs=["rgb_hdr"], outputs=["rgb"])))

    cfg = make_cfg("rgb_hdr")
    for setting in (("Int", 100), ["Int", 100]):
        cfg.render_settings = {"omni:rtx:rtpt:spp": setting}
        validate(cfg)
    for setting in ("[Int,100]", ("Int",), (1, 100)):
        cfg.render_settings = {"omni:rtx:rtpt:spp": setting}
        # only a string, which a shell-stripped override leaves, gets the quoting hint
        with pytest.raises(ValueError, match="Camera render setting .omni:rtx:rtpt:spp.") as error:
            validate(cfg)
        assert ("quote the type name" in str(error.value)) == isinstance(setting, str)


def test_camera_processors_allow_async_rendering():
    """Adding a processor requires no opt-in flag for asynchronous rendering."""
    pytest.importorskip("isaaclab_ov")
    from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXRendererCfg

    cfg = CameraCfg(
        height=32,
        width=32,
        prim_path="/World/Camera",
        spawn=_SPAWN,
        data_types=["rgb"],
        renderer_cfg=OVRTXRendererCfg(async_rendering=True),
    )
    cfg.tensor_processors = [TensorProcessorCfg(func=_ScaleProcessor, inputs=["rgb"], outputs=["half"])]
    validate(cfg)


@pytest.mark.parametrize("colorize", [True, False])
def test_newton_warp_segmentation_spec_follows_colorize_flags(colorize):
    """Segmentation specs are RGBA uint8 when colorized, else single-channel int32 (matching RTX)."""
    pytest.importorskip("isaaclab_newton")
    pytest.importorskip("newton")
    from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer
    from isaaclab_newton.renderers.newton_warp_renderer_cfg import NewtonWarpRendererCfg

    renderer = NewtonWarpRenderer.__new__(NewtonWarpRenderer)
    renderer.cfg = NewtonWarpRendererCfg(
        colorize_semantic_segmentation=colorize,
        colorize_instance_segmentation=colorize,
    )
    specs = renderer.supported_output_types()

    expected = RenderBufferSpec(4, wp.uint8) if colorize else RenderBufferSpec(1, wp.int32)
    for kind in (
        RenderBufferKind.SEMANTIC_SEGMENTATION,
        RenderBufferKind.INSTANCE_SEGMENTATION,
    ):
        assert specs[kind] == expected


def test_newton_warp_wraps_requested_rgb_hdr_output():
    """NewtonWarpRenderer wires requested RGB_HDR proxies to the Newton HDR output slot."""
    pytest.importorskip("isaaclab_newton")
    pytest.importorskip("newton")
    wp.init()
    from isaaclab_newton.renderers.newton_warp_renderer import RenderData

    from isaaclab.utils.warp.proxy_array import ProxyArray

    fake_model = SimpleNamespace(world_count=2, device="cpu")
    camera_cfg = CameraCfg(width=4, height=3, prim_path="/World/Camera", spawn=_SPAWN)
    render_data = RenderData(fake_model, SimpleNamespace(cfg=camera_cfg))
    hdr_proxy = ProxyArray(wp.zeros((2, 3, 4, 3), dtype=wp.float32, device="cpu"))

    render_data.set_outputs({str(RenderBufferKind.RGB_HDR): hdr_proxy})

    assert render_data.outputs.hdr_color_image is not None
    assert render_data.get_output(RenderBufferKind.RGB_HDR) is render_data.outputs.hdr_color_image


def _make_camera_cfg(data_types: list[str]) -> CameraCfg:
    return CameraCfg(
        height=8,
        width=16,
        prim_path="/World/Camera",
        spawn=_SPAWN,
        data_types=data_types,
    )


def test_camera_data_allocates_supported_subset_and_aliases_rgb():
    """CameraData allocates the intersection of requested + supported and aliases rgb into rgba."""
    cfg = _make_camera_cfg(["rgb", "rgba", "depth", "instance_segmentation"])
    specs = {
        RenderBufferKind.RGBA: RenderBufferSpec(4, wp.uint8),
        RenderBufferKind.RGB: RenderBufferSpec(3, wp.uint8),
        RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32),
        RenderBufferKind.NORMALS: RenderBufferSpec(3, wp.float32),
    }
    data = CameraData.allocate(
        data_types=cfg.data_types, height=8, width=16, num_views=2, device="cpu", supported_specs=specs
    )

    assert set(data.output.keys()) == {"rgba", "rgb", "depth"}
    assert data.output["rgba"].shape == (2, 8, 16, 4)
    assert data.output["rgba"].dtype == wp.uint8
    assert data.output["depth"].shape == (2, 8, 16, 1)
    assert data.output["depth"].dtype == wp.float32
    assert data.output["rgb"].warp.ptr == data.output["rgba"].warp.ptr
    assert data.image_shape == (8, 16)
    assert data.info == {"rgba": None, "rgb": None, "depth": None}


def test_camera_data_allocate_raises_on_unknown_name():
    """An unknown data_types name raises ValueError naming the offender."""
    supported_specs = {RenderBufferKind.RGBA: RenderBufferSpec(4, wp.uint8)}
    with pytest.raises(ValueError) as exc_info:
        CameraData.allocate(
            data_types=["not_a_real_type"],
            height=4,
            width=4,
            num_views=1,
            device="cpu",
            supported_specs=supported_specs,
        )
    assert "not_a_real_type" in str(exc_info.value)
    assert "RenderBufferKind" in str(exc_info.value)


@pytest.mark.parametrize("track_parent", [True, False], ids=["track_parent", "stored_pose"])
def test_camera_pose_gives_the_poses_of_the_next_capture(track_parent):
    """A renderer that renders a camera before its capture reads the poses that capture will store. A camera that
    tracks its parent takes the view pose in its due environments. Another camera takes it in the environments a reset
    left pending. Every other environment keeps the pose stored in the camera data."""
    from isaaclab.sensors.camera.camera import CameraPose

    # Environments 0 to 3: due and pending, due only, pending only, neither.
    due = wp.array([True, True, False, False], dtype=wp.bool, device="cpu")
    pending = wp.array([True, False, True, False], dtype=wp.bool, device="cpu")
    view_pos = np.array([[float(env), 0.0, 0.0] for env in range(4)], dtype=np.float32)
    stored_pos = view_pos + 10.0
    stored_quat = np.array([[0.0, 0.0, np.sin(env / 4), np.cos(env / 4)] for env in range(4)], dtype=np.float32)
    view = SimpleNamespace(
        get_world_poses=lambda: (
            ProxyArray(wp.array(view_pos, dtype=wp.vec3f, device="cpu")),
            ProxyArray(wp.array(np.tile([0.0, 0.0, 0.0, 1.0], (4, 1)), dtype=wp.quatf, device="cpu")),
        )
    )
    data = SimpleNamespace(
        pos_w=ProxyArray(wp.array(stored_pos, dtype=wp.vec3f, device="cpu")),
        quat_w_world=ProxyArray(wp.array(stored_quat, dtype=wp.quatf, device="cpu")),
    )
    pose = CameraPose(view, track_parent, pending, due, data=data, has_pending=True)

    positions, orientations = (array.numpy() for array in pose.world_poses())

    from_view = [True, True, False, False] if track_parent else [True, False, True, False]
    np.testing.assert_array_equal(positions, np.where(np.array(from_view)[:, None], view_pos, stored_pos))
    stored = ~np.array(from_view)
    np.testing.assert_array_equal(orientations[stored], stored_quat[stored])
