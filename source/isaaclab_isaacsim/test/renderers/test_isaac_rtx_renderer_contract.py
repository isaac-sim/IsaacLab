# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Isaac RTX renderer output contract."""

from __future__ import annotations

import sys
import types
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
import warp as wp
from isaaclab_isaacsim.renderers import RtxMinimalShadingMode, RtxRenderMode

from isaaclab.renderers import RenderBufferKind, RenderBufferSpec
from isaaclab.scene_data import SceneDataFormat
from isaaclab.sim import SimulationContext
from isaaclab.utils.renderers import ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING


def _install_omni_stubs(monkeypatch):
    sim = SimpleNamespace(stage=object(), device="cpu", get_scene_data_provider=MagicMock())
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    omni_module = sys.modules.get("omni", types.ModuleType("omni"))
    replicator_module = types.ModuleType("omni.replicator")
    replicator_core_module = types.ModuleType("omni.replicator.core")
    syntheticdata_module = types.ModuleType("omni.syntheticdata")
    usd_module = MagicMock()

    monkeypatch.setitem(sys.modules, "omni", omni_module)
    monkeypatch.setitem(sys.modules, "omni.replicator", replicator_module)
    monkeypatch.setitem(sys.modules, "omni.replicator.core", replicator_core_module)
    monkeypatch.setitem(sys.modules, "omni.syntheticdata", syntheticdata_module)
    monkeypatch.setitem(sys.modules, "omni.usd", usd_module)
    monkeypatch.setitem(sys.modules, "usdrt", MagicMock())
    monkeypatch.setitem(sys.modules, "usdrt.hierarchy", MagicMock())
    monkeypatch.setattr(omni_module, "replicator", replicator_module, raising=False)
    monkeypatch.setattr(omni_module, "syntheticdata", syntheticdata_module, raising=False)
    monkeypatch.setattr(omni_module, "usd", usd_module, raising=False)
    monkeypatch.setattr(replicator_module, "core", replicator_core_module, raising=False)

    return replicator_core_module, syntheticdata_module


def test_isaac_rtx_supported_output_types_include_rgb_hdr(monkeypatch):
    """Isaac RTX advertises HDR, albedo, and simple-shading outputs."""
    _install_omni_stubs(monkeypatch)
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer import IsaacRtxRenderer
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg

    renderer = IsaacRtxRenderer.__new__(IsaacRtxRenderer)
    renderer.cfg = IsaacRtxRendererCfg()
    specs = renderer.supported_output_types()

    assert specs[RenderBufferKind.RGB_HDR] == RenderBufferSpec(3, wp.float32)
    supported_outputs = [
        RenderBufferKind.ALBEDO,
        RenderBufferKind.SIMPLE_SHADING_CONSTANT_DIFFUSE,
        RenderBufferKind.SIMPLE_SHADING_DIFFUSE_MDL,
        RenderBufferKind.SIMPLE_SHADING_FULL_MDL,
    ]
    assert all(kind in specs for kind in supported_outputs)


def test_native_fabric_geometry_needs_no_separate_publication(monkeypatch):
    """Native Fabric destinations stay untouched when no direct geometry write is pending."""
    _install_omni_stubs(monkeypatch)
    from isaaclab_isaacsim.renderers.fabric import FabricBackend

    provider = SimpleNamespace(
        backend=SimpleNamespace(
            native_transform_formats=(SceneDataFormat.FabricMatrix44,),
            geometry_publication_pending=False,
            get_geometry_batches=MagicMock(),
        ),
        get_geometry_points=MagicMock(),
    )
    FabricBackend.__new__(FabricBackend).update_geometries(provider, 0)
    provider.backend.get_geometry_batches.assert_not_called()
    provider.get_geometry_points.assert_not_called()


@pytest.mark.kitless
def test_pending_native_geometry_publishes_localized_points(monkeypatch):
    """A pending direct write publishes destination points in each prim's live Fabric local frame."""
    _install_omni_stubs(monkeypatch)
    from isaaclab_isaacsim.renderers import fabric as fabric_module

    from pxr import Gf

    # The destination rotates 90 degrees about Z and translates by (10, 0, 5).
    world_matrix = Gf.Matrix4d(0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 0.0, 5.0, 1.0)
    prim = MagicMock()
    prim.HasAttribute.return_value = True
    prim.GetAttribute.return_value.Get.return_value = world_matrix
    stage = MagicMock()
    stage.GetPrimAtPath.return_value = prim

    class _FakeDestination:
        def __init__(self):
            self.rows = [[(0.0, 0.0, 0.0)]]

        def __getitem__(self, group):
            return self.rows[group]

    points = _FakeDestination()
    output = SimpleNamespace(points=points)
    writes = iter(((10.0, 1.0, 5.0), (10.0, 2.0, 5.0)))

    def _write_geometry(output, offsets):
        output.points[0][0] = next(writes)

    provider = SimpleNamespace(
        backend=SimpleNamespace(
            native_transform_formats=(SceneDataFormat.FabricMatrix44,),
            geometry_publication_pending=True,
            geometry_publication_available=True,
            geometry_timestamp=1,
            get_geometry_batches=MagicMock(return_value=[(object(), {"/World/soft/mesh": (0, 1)})]),
        ),
        get_geometry_points=MagicMock(side_effect=_write_geometry),
    )
    selection = MagicMock()
    selection.PrepareForReuse.return_value = False
    fabric = fabric_module.FabricBackend.__new__(fabric_module.FabricBackend)
    fabric.device = "cpu"
    fabric.stage = stage
    fabric.usd_stage = MagicMock()
    fabric.hierarchy = MagicMock()
    fabric._geometry_bindings = [
        ((selection, MagicMock()), 1, SimpleNamespace(data=output, timestamp=0), {"/World/soft/mesh": 0}, 0)
    ]

    def _launch(kernel, dim, inputs, device):
        points, counts, linear, translation, stride = inputs
        counts, linear, translation = counts.numpy(), linear.numpy(), translation.numpy()
        for thread in range(dim):
            group, index = divmod(thread, int(stride))
            if index < counts[group]:
                position = np.array(points[group][index], dtype=np.float64)
                matrix = linear[group * 9 : group * 9 + 9].reshape(3, 3)
                points[group][index] = tuple(matrix @ position + translation[group])

    launch = MagicMock(side_effect=_launch)
    monkeypatch.setattr(fabric_module.wp, "launch", launch)

    fabric.update_geometries(provider, 0)

    np.testing.assert_allclose(points.rows[0][0], (1.0, 0.0, 0.0), atol=1e-6)
    assert launch.call_count == 1
    provider.backend.get_geometry_batches.assert_called_once_with()
    provider.get_geometry_points.assert_called_once()
    fabric.usd_stage.GetPrimAtPath.assert_not_called()
    assert provider.backend.geometry_publication_pending is False

    # A second direct write between steps is republished on the following frame.
    provider.backend.geometry_timestamp = 2
    provider.backend.geometry_publication_pending = True
    fabric.update_geometries(provider, 1)

    np.testing.assert_allclose(points.rows[0][0], (2.0, 0.0, 0.0), atol=1e-6)
    assert launch.call_count == 2
    assert provider.backend.get_geometry_batches.call_count == 2
    assert provider.get_geometry_points.call_count == 2
    assert provider.backend.geometry_publication_pending is False


@pytest.mark.kitless
def test_pending_native_geometry_without_declared_geometry_keeps_native_path(monkeypatch):
    """Standalone scenes without clone-plan geometry drop the request instead of publishing."""
    _install_omni_stubs(monkeypatch)
    from isaaclab_isaacsim.renderers import fabric as fabric_module

    provider = SimpleNamespace(
        backend=SimpleNamespace(
            native_transform_formats=(SceneDataFormat.FabricMatrix44,),
            geometry_publication_pending=True,
            geometry_publication_available=False,
            get_geometry_batches=MagicMock(),
        ),
        get_geometry_points=MagicMock(),
    )
    fabric_module.FabricBackend.__new__(fabric_module.FabricBackend).update_geometries(provider, 0)

    provider.backend.get_geometry_batches.assert_not_called()
    provider.get_geometry_points.assert_not_called()
    assert provider.backend.geometry_publication_pending is False


@pytest.mark.kitless
def test_render_data_preserves_positional_intrinsic_stage(monkeypatch):
    """The eighth positional argument remains the stage used for calibration cleanup."""
    _install_omni_stubs(monkeypatch)
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer import IsaacRtxRenderData

    stage = object()
    render_data = IsaacRtxRenderData({}, None, None, None, {}, None, "row", stage)
    assert render_data.intrinsic_stage is stage


@pytest.mark.kitless
@pytest.mark.parametrize("retain_tag", [False, True], ids=["removed", "removal-failed"])
def test_calibration_tags_reuse_only_after_complete_cleanup(monkeypatch, retain_tag):
    """Live owners stay isolated; any surviving tag prevents reuse of its name."""
    _install_omni_stubs(monkeypatch)
    import isaaclab_isaacsim.renderers.isaac_rtx_renderer as rtx_renderer

    from pxr import Sdf, Usd, UsdGeom

    import isaaclab.sim.utils.stage as stage_utils

    # Use real USD prims for attribute lifetime. Only Fabric selection and the
    # injected RemoveProperty failure need stand-ins; no GPU or Kit is involved.
    stage = Usd.Stage.CreateInMemory()
    paths = ["/CameraA", "/CameraB"]
    for path in paths:
        UsdGeom.Camera.Define(stage, path)

    # Fabric accepts tokens with numeric namespace components; USD does not.
    # Translate those tokens for the USD-backed attribute store.
    prims = {}
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        proxy = MagicMock(wraps=prim)
        for method in ("CreateAttribute", "GetAttribute", "HasAttribute", "RemoveProperty"):
            getattr(proxy, method).side_effect = lambda name, *args, operation=getattr(prim, method): operation(
                name.replace(":", "_"), *args
            )
        prims[path] = proxy
    fabric_stage = SimpleNamespace(
        GetPrimAtPath=prims.__getitem__,
        SelectPrims=MagicMock(return_value=SimpleNamespace(GetCount=lambda: len(paths))),
    )
    monkeypatch.setattr(sys.modules["usdrt"], "Sdf", Sdf)
    monkeypatch.setattr(stage_utils, "get_current_stage", lambda fabric=False: fabric_stage if fabric else stage)
    spec = SimpleNamespace(camera_prim_paths=paths, device="cpu")
    renderer = rtx_renderer.IsaacRtxRenderer.__new__(rtx_renderer.IsaacRtxRenderer)
    first = rtx_renderer.IsaacRtxRenderData({}, MagicMock(), spec=spec)
    live = rtx_renderer.IsaacRtxRenderData({}, MagicMock(), spec=spec)
    first_tag = first.intrinsic_row_attribute
    live_tag = live.intrinsic_row_attribute
    assert first_tag != live_tag

    if retain_tag:
        # Leave a tag on the first prim, while removal on the last prim succeeds.
        # Cleanup must check every prim rather than only the last removal result.
        prims[paths[0]].RemoveProperty.side_effect = None
        prims[paths[0]].RemoveProperty.return_value = False
    renderer.cleanup(first)
    assert prims[paths[0]].HasAttribute(first_tag) == retain_tag
    assert not prims[paths[1]].HasAttribute(first_tag)
    assert all(prims[path].HasAttribute(live_tag) for path in paths)

    replacement = rtx_renderer.IsaacRtxRenderData({}, MagicMock(), spec=spec)
    replacement_tag = replacement.intrinsic_row_attribute
    assert replacement_tag != live_tag
    assert (replacement_tag == first_tag) == (not retain_tag)
    assert all(prims[path].GetAttribute(live_tag).Get() == row for row, path in enumerate(paths))
    assert all(prims[path].GetAttribute(replacement_tag).Get() == row for row, path in enumerate(paths))

    prims[paths[0]].RemoveProperty.side_effect = lambda name: stage.GetPrimAtPath(paths[0]).RemoveProperty(
        name.replace(":", "_")
    )
    renderer.cleanup(replacement)
    renderer.cleanup(live)


def test_create_render_data_uses_unique_sdf_safe_render_product_name(monkeypatch):
    """Each tiled render product gets a fresh ``rp_<uuid4.hex>`` name.

    Unique names avoid collisions across concurrent tiled cameras and sequential
    create/destroy cycles in one Kit process (e.g. ``simple_shading_*`` pytest).
    uuid4 provides 122 random bits, so birthday-paradox collision chance among n
    names is ~n^2 / 2^123 — negligible for Isaac Lab workloads.
    """
    replicator_core_module, syntheticdata_module = _install_omni_stubs(monkeypatch)
    monkeypatch.setattr(syntheticdata_module, "SyntheticData", MagicMock(), raising=False)

    import isaaclab_isaacsim.renderers.isaac_rtx_renderer as rtx_renderer
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg

    from pxr import Sdf, UsdGeom

    import isaaclab.sim.utils.stage as stage_utils

    # Stub Kit settings / stage so create_render_data can run without Isaac Sim.
    # has_gui=False keeps the depth-only color-render branch inactive for rgb cameras.
    settings = MagicMock()
    settings.get.return_value = False
    stage = MagicMock()
    stage.SelectPrims.return_value.GetCount.return_value = 1
    # Pass the Camera prim check that gates render-product creation.
    stage.GetPrimAtPath.return_value.IsA.side_effect = lambda typ: typ is UsdGeom.Camera

    # Capture the ``name=`` kwarg passed to Replicator; the returned HydraTexture
    # and annotator registry only need to exist so create_render_data can finish.
    rp = MagicMock()
    rp.path = "/Render/rp_test"
    create_tiled = MagicMock(return_value=rp)
    annotator = MagicMock()
    registry = MagicMock()
    registry.get_annotator.return_value = annotator
    replicator_core_module.create = SimpleNamespace(render_product_tiled=create_tiled)
    replicator_core_module.AnnotatorRegistry = registry

    # Minimal CameraRenderSpec: one rgb tiled camera is enough to exercise naming.
    spec = SimpleNamespace(
        camera_prim_paths=["/World/envs/env_0/Camera"],
        device="cpu",
        cfg=SimpleNamespace(
            data_types=["rgb"],
            width=64,
            height=64,
            isp_cfg=None,
            render_settings={},
            colorize_semantic_segmentation=False,
            colorize_instance_segmentation=False,
            colorize_instance_id_segmentation=False,
        ),
    )
    renderer = rtx_renderer.IsaacRtxRenderer.__new__(rtx_renderer.IsaacRtxRenderer)
    renderer.cfg = IsaacRtxRendererCfg()

    # Create many products with the same spec: names must still all differ (the
    # sequential simple_shading_* / multi-camera collision case this fix targets).
    num_names = 256
    names: list[str] = []
    with (
        patch.object(rtx_renderer, "get_settings_manager", return_value=settings),
        patch.object(stage_utils, "get_current_stage", return_value=stage),
        patch.object(rtx_renderer.Usd, "EditContext", return_value=nullcontext()),
    ):
        for _ in range(num_names):
            render_data = renderer.create_render_data(spec)
            names.append(create_tiled.call_args.kwargs["name"])
            renderer.cleanup(render_data)

    # Every call must mint a distinct name — a reused default was the original bug.
    assert len(set(names)) == num_names
    for name in names:
        # Contract: ``rp_`` + uuid4().hex so the token is a valid USD identifier
        # (no hyphens) and cannot collide with path-derived names.
        assert name.startswith("rp_")
        hex_part = name.removeprefix("rp_")
        # uuid4().hex is 32 lowercase hex digits (128 bits; 122 of them random).
        assert len(hex_part) == 32
        assert all(c in "0123456789abcdef" for c in hex_part)
        # Replicator builds a USD prim from this name; reject illegal identifiers.
        assert Sdf.Path.IsValidIdentifier(name)
        assert Sdf.Path.IsValidPathString(f"/Render/{name}")


@pytest.mark.parametrize(
    ("data_types", "configured_mode", "shading_mode", "expected_mode", "expected_shading_mode"),
    [
        (
            ["simple_shading_constant_diffuse"],
            RtxRenderMode.REAL_TIME_PATH_TRACING,
            RtxMinimalShadingMode.FULL_MDL,
            "Minimal",
            1,
        ),
        (["simple_shading_diffuse_mdl"], RtxRenderMode.MINIMAL, RtxMinimalShadingMode.FULL_MDL, "Minimal", 2),
        (
            ["simple_shading_full_mdl"],
            RtxRenderMode.REAL_TIME_PATH_TRACING,
            RtxMinimalShadingMode.CONSTANT_DIFFUSE,
            "Minimal",
            3,
        ),
        (
            ["rgb", "simple_shading_full_mdl"],
            RtxRenderMode.REAL_TIME_PATH_TRACING,
            RtxMinimalShadingMode.DIFFUSE_MDL,
            "Minimal",
            3,
        ),
        (
            ["rgba", "simple_shading_constant_diffuse"],
            RtxRenderMode.REAL_TIME_PATH_TRACING,
            RtxMinimalShadingMode.FULL_MDL,
            "Minimal",
            1,
        ),
        (["rgb"], RtxRenderMode.MINIMAL, RtxMinimalShadingMode.CONSTANT_DIFFUSE, "Minimal", 1),
        (["depth"], RtxRenderMode.MINIMAL, RtxMinimalShadingMode.DIFFUSE_MDL, "Minimal", 2),
        (["rgb"], RtxRenderMode.REAL_TIME_PATH_TRACING, RtxMinimalShadingMode.FULL_MDL, "RealTimePathTracing", 3),
    ],
)
def test_simple_shading_configures_its_render_product(
    monkeypatch, data_types, configured_mode, shading_mode, expected_mode, expected_shading_mode
):
    """Simple-shading shortcuts override mode and shading after attachment without global changes."""
    replicator_core_module, syntheticdata_module = _install_omni_stubs(monkeypatch)
    monkeypatch.setattr(syntheticdata_module, "SyntheticData", MagicMock(), raising=False)

    import isaaclab_isaacsim.renderers.isaac_rtx_renderer as rtx_renderer
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg

    from pxr import Sdf, UsdGeom

    import isaaclab.sim.utils.stage as stage_utils

    values = {"/isaaclab/has_gui": False}
    settings = MagicMock()
    settings.get.side_effect = values.get
    settings.set.side_effect = values.__setitem__

    rp = MagicMock()
    rp.path = "/Render/OmniverseKit/HydraTextures/rp_test"

    # Record the authored attributes per name; one mock per attribute keeps their ``Set`` calls
    # distinguishable.
    authored_attributes: dict[str, MagicMock] = {}
    operation_order = []

    def _create_attribute(name, value_type):
        operation_order.append("settings")
        attribute = MagicMock(value_type=value_type)
        authored_attributes[name] = attribute
        return attribute

    render_product_prim = MagicMock()
    render_product_prim.IsValid.return_value = True
    render_product_prim.CreateAttribute.side_effect = _create_attribute

    camera_prim = MagicMock()
    camera_prim.IsA.side_effect = lambda typ: typ is UsdGeom.Camera

    stage = MagicMock()
    stage.SelectPrims.return_value.GetCount.return_value = 1
    stage.GetPrimAtPath.side_effect = lambda path: render_product_prim if path == rp.path else camera_prim

    annotator = MagicMock()
    annotator.attach.side_effect = lambda *_args: operation_order.append("attach")
    registry = MagicMock()
    registry.get_annotator.return_value = annotator
    replicator_core_module.create = SimpleNamespace(render_product_tiled=MagicMock(return_value=rp))
    replicator_core_module.AnnotatorRegistry = registry

    spec = SimpleNamespace(
        camera_prim_paths=["/World/envs/env_0/Camera"],
        device="cpu",
        cfg=SimpleNamespace(
            data_types=data_types,
            width=64,
            height=64,
            isp_cfg=None,
            render_settings={},
            colorize_semantic_segmentation=False,
            colorize_instance_segmentation=False,
            colorize_instance_id_segmentation=False,
        ),
    )
    renderer = rtx_renderer.IsaacRtxRenderer.__new__(rtx_renderer.IsaacRtxRenderer)
    renderer.cfg = IsaacRtxRendererCfg()
    spec.cfg.render_settings = {"omni:rtx:quality": ("Int", 0)}
    IsaacRtxRendererCfg.apply_render_mode(spec.cfg, configured_mode)
    IsaacRtxRendererCfg.apply_minimal_shading_mode(spec.cfg, shading_mode)

    with (
        patch.object(rtx_renderer, "get_settings_manager", return_value=settings),
        patch.object(stage_utils, "get_current_stage", return_value=stage),
        patch.object(rtx_renderer.Usd, "EditContext", return_value=nullcontext()),
    ):
        render_data = renderer.create_render_data(spec)
        renderer.cleanup(render_data)

    assert operation_order.index("settings") > max(
        index for index, operation in enumerate(operation_order) if operation == "attach"
    )
    stage.GetSessionLayer.assert_called_once()
    assert authored_attributes["omni:rtx:quality"].Set.call_args == call(0)
    assert authored_attributes["omni:rtx:rendermode"].Set.call_args == call(expected_mode)
    assert authored_attributes["omni:rtx:rendermode"].value_type == Sdf.ValueTypeNames.Token
    assert authored_attributes["omni:rtx:minimal:mode"].Set.call_args == call(expected_shading_mode)
    assert authored_attributes["omni:rtx:minimal:mode"].value_type == Sdf.ValueTypeNames.Int

    # Gaussian HDR output needs the same tonemapping policy as the rest of the frame.
    if "rgb_hdr" in data_types:
        settings.set.assert_any_call("/rtx/rtpt/gaussian/skipTonemapping/enabled", False)
        gaussian_attribute = authored_attributes["omni:rtx:gaussian:skipTonemapping:enabled"]
        assert gaussian_attribute.value_type == Sdf.ValueTypeNames.Bool
        assert gaussian_attribute.Set.call_args == call(False)
    else:
        assert "omni:rtx:gaussian:skipTonemapping:enabled" not in authored_attributes
        assert call("/rtx/rtpt/gaussian/skipTonemapping/enabled", False) not in settings.set.call_args_list

    # The shading level must not leak into process-wide state, where the last camera would win.
    global_setting_calls = [
        setting_call
        for setting_call in settings.set.call_args_list
        if setting_call.args and setting_call.args[0] in ("/rtx/minimal/mode", "/rtx/rendermode")
    ]
    assert global_setting_calls == []


@pytest.mark.parametrize(
    ("has_gui", "camera_data_types", "expected_disable_color_render"),
    [
        pytest.param(True, [["depth"]], False, id="gui-keeps-color-rendering"),
        pytest.param(False, [["depth"]], True, id="headless-uses-depth-only-rendering"),
        pytest.param(False, [["rgb"], ["depth"]], False, id="color-then-depth-only-keeps-color-rendering"),
        pytest.param(False, [["depth"], ["rgb"], ["rgb"]], False, id="depth-then-two-color-products"),
    ],
)
def test_depth_only_camera_color_render_setting(monkeypatch, has_gui, camera_data_types, expected_disable_color_render):
    """Depth-only cameras must not disable color rendering for an active GUI or a color camera.

    ``disableColorRender`` is a global RTX setting, so enabling it for a depth-only
    camera also blacks out the viewport and every color camera in the process,
    whichever camera is created first. Headless execution with only depth-only
    cameras should retain the depth-only optimization.
    """
    replicator_core_module, syntheticdata_module = _install_omni_stubs(monkeypatch)
    monkeypatch.setattr(syntheticdata_module, "SyntheticData", MagicMock(), raising=False)

    import isaaclab_isaacsim.renderers.isaac_rtx_renderer as rtx_renderer
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg

    import isaaclab.sim.utils.stage as stage_utils

    values = {"/isaaclab/has_gui": has_gui}
    settings = MagicMock()
    settings.get.side_effect = values.get
    settings.set.side_effect = values.__setitem__

    # Stub Kit services while allowing camera and render-data initialization to succeed.
    stage = MagicMock()
    stage.SelectPrims.return_value.GetCount.return_value = 1
    stage.GetPrimAtPath.return_value.IsA.return_value = True
    rp = MagicMock(path="/Render/rp_test")
    replicator_core_module.create = SimpleNamespace(render_product_tiled=MagicMock(return_value=rp))
    replicator_core_module.AnnotatorRegistry = MagicMock()
    with (
        patch.object(rtx_renderer, "get_settings_manager", return_value=settings),
        patch.object(stage_utils, "get_current_stage", return_value=stage),
        patch.object(rtx_renderer.Usd, "EditContext", return_value=nullcontext()),
        ExitStack() as products,
    ):
        for data_types in camera_data_types:
            renderer = rtx_renderer.IsaacRtxRenderer.__new__(rtx_renderer.IsaacRtxRenderer)
            renderer.cfg = IsaacRtxRendererCfg()
            spec = SimpleNamespace(
                camera_prim_paths=["/World/Camera"],
                device="cpu",
                cfg=SimpleNamespace(data_types=data_types, width=64, height=64, isp_cfg=None, render_settings={}),
            )
            products.callback(renderer.cleanup, renderer.create_render_data(spec))

        assert values["/rtx/sdg/force/disableColorRender"] is expected_disable_color_render
        settings.set.reset_mock()
    if ["rgb"] in camera_data_types:
        settings.set.assert_called_once_with("/rtx/sdg/force/disableColorRender", not has_gui)
    else:
        settings.set.assert_not_called()
    assert values["/rtx/sdg/force/disableColorRender"] is (not has_gui)


_MISSING = object()


def test_init_enables_replicator_before_applying_global_settings(monkeypatch):
    """IsaacRtxRenderer enables Replicator before settings can import its module."""
    _install_omni_stubs(monkeypatch)
    import isaaclab_isaacsim.renderers.isaac_rtx_renderer as rtx_renderer
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg

    call_order = []
    settings = MagicMock()
    settings.get.return_value = False

    def _record_enable(extension_name):
        assert extension_name == "omni.replicator.core"
        call_order.append("enable")

    def _record_global_settings(*_args):
        call_order.append("global_settings")

    with (
        patch.object(rtx_renderer, "get_settings_manager", return_value=settings),
        patch.object(rtx_renderer, "enable_extension", side_effect=_record_enable),
        patch.object(rtx_renderer, "apply_isaac_rtx_global_settings", side_effect=_record_global_settings),
        patch.object(rtx_renderer, "ensure_rtx_hydra_engine_attached"),
    ):
        rtx_renderer.IsaacRtxRenderer(IsaacRtxRendererCfg(), sim=MagicMock())

    assert call_order == ["enable", "global_settings"]


@pytest.mark.parametrize("configured_value", [None, False, True])
def test_init_applies_only_explicit_global_spectator_view_setting(monkeypatch, configured_value):
    """Isaac RTX should preserve launch intent unless the renderer config overrides it."""
    _install_omni_stubs(monkeypatch)
    import isaaclab_isaacsim.renderers.isaac_rtx_renderer as rtx_renderer
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import (
        IsaacRtxRendererCfg,
        IsaacRtxRendererGlobalSettingsCfg,
    )

    settings = MagicMock()
    settings.get.return_value = False
    # The unset case uses the default renderer config, which must preserve the launch setting.
    if configured_value is None:
        cfg = IsaacRtxRendererCfg()
    else:
        cfg = IsaacRtxRendererCfg(
            global_settings=IsaacRtxRendererGlobalSettingsCfg(show_all_partitions_by_default=configured_value)
        )
    with (
        patch.object(rtx_renderer, "get_settings_manager", return_value=settings),
        patch.object(rtx_renderer, "enable_extension"),
        patch.object(rtx_renderer, "ensure_rtx_hydra_engine_attached"),
    ):
        rtx_renderer.IsaacRtxRenderer(cfg, sim=MagicMock())

    spectator_calls = [
        setting_call
        for setting_call in settings.set.call_args_list
        if setting_call.args[0] == ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING
    ]
    expected_calls = (
        [] if configured_value is None else [call(ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING, configured_value)]
    )
    assert spectator_calls == expected_calls


@pytest.mark.parametrize(
    ("stored", "expected_called"),
    [
        pytest.param(True, True, id="deterministic-true-applies-settings"),
        pytest.param(False, False, id="deterministic-false-skips-settings"),
        pytest.param(_MISSING, False, id="deterministic-missing-skips-settings"),
    ],
)
def test_deterministic_flag_gates_rtx_determinism_settings(monkeypatch, stored, expected_called):
    """IsaacRtxRenderer applies RTX determinism settings only when ``/isaaclab/render/deterministic`` is true."""
    _install_omni_stubs(monkeypatch)
    import isaaclab_isaacsim.renderers.isaac_rtx_renderer as rtx_renderer
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg

    # RTX rendering requires cameras to be enabled.
    settings_values = {"/isaaclab/cameras_enabled": True}
    if stored is not _MISSING:
        settings_values["/isaaclab/render/deterministic"] = stored

    settings = MagicMock()
    settings.get.side_effect = settings_values.get
    determinism_mock = MagicMock()

    with (
        patch.object(rtx_renderer, "get_settings_manager", return_value=settings),
        patch.object(rtx_renderer, "enable_extension"),
        patch.object(rtx_renderer, "apply_isaac_rtx_global_settings"),
        patch.object(rtx_renderer, "apply_isaac_rtx_determinism_settings", determinism_mock),
        patch.object(rtx_renderer, "ensure_rtx_hydra_engine_attached"),
    ):
        rtx_renderer.IsaacRtxRenderer(IsaacRtxRendererCfg(), sim=MagicMock())

    assert determinism_mock.called is expected_called
    if expected_called:
        determinism_mock.assert_called_once_with(settings)


@pytest.mark.parametrize(
    ("data_type", "batched"), [("rgba", False), ("normals", True)], ids=["rgba-single", "normals-batch"]
)
def test_render_treats_empty_annotator_frame_as_not_ready(monkeypatch, data_type, batched):
    """An empty warm-up frame should clear its output without slicing or launching a reshape."""
    _install_omni_stubs(monkeypatch)
    import isaaclab_isaacsim.renderers.isaac_rtx_renderer as rtx_renderer
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg

    annotator = MagicMock()
    annotator.get_data.return_value = np.empty((0, 0, 4), dtype=np.uint8)
    output_buffer = MagicMock()
    render_data = SimpleNamespace(
        annotators={data_type: annotator},
        output_data={data_type: SimpleNamespace(warp=output_buffer)},
        spec=SimpleNamespace(
            view_count=1,
            device="cpu",
            cfg=SimpleNamespace(width=64, height=64),
        ),
        renderer_info={},
    )
    renderer = rtx_renderer.IsaacRtxRenderer.__new__(rtx_renderer.IsaacRtxRenderer)
    renderer.cfg = IsaacRtxRendererCfg()

    with (
        patch.object(rtx_renderer, "ensure_isaac_rtx_render_update") as update,
        patch.object(rtx_renderer.wp, "launch") as launch,
    ):
        if batched:
            renderer.render_batch([render_data])
        else:
            renderer.render(render_data)

    update.assert_called_once_with()
    output_buffer.zero_.assert_called_once_with()
    launch.assert_not_called()


@pytest.mark.parametrize(
    ("data_type", "num_channels"),
    [("normals", 3), ("motion_vectors", 2)],
)
def test_render_keeps_leading_channels_of_padded_annotator_tiles(monkeypatch, data_type, num_channels):
    """Four-channel annotator tiles are split per camera, keeping only the output's leading channels."""
    _install_omni_stubs(monkeypatch)
    import isaaclab_isaacsim.renderers.isaac_rtx_renderer as rtx_renderer
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg

    # Four 2x3 cameras tiled on a 2x2 grid; every source value is distinct.
    view_count, height, width = 4, 2, 3
    tiled = np.arange(2 * height * 2 * width * 4, dtype=np.float32).reshape(2 * height, 2 * width, 4)
    annotator = MagicMock()
    annotator.get_data.return_value = tiled
    output_buffer = wp.zeros((view_count, height, width, num_channels), dtype=wp.float32, device="cpu")
    render_data = SimpleNamespace(
        annotators={data_type: annotator},
        output_data={data_type: SimpleNamespace(warp=output_buffer)},
        spec=SimpleNamespace(view_count=view_count, device="cpu", cfg=SimpleNamespace(width=width, height=height)),
        renderer_info={},
    )
    renderer = rtx_renderer.IsaacRtxRenderer.__new__(rtx_renderer.IsaacRtxRenderer)
    renderer.cfg = IsaacRtxRendererCfg()

    with patch.object(rtx_renderer, "ensure_isaac_rtx_render_update"):
        renderer.render(render_data)

    expected = np.stack(
        [
            tiled[row * height : (row + 1) * height, col * width : (col + 1) * width, :num_channels]
            for row in range(2)
            for col in range(2)
        ]
    )
    np.testing.assert_array_equal(output_buffer.numpy(), expected)


@pytest.mark.parametrize(
    "states",
    [
        pytest.param(("no_spec", "no_output"), id="uninitialized"),
        pytest.param(("no_spec", "ready", "no_output", "ready"), id="mixed"),
    ],
)
def test_render_batch_updates_once_before_extracting_ready_cameras(monkeypatch, states):
    """Ready cameras share one RTX update and receive their own annotator pixels."""
    _install_omni_stubs(monkeypatch)
    import isaaclab_isaacsim.renderers.isaac_rtx_renderer as rtx_renderer
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg

    renderer = rtx_renderer.IsaacRtxRenderer.__new__(rtx_renderer.IsaacRtxRenderer)
    renderer.cfg = IsaacRtxRendererCfg()
    operations = MagicMock()
    render_data_list = []
    expected_calls = [call.update()] if "ready" in states else []
    expected_outputs = []
    for index, state in enumerate(states):
        annotator = getattr(operations, f"camera_{index}")
        frame = np.full((1, 1, 4), index + 1, dtype=np.uint8)
        annotator.get_data.return_value = frame
        output_buffer = wp.zeros((1, 1, 1, 4), dtype=wp.uint8, device="cpu")
        render_data_list.append(
            SimpleNamespace(
                annotators={"rgba": annotator},
                output_data=None if state == "no_output" else {"rgba": SimpleNamespace(warp=output_buffer)},
                spec=(
                    None
                    if state == "no_spec"
                    else SimpleNamespace(view_count=1, device="cpu", cfg=SimpleNamespace(width=1, height=1))
                ),
                renderer_info={},
            )
        )
        if state == "ready":
            expected_calls.append(getattr(call, f"camera_{index}").get_data())
            expected_outputs.append((output_buffer, frame[np.newaxis]))

    with patch.object(rtx_renderer, "ensure_isaac_rtx_render_update", operations.update):
        renderer.render_batch(render_data_list)

    assert operations.mock_calls == expected_calls
    for output_buffer, expected in expected_outputs:
        np.testing.assert_array_equal(output_buffer.numpy(), expected)


def test_isaac_rtx_read_output_clears_stale_metadata_and_keeps_seeded_keys(monkeypatch):
    """read_output replaces (not merges): a dropped annotator info resets its info entry, seeded keys persist."""
    _install_omni_stubs(monkeypatch)
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer import IsaacRtxRenderer

    from isaaclab.sensors.camera.camera_data import CameraData

    renderer = IsaacRtxRenderer.__new__(IsaacRtxRenderer)

    # ``camera_data.info`` is seeded with one key per output (mirrors ``camera_data.output``); both start None.
    camera_data = CameraData()
    camera_data.info = {"rgb": None, "semantic_segmentation": None}

    # Frame 1: the segmentation annotator emits metadata, so its info lands in camera_data.info.
    id_to_labels = {"2": {"class": "cartpole"}}
    render_data = SimpleNamespace(renderer_info={"semantic_segmentation": {"idToLabels": id_to_labels}})
    renderer.read_output(render_data, camera_data)
    assert camera_data.info["semantic_segmentation"] == {"idToLabels": id_to_labels}

    # Frame 2: the annotator emits no info (``renderer_info`` value is None or the key is gone).
    render_data = SimpleNamespace(renderer_info={"semantic_segmentation": None})
    renderer.read_output(render_data, camera_data)

    # The stale idToLabels must be cleared, and the seeded keys (rgb, semantic_segmentation) must remain.
    assert camera_data.info == {"rgb": None, "semantic_segmentation": None}


def test_isaac_rtx_publishes_fabric_visual_material_writer(monkeypatch):
    """Isaac RTX exposes the renderer-owned Fabric writer factory."""
    _install_omni_stubs(monkeypatch)
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer import IsaacRtxRenderer
    from isaaclab_isaacsim.renderers.visual_material import FabricVisualMaterialWriter

    assert IsaacRtxRenderer.__new__(IsaacRtxRenderer).visual_material_writer is FabricVisualMaterialWriter
