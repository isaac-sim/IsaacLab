# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for OVRTX clone-plan consumption and OVRTX-side cloning."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from isaaclab.assets import AssetBaseCfg
from isaaclab.cloner import ClonePlan, PrototypeWorldTopology, make_clone_plan
from isaaclab.renderers.camera_render_spec import CameraRenderSpec
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sim import PinholeCameraCfg, SimulationContext, SpawnerCfg

_REQUIRED_MODULES = ("isaaclab_ov", "ovrtx")
_MISSING_MODULES = [module for module in _REQUIRED_MODULES if importlib.util.find_spec(module) is None]

pytestmark = [
    pytest.mark.skipif(
        bool(_MISSING_MODULES),
        reason=f"requires optional modules: {', '.join(_MISSING_MODULES)}",
    ),
    pytest.mark.ov,
]

if not _MISSING_MODULES:
    from isaaclab_ov.cloner import (  # noqa: E402
        OvrtxReplicateContext,
        OvstageReplicateContext,
        ovrtx_replicate,
        ovstage_replicate,
    )
    from isaaclab_ov.renderers import OVRTXRendererCfg  # noqa: E402
    from isaaclab_ov.renderers import ovrtx_renderer as ovrtx_renderer_module  # noqa: E402
    from isaaclab_ov.renderers.ovrtx_renderer import (  # noqa: E402
        OVRTXBackend,
        OVRTXRenderer,
        _resolve_env_light_partitions,
    )

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402
else:
    OVRTXRenderer = None
    ovrtx_renderer_module = None
    OVRTXRendererCfg = None
    Gf = None
    Sdf = None
    Usd = None
    UsdGeom = None
    UsdLux = None
    UsdShade = None


_PRE_OVRTX_STAGE_FILE = "pre_ovrtx_renderer_stage.usdc"
_OVRTX_STAGE_FILE = "ovrtx_renderer_stage.usdc"


def _make_multi_env_stage(num_envs: int, env_template: str = "/World/envs/env_{}") -> Usd.Stage:
    """Build an in-memory stage with distinguishable content per environment."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/envs")

    for env_idx in range(num_envs):
        env_path = env_template.format(env_idx)
        UsdGeom.Xform.Define(stage, env_path)
        UsdGeom.Xform.Define(stage, f"{env_path}/Robot")
        UsdGeom.Xform.Define(stage, f"{env_path}/Object_env{env_idx}_only")
        UsdGeom.Camera.Define(stage, f"{env_path}/Camera")

    return stage


@pytest.fixture(autouse=True)
def _simulation(monkeypatch):
    sdp = SimpleNamespace(backend=SimpleNamespace(transform_paths=[]), get_geometry_points=lambda: {})
    monkeypatch.setattr(
        SimulationContext, "_instance", SimpleNamespace(device="cpu", get_scene_data_provider=lambda: sdp)
    )


def _make_ovrtx_renderer_without_backend() -> OVRTXRenderer:
    from isaaclab_ov.renderers import OVRTXBackendCfg

    renderer = OVRTXRenderer(OVRTXRendererCfg(), sim=SimulationContext.instance())
    renderer.backend = SimpleNamespace(
        clone_copies=[],
        clone_env_paths=[],
        population_env_paths=[],
        clone_positions=None,
        render_products=set(),
        unrendered={},
        cfg=OVRTXBackendCfg(use_ovstage=False, read_gpu_transforms=False, device="cpu"),
    )
    renderer.scene = renderer.backend
    renderer.backend._usd_files = None
    renderer.backend.populate = OVRTXBackend.populate.__get__(renderer.backend)
    renderer.backend.renderer = SimpleNamespace(
        open_usd=Mock(),
        add_usd_reference_from_string=lambda *args, **kwargs: 1,
        remove_usd=lambda reference: None,
        clone_usd=lambda *args, **kwargs: None,
        write_array_attribute=lambda *args, **kwargs: None,
        write_attribute=lambda *args, **kwargs: None,
    )
    renderer._warp_device = SimpleNamespace(ordinal=0)
    renderer.scene.next_camera_id = 0
    return renderer


def _make_camera_render_spec(num_envs: int = 1, device: str = "cpu") -> CameraRenderSpec:
    spawn = PinholeCameraCfg(
        focal_length=24.0,
        focus_distance=400.0,
        horizontal_aperture=20.955,
        clipping_range=(0.1, 1.0e5),
    )
    cfg = CameraCfg(
        height=8,
        width=16,
        prim_path="/World/envs/env_0/Camera",
        spawn=spawn,
        data_types=["rgb"],
    )
    camera_paths = tuple(f"/World/envs/env_{env_idx}/Camera" for env_idx in range(num_envs))
    return CameraRenderSpec(
        cfg=cfg, device=device, num_instances=num_envs, camera_prim_paths=camera_paths, view_count=num_envs
    )


def _prepare_clones(renderer, plan, stage, routed=None):
    if renderer.backend.cfg.use_ovstage:
        from isaaclab_ov.stage import OvstageBackendCfg

        renderer.scene = SimpleNamespace(cfg=OvstageBackendCfg(scene_key=renderer.backend.cfg))
    sim = SimpleNamespace(stage=stage, _backend_registry=[(renderer.scene.cfg, renderer.scene)])
    sim.get_backends = SimulationContext.get_backends.__get__(sim)
    routed = tuple(range(len(plan.asset_cfgs))) if routed is None else routed
    context = OvstageReplicateContext if renderer.backend.cfg.use_ovstage else OvrtxReplicateContext
    context(sim).replicate(plan, routed)


@pytest.mark.parametrize(
    "use_ovstage, names, worlds, weights, copies",
    [
        pytest.param(False, ("",), ((0,),), (1,), [(0, "", [1, 2, 3])], id="environment-roots"),
        pytest.param(
            True,
            ("/Robot", "/Object", "/Light", "/Robot/Camera"),
            ((3, 0, 2), (3, 0, 1)),
            (1, 3),
            [(0, "/Robot", [1, 2, 3]), (1, "/Object", [2, 3])],
            id="nested-assets",
        ),
    ],
)
def test_native_replication_applies_compositions_then_positions(
    monkeypatch, use_ovstage, names, worlds, weights, copies
):
    """Native replication gates hierarchy preparation before copies and placement."""
    renderer = _make_ovrtx_renderer_without_backend()
    renderer.backend.cfg.use_ovstage = use_ovstage
    positions = np.array([[0, 0, 0], [2, -1, 0.5], [-3, 4, 1.5], [5, 2, 0]], dtype=np.float32)
    assets = tuple(AssetBaseCfg(prim_path="/World/envs/env_[^/]+" + name) for name in names)
    plan = make_clone_plan(assets, worlds, 4, weights=weights, positions=positions)
    stage = Usd.Stage.CreateInMemory()
    for world in range(2):
        for name in names:
            stage.DefinePrim(f"/World/envs/env_{world}{name}", "Xform")
    _prepare_clones(renderer, plan, stage)
    native = Mock()
    backend = renderer.scene
    if use_ovstage:
        import ovstage

        paths = Mock()
        paths.create_path_list_from_strings.return_value = "env_paths"
        native.query_from_path_list.return_value = contextlib.nullcontext("env_query")
        monkeypatch.setattr("isaaclab_ov.stage.xform_tensor_from_numpy", lambda value: value)
        ovstage_replicate(
            native, paths, backend.clone_copies, backend.clone_env_paths, backend.clone_positions, ordinal=3
        )
        native.compute_hierarchy.assert_called_once_with(
            input_ordinal=3, output_ordinal=3, model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL
        )
        paths.create_path_list_from_strings.assert_called_once_with(backend.clone_env_paths)
        paths.destroy_path_list.assert_called_once_with("env_paths")
        actual = native.write_attribute.call_args.kwargs["tensors"]
        assert native.write_attribute.call_args.args == ("env_query", "omni:xform")
        assert native.write_attribute.call_args.kwargs["ordinal"] == 3
        clone_calls = native.clone.call_args_list
    else:
        ovrtx_replicate(native, backend.clone_copies, backend.clone_env_paths, backend.clone_positions)
        actual_paths, attribute, actual = native.write_attribute.call_args.args
        assert actual_paths == backend.clone_env_paths
        assert attribute == "omni:xform"
        clone_calls = native.clone_usd.call_args_list
    assert clone_calls == [
        call(
            f"/World/envs/env_{world}{suffix}",
            [f"/World/envs/env_{target}{suffix}" for target in targets],
            **({"ordinal": 3} if use_ovstage else {}),
        )
        for world, suffix, targets in copies
    ]
    calls = [
        method[0]
        for method in native.method_calls
        if method[0] in {"compute_hierarchy", "clone", "clone_usd", "write_attribute"}
    ]
    preparation = ["compute_hierarchy"] if use_ovstage else []
    assert calls == preparation + ["clone" if use_ovstage else "clone_usd"] * len(copies) + ["write_attribute"]
    assert backend.clone_env_paths == [f"/World/envs/env_{world}" for world in range(4)]
    expected = np.tile(np.eye(4, dtype=np.float64), (4, 1, 1))
    expected[:, 3, :3] = positions
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("copies", [[], [("/World/Source", [])]], ids=["no-copies", "no-targets"])
def test_ovstage_replication_skips_hierarchy_without_clones(copies):
    """OVStage 0.4 does no hierarchy work when there are no clone destinations."""
    native, paths = Mock(), Mock()
    ovstage_replicate(native, paths, copies, [], ordinal=3)
    native.compute_hierarchy.assert_not_called()
    native.clone.assert_not_called()


@pytest.mark.parametrize("env_template", ["/World/envs/env_{}", "/World/Instances/World_{}"])
def test_object_bindings_preserve_source_and_destination_scales(env_template):
    """Only declared prototype and shared scales reach the body array, independent of namespace."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, f"{env_template.format(0)}/Object").AddScaleOp().Set(Gf.Vec3d(1, 1, 8))
    UsdGeom.Xform.Define(stage, f"{env_template.format(1)}/Object").AddScaleOp().Set(Gf.Vec3d(1, 1, 4))
    UsdGeom.Xform.Define(stage, "/World/Shared").AddScaleOp().Set(Gf.Vec3d(2, 3, 4))
    UsdGeom.Xform.Define(stage, "/World/envs/Unplanned").AddScaleOp().Set(Gf.Vec3d(5, 6, 7))
    renderer = _make_ovrtx_renderer_without_backend()
    renderer._device = "cpu"
    plan = ClonePlan(
        PrototypeWorldTopology(3, np.asarray([2, 0, 0, 1]), np.asarray([0, 1, 3, 4]), np.asarray([0, 1, 0])),
        asset_cfgs=tuple(
            AssetBaseCfg(
                prim_path=env_template.format("[^/]+") + "/Object",
                spawn=SpawnerCfg(spawn_path=env_template.format(i) + "/Object"),
            )
            for i in range(2)
        )
        + (AssetBaseCfg(prim_path="/World/Shared"),),
        env_template=env_template,
    )

    _prepare_clones(renderer, plan, stage)
    renderer._sdp.backend.transform_paths = (
        [f"{env_template.format(index)}/Object" for index in range(3)]
        + [f"{env_template.format(index)}/Object_1" for index in (0, 2)]
        + ["/World/Shared", "/World/envs/Unplanned"]
    )
    renderer.backend.renderer.bind_attribute = Mock()
    renderer._setup_xform_bindings(stage)

    np.testing.assert_allclose(
        renderer._object_scales.numpy(), [[1, 1, 8], [1, 1, 4], [1, 1, 8], [1, 1, 8], [1, 1, 8], [2, 3, 4], [1, 1, 1]]
    )


@pytest.mark.parametrize("dump_enabled, export_succeeds", [(False, True), (True, True), (True, False)])
def test_prepare_stage_writes_debug_dump_only_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dump_enabled: bool, export_succeeds: bool
) -> None:
    """The optional dump preserves the raw stage and remains absent by default."""
    assets = (AssetBaseCfg(prim_path="/World/envs/env_[^/]+"),)
    plan = make_clone_plan(assets, ((0,),), 2, positions=np.zeros((2, 3), dtype=np.float32))

    stage = _make_multi_env_stage(2)
    renderer = _make_ovrtx_renderer_without_backend()
    output_dir = tmp_path / "nested" / "usd"
    renderer.cfg.temp_usd_dir = str(output_dir) if dump_enabled else None
    if not dump_enabled:
        monkeypatch.setattr(ovrtx_renderer_module, "_write_file", Mock(side_effect=AssertionError("Unexpected dump")))
    expected_pre_export = stage.ExportToString()

    _prepare_clones(renderer, plan, stage)
    if not export_succeeds:
        export = Sdf.Layer.Export
        monkeypatch.setattr(
            Sdf.Layer, "Export", lambda layer, path: False if Path(path).parent == output_dir else export(layer, path)
        )
        with (
            pytest.warns(FutureWarning, match="pre_ovrtx_renderer_stage.usdc"),
            pytest.raises(RuntimeError, match="Failed to export USD diagnostic"),
        ):
            renderer.prepare_stage(stage, 2)
        return
    with (
        pytest.warns(FutureWarning, match="pre_ovrtx_renderer_stage.usdc") if dump_enabled else contextlib.nullcontext()
    ):
        renderer.prepare_stage(stage, 2)

    assert output_dir.exists() is dump_enabled
    if dump_enabled:
        assert Sdf.Layer.FindOrOpen(str(output_dir / _PRE_OVRTX_STAGE_FILE)).ExportToString() == expected_pre_export
        for name in (_PRE_OVRTX_STAGE_FILE, _OVRTX_STAGE_FILE):
            with (output_dir / name).open("rb") as file:
                assert file.read(8) == b"PXR-USDC"
    assert (output_dir / _OVRTX_STAGE_FILE).exists() is dump_enabled


def test_resolve_env_light_partitions_maps_clones_and_skips_unsupported_sources(caplog):
    """Resolve clone destinations while leaving shared, instanced, and missing sources alone."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/envs")
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    UsdLux.DomeLight.Define(stage, "/World/envs/env_0/Dome")
    UsdLux.SphereLight.Define(stage, "/World/envs/env_0/Robot/Lamp")
    UsdLux.DomeLight.Define(stage, "/World/SharedLight")
    UsdGeom.Xform.Define(stage, "/LightPrototype")
    UsdLux.RectLight.Define(stage, "/LightPrototype/Light")
    fixture = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Fixture").GetPrim()
    fixture.GetReferences().AddInternalReference("/LightPrototype")
    fixture.SetInstanceable(True)
    assert stage.GetPrimAtPath("/World/envs/env_0/Fixture/Light").IsInstanceProxy()

    env_paths = [f"/World/envs/env_{env_id}" for env_id in range(3)]
    actual = _resolve_env_light_partitions(
        stage,
        env_paths,
        copies=(
            (env_paths[0], env_paths[1:]),
            ("/Visuals/ContactSensor", ["/Visuals/ContactSensor_1"]),
        ),
    )

    expected = {
        f"/World/envs/env_{env_id}/{light_path}": f"env_{env_id}"
        for light_path in ("Dome", "Robot/Lamp")
        for env_id in range(3)
    }
    assert actual == expected
    assert "/World/SharedLight" not in actual
    assert "/World/envs/env_0/Fixture/Light" not in actual
    assert caplog.messages == [
        "Lights inside USD instances cannot be assigned to environment scene partitions and may affect other"
        " environments."
    ]


def test_create_render_data_writes_combined_stage_on_the_simulation_device(tmp_path: Path, monkeypatch):
    """The debug stage retains the scene and camera product, pinned to the requested rendering device."""
    renderer = _make_ovrtx_renderer_without_backend()
    renderer.cfg.temp_usd_dir = str(tmp_path)
    scene = _make_multi_env_stage(1)
    scene.SetDefaultPrim(scene.GetPrimAtPath("/World"))
    scene.SetMetadata("metersPerUnit", 1.0)

    open_calls: list[str] = []
    renderer.backend.renderer.open_usd = lambda path: open_calls.append(path)
    reference_calls = []
    renderer.backend.renderer.add_usd_reference_from_string = lambda usd, path: reference_calls.append((usd, path))
    renderer.backend.renderer.bind_attribute = lambda **kwargs: SimpleNamespace(unbind=lambda: None)
    renderer.backend.renderer.write_attribute = lambda *args, **kwargs: None

    class Device:
        ordinal = 1

        def __str__(self):
            return "cuda:1"

    monkeypatch.setattr(
        ovrtx_renderer_module.wp, "get_device", lambda device: Device() if device == "cuda:1" else device
    )
    monkeypatch.setattr(ovrtx_renderer_module.wp, "empty", Mock())
    renderer._warp_device = Device()
    renderer._device = "cuda:1"
    renderer.prepare_stage(scene, 1)
    spec = _make_camera_render_spec(num_envs=1, device="cuda:1")
    assert renderer.create_render_data(spec, data_path="/Render/Camera") is None
    with pytest.raises(FileExistsError, match="/Render/Camera"):
        renderer.create_render_data(spec, data_path="/Render/Camera")
    assert len(reference_calls) == 1
    render_data = renderer._camera_render_data["/Render/Camera"]
    renderer.create_render_data(spec, data_path="/Render/Camera2")
    second_camera = renderer._camera_render_data["/Render/Camera2"]
    (product,) = render_data.products
    (second_product,) = second_camera.products

    combined_path = tmp_path / _OVRTX_STAGE_FILE
    combined_layer = Sdf.Layer.FindOrOpen(str(combined_path))
    assert combined_layer.defaultPrim == "World"
    assert combined_layer.pseudoRoot.GetInfo("metersPerUnit") == 1.0
    assert combined_layer.GetPrimAtPath(spec.camera_prim_paths[0])
    assert combined_layer.GetPrimAtPath(product.path).typeName == "RenderProduct"
    assert combined_layer.GetPrimAtPath(second_product.path).typeName == "RenderProduct"
    assert combined_layer.GetAttributeAtPath(product.path + ".deviceIds").default == [1]
    assert len(open_calls) == 1
    reference_text, reference_path = reference_calls[0]
    assert reference_path == "/RenderCamera_0"
    reference_layer = Sdf.Layer.CreateAnonymous("reference.usda")
    assert reference_layer.ImportFromString(reference_text)
    assert reference_layer.defaultPrim == render_data.render_scope_name
    assert reference_layer.GetPrimAtPath(product.path).typeName == "RenderProduct"
    with pytest.raises(ValueError, match="simulation device"):
        renderer.create_render_data(replace(spec, device="cpu"), data_path="/Render/CpuCamera")
    renderer.cleanup("/Render/Camera")
    renderer.create_render_data(spec, data_path="/Render/Camera")


@pytest.mark.parametrize("global_camera", [False, True])
def test_create_render_data_binds_camera_after_cloning(monkeypatch, global_camera):
    """Multi-environment initialization rewrites the RenderProduct cameras after cloning."""
    num_envs = 4
    renderer = _make_ovrtx_renderer_without_backend()
    plan = make_clone_plan(
        (AssetBaseCfg(prim_path="/World/envs/env_[^/]+"),),
        ((0,),),
        num_envs,
        positions=np.zeros((num_envs, 3), dtype=np.float32),
    )

    call_order: list[str] = []
    write_array_calls: list[tuple[list[str], str, list[list[str]]]] = []

    renderer.backend.renderer.open_usd = lambda _path: call_order.append("open")
    stage = _make_multi_env_stage(num_envs)
    _prepare_clones(renderer, plan, stage)
    monkeypatch.setattr(ovrtx_renderer_module, "ovrtx_replicate", lambda *args: call_order.append("clone"))

    def _write_array_attribute(prim_paths: list[str], attribute_name: str, tensors: list[list[str]]) -> None:
        call_order.append("rewrite_cameras")
        write_array_calls.append((prim_paths, attribute_name, tensors))

    renderer.backend.renderer.write_array_attribute = _write_array_attribute
    renderer.backend.renderer.bind_attribute = lambda **_kwargs: SimpleNamespace(unbind=lambda: None)
    renderer.backend.renderer.write_attribute = (
        lambda prim_paths=None, attribute_name=None, *args, **kwargs: call_order.append("partitions")
        if attribute_name == "primvars:omni:scenePartition"
        else None
    )
    renderer.prepare_stage(stage, num_envs)
    spec = _make_camera_render_spec(num_envs=1 if global_camera else num_envs)
    if global_camera:
        spec = replace(spec, camera_prim_paths=("/World/Camera",))
    renderer.create_render_data(spec, data_path="/Render/Camera")
    render_data = renderer._camera_render_data["/Render/Camera"]
    (product,) = render_data.products

    assert call_order == ["open", "clone", "partitions", "rewrite_cameras"]
    assert write_array_calls == [
        (
            [product.path],
            "camera",
            [["/World/Camera"] if global_camera else [f"/World/envs/env_{i}/Camera" for i in range(num_envs)]],
        )
    ]


@pytest.mark.parametrize("suffix", ["", "/Robot"])
def test_prepare_stage_exports_only_clone_sources_and_their_materials(monkeypatch, suffix):
    """Export routed prototypes and materials, excluding unrouted sources and cloned descendants."""
    env_template = "/Lab/Cells/Cell{}" if suffix else "/World/envs/env_{}"
    stage = _make_multi_env_stage(3, env_template)
    UsdGeom.Cube.Define(stage, "/Lab/Unrelated")
    for env_id in range(3):
        root = UsdGeom.Xform(stage.GetPrimAtPath(env_template.format(env_id)))
        root.AddTranslateOp().Set(Gf.Vec3d(3 * env_id, 0, 0))
        root.GetPrim().CreateAttribute("primvars:omni:scenePartition", Sdf.ValueTypeNames.Token).Set(f"env_{env_id}")
    stage.GetPrimAtPath(env_template.format(0)).ClearTypeName()
    stage.RemovePrim(env_template.format(2))
    source = env_template.format(0) + suffix
    material = UsdShade.Material.Define(stage, f"{source}/warm")
    body = UsdGeom.Xform.Define(stage, f"{source}/Body").GetPrim()
    UsdShade.MaterialBindingAPI.Apply(body)
    UsdShade.MaterialBindingAPI(body).Bind(material)
    asset = AssetBaseCfg(prim_path=env_template.format("[^/]+") + suffix, spawn=SpawnerCfg(spawn_path=source))
    excluded_path = env_template.format(1) + "/Excluded"
    UsdGeom.Xform.Define(stage, excluded_path)
    excluded = AssetBaseCfg(
        prim_path=env_template.format("[^/]+") + "/Excluded", spawn=SpawnerCfg(spawn_path=excluded_path)
    )
    plan = make_clone_plan(
        (asset, excluded), ((0, 1),), 3, env_template=env_template, positions=np.zeros((3, 3), dtype=np.float32)
    )
    renderer = _make_ovrtx_renderer_without_backend()
    _prepare_clones(renderer, plan, stage, routed=(0,))
    authored_stage = stage.ExportToString()
    renderer.prepare_stage(stage, 3)
    assert stage.ExportToString() == authored_stage
    if suffix:
        import ovstage
        from isaaclab_ov.stage import OvstageBackend, OvstageBackendCfg

        native, paths = Mock(), Mock()
        native.query_from_path_list.return_value = contextlib.nullcontext("env_query")
        monkeypatch.setattr("isaaclab_ov.stage.create_ovstage", lambda _: contextlib.nullcontext(native))
        monkeypatch.setattr(ovstage, "PathDictionary", lambda _: contextlib.nullcontext(paths))
        imported = Mock()
        monkeypatch.setattr(ovstage.population, "open_usd", imported)
        cfg = OvstageBackendCfg(scene_key=renderer.cfg, population_domains=ovstage.PopulationDomain.RENDERING)
        backend = OvstageBackend(cfg)
        sim = SimpleNamespace(stage=stage, _backend_registry=[(cfg, backend)])
        sim.get_backends = SimulationContext.get_backends.__get__(sim)
        OvstageReplicateContext(sim).replicate(plan, (0,))
        exported_usd = renderer.backend.renderer.open_usd.call_args.args[0]
        backend.populate(Sdf.Layer.FindOrOpen(exported_usd))
        assert imported.call_args.args[0] is native
        assert imported.call_args.kwargs["domains"] == ovstage.PopulationDomain.RENDERING
        native.clone.assert_called_once_with(source, [env_template.format(i) + suffix for i in (1, 2)], ordinal=1)
        native.advance_write_floor.assert_called_once_with(ordinal=1)
        backend.close()
    exported = Usd.Stage.Open(renderer.backend.renderer.open_usd.call_args.args[0])
    settings = exported.GetPrimAtPath(exported.GetMetadata("renderSettingsPrimPath"))
    assert settings.GetAttribute("omni:rtx:scenePartitioning:showAllPartitionsByDefault").Get() is True
    binding = UsdShade.MaterialBindingAPI(exported.GetPrimAtPath(f"{source}/Body")).GetDirectBindingRel()
    assert binding.GetTargets() == [Sdf.Path(f"{source}/warm")]
    assert exported.GetPrimAtPath(f"{source}/warm")
    assert exported.GetPrimAtPath(env_template.format(0)).IsA(UsdGeom.Xform)
    assert exported.GetPrimAtPath("/Lab/Unrelated").IsA(UsdGeom.Cube)
    assert not exported.GetPrimAtPath(excluded_path)
    assert exported.GetPrimAtPath(env_template.format(0) + "/Robot")
    assert bool(exported.GetPrimAtPath(env_template.format(0) + "/Camera")) is (not suffix)
    for env_id in (1, 2):
        root = env_template.format(env_id)
        assert bool(exported.GetPrimAtPath(root)) is bool(suffix)
        if suffix:
            root_prim = exported.GetPrimAtPath(root)
            assert root_prim.IsA(UsdGeom.Xform)
            if env_id == 1:
                assert root_prim.GetAttribute("primvars:omni:scenePartition").Get() == "env_1"
                assert UsdGeom.Xformable(root_prim).GetLocalTransformation().ExtractTranslation() == Gf.Vec3d(3, 0, 0)
        assert not exported.GetPrimAtPath(f"{root}/Robot")
        assert not exported.GetPrimAtPath(f"{root}/Object_env{env_id}_only")


def test_deferred_render_copy_failure_requires_stage_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a wrong ordinal before copying; a failed commit requires reset before replay."""
    import ovstage
    from isaaclab_ov import stage as stage_module

    native, paths = Mock(), Mock()
    monkeypatch.setattr(stage_module, "create_ovstage", lambda _: contextlib.nullcontext(native))
    monkeypatch.setattr(ovstage, "PathDictionary", lambda _: contextlib.nullcontext(paths))
    monkeypatch.setattr(stage_module, "populate_stage", lambda *args, **kwargs: None)
    source = Usd.Stage.CreateInMemory()
    UsdGeom.Cube.Define(source, "/World/env_0/Body")
    backend = stage_module.OvstageBackend(stage_module.OvstageBackendCfg(defer_render_copies=True))
    backend.clone_copies = [("/World/env_0", ["/World/env_1"])]
    try:
        backend.populate(source.Flatten())
        backend.commit()
        with pytest.raises(RuntimeError, match="reserved render-copy ordinal"):
            backend.complete_render_copies()
        native.clone.assert_not_called()

        backend.reset()
        backend.populate(source.Flatten())
        native.advance_write_floor.return_value.wait.side_effect = RuntimeError("injected commit failure")
        with pytest.raises(RuntimeError, match="injected commit failure"):
            backend.complete_render_copies()
        native.clone.assert_called_once()
        assert backend.render_copies_pending
        native.advance_write_floor.return_value.wait.side_effect = None
        calls = list(native.mock_calls)
        with pytest.raises(RuntimeError, match="reset"):
            backend.complete_render_copies()
        assert native.mock_calls == calls, "A failed copy must not be replayed onto partial native state"

        backend.reset()
        backend.populate(source.Flatten())
        backend.complete_render_copies()
        assert not backend.render_copies_pending
        assert backend.ordinal == 3
        calls = list(native.mock_calls)
        backend.complete_render_copies()
        assert native.mock_calls == calls
    finally:
        backend.close()


def test_clone_dependency_boundaries() -> None:
    """Contexts select routes without importing consumers; consumers do not reinterpret topology."""
    import isaaclab_ov.cloner.replicate as clone_module
    import isaaclab_ov.stage as stage_module

    def imported_names(tree: ast.AST, package: str) -> Iterator[str]:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                yield from (alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                yield module
                yield from (f"{module}.{alias.name}" for alias in node.names)

    renderer_tree = ast.parse(Path(ovrtx_renderer_module.__file__).read_text())
    assert not any(
        isinstance(node, ast.Name)
        and node.id in {"ClonePlan", "OvPhysxReplicateContext"}
        or isinstance(node, ast.Attribute)
        and node.attr == "clone_context_type"
        for node in ast.walk(renderer_tree)
    )
    stage_tree = ast.parse(Path(stage_module.__file__).read_text())
    assert not any(
        name == "isaaclab_ov.renderers" or name.startswith("isaaclab_ov.renderers.")
        for name in imported_names(stage_tree, "isaaclab_ov")
    )
    clone_tree = ast.parse(Path(clone_module.__file__).read_text())
    for function in (node for node in ast.walk(clone_tree) if isinstance(node, ast.FunctionDef)):
        assert "isaaclab_ov.renderers.ovrtx_renderer" not in imported_names(function, "isaaclab_ov.cloner")


@pytest.mark.parametrize(
    ("child_source", "routed", "expected"),
    [
        (
            "/Sources/Robot/Camera",
            (0, 1),
            [
                ("/Sources/Robot", ["/World/envs/env_0/Robot"]),
                ("/Sources/Robot/Camera", ["/World/envs/env_1/Robot/Camera"]),
            ],
        ),
        (
            "/Sources/Camera",
            (0, 1),
            [
                ("/Sources/Robot", ["/World/envs/env_0/Robot"]),
                ("/Sources/Camera", ["/World/envs/env_0/Robot/Camera", "/World/envs/env_1/Robot/Camera"]),
            ],
        ),
        (
            "/Sources/Robot/Camera",
            (0,),
            [("/Sources/Robot/Camera", ["/World/envs/env_0/Robot/Camera", "/World/envs/env_1/Robot/Camera"])],
        ),
        ("/Sources/Robot/Camera", (), []),
        (
            "/Sources/Robot/(Geometry/.*/)?Camera",
            (0, 1),
            [
                ("/Sources/Robot", ["/World/envs/env_0/Robot"]),
                ("/Sources/Robot/Camera", ["/World/envs/env_1/Robot/Camera"]),
                ("/Sources/Robot/Geometry/link/Camera", ["/World/envs/env_1/Robot/Geometry/link/Camera"]),
            ],
        ),
    ],
    ids=["child covered by its parent", "independent child", "parent not routed", "nothing routed", "regex child"],
)
def test_clone_context_omits_covered_children_and_honors_routing(child_source, routed, expected):
    """Each context prepares only its own backend; routed parents carry their covered children."""
    from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXBackendCfg
    from isaaclab_ov.stage import OvstageBackendCfg

    camera_path = "Robot/(Geometry/.*/)?Camera" if "(" in child_source else "Robot/Camera"
    cfgs = (
        AssetBaseCfg(prim_path="/World/envs/env_[^/]+/" + camera_path, spawn=SpawnerCfg(spawn_path=child_source)),
        AssetBaseCfg(prim_path="/World/envs/env_[^/]+/Robot", spawn=SpawnerCfg(spawn_path="/Sources/Robot")),
    )
    plan = make_clone_plan(cfgs, ((0, 1), (0,)), 2, positions=np.zeros((2, 3), dtype=np.float32))

    renderer_cfg = OVRTXRendererCfg()
    configs = (
        OVRTXBackendCfg(scene_key=renderer_cfg, use_ovstage=False, read_gpu_transforms=True),
        OvstageBackendCfg(scene_key=renderer_cfg),
        OVRTXBackendCfg(scene_key=renderer_cfg, use_ovstage=True, read_gpu_transforms=True),
    )
    stage = Usd.Stage.CreateInMemory()
    for path in ("/Sources/Camera", "/Sources/Robot/Camera", "/Sources/Robot/Geometry/link/Camera"):
        stage.DefinePrim(path, "Camera")
    for selected, context in enumerate((OvrtxReplicateContext, OvstageReplicateContext)):
        backends = [SimpleNamespace() for _ in configs]
        sim = SimpleNamespace(
            stage=stage, _backend_registry=list(zip(configs, backends)), backend_manager=SimpleNamespace()
        )
        sim.get_backends = SimulationContext.get_backends.__get__(sim)
        for cfg, backend in sim._backend_registry:
            backend.cfg = cfg
        context(sim).replicate(plan, routed)
        assert backends[selected].clone_copies == expected
        assert not vars(sim.backend_manager)
        assert all(
            vars(backend) == {"cfg": configs[index]} for index, backend in enumerate(backends) if index != selected
        )
