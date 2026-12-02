# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Integration tests of the OVRTX renderer output contract: each test starts a native renderer on the GPU."""

import importlib.util
import logging
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import warp as wp

from isaaclab.assets import AssetBaseCfg
from isaaclab.renderers.camera_render_spec import CameraRenderSpec
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sensors.camera.camera_data import CameraData
from isaaclab.sim import PinholeCameraCfg, SimulationContext
from isaaclab.utils.warp import ProxyArray

_REQUIRED_MODULES = ("isaaclab_ov", "ovrtx")
_MISSING_MODULES = [module for module in _REQUIRED_MODULES if importlib.util.find_spec(module) is None]

# Full sweep: runs after merge; PRs run a representative subset.
pytestmark = [
    pytest.mark.skipif(
        bool(_MISSING_MODULES),
        reason=f"requires optional modules: {', '.join(_MISSING_MODULES)}",
    ),
    pytest.mark.ov,
    pytest.mark.postmerge,
]

if not _MISSING_MODULES:
    from isaaclab_ov.renderers import OVRTXRendererCfg  # noqa: E402
    from isaaclab_ov.renderers import ovrtx_renderer as ovrtx_renderer_module  # noqa: E402
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXCameraRenderData, OVRTXRenderer  # noqa: E402

_SPAWN = PinholeCameraCfg(
    focal_length=24.0,
    focus_distance=400.0,
    horizontal_aperture=20.955,
    clipping_range=(0.1, 1.0e5),
)
_SPLIT_IMAGE_SIZE = 64
_SPLIT_CUBE_SIZE = 1.0
_SPLIT_FAR_CUBE_X = 10.0
_SPLIT_CUBES = (
    ("near", 0.0, "near_cube", (0.8, 0.1, 0.1)),
    ("far", _SPLIT_FAR_CUBE_X, "far_cube", (0.1, 0.8, 0.1)),
)
_SPLIT_CAMERA_POSITIONS = (
    (0.0, 0.0, 5.0),
    (0.45, 0.45, 6.0),
    (0.3, -0.1, 7.0),
    (0.45, 0.2, 8.0),
    (_SPLIT_FAR_CUBE_X, 0.0, 9.0),
)
# Cam0 of the multi-camera test sees x in [-1, 1]. Its cable lies along y at _CABLE_X, which is column _CABLE_COLUMN.
_CABLE_X = 0.75
_CABLE_RADIUS = 0.1
_CABLE_COLUMN = (_CABLE_X + 1.0) / 2.0
# Tolerances (atol, rtol) of the color means. HDR color scales with the camera exposure, so its tolerance is relative.
_SPLIT_COLOR_MEAN_TOLERANCES = {"rgb": (8.0, 0.0), "rgba": (8.0, 0.0), "rgb_hdr": (0.0, 0.05)}

_RENDERING_DT = 0.025
"""Simulated time between rendered frames reported by the fake simulation context [s]."""


def _make_camera_cfg(data_types: list[str]) -> CameraCfg:
    return CameraCfg(
        height=8,
        width=16,
        prim_path="/World/envs/env_0/Camera",
        spawn=_SPAWN,
        data_types=data_types,
    )


def _camera_scope_exists(renderer: OVRTXRenderer, render_scope_name: str, use_ovstage: bool) -> bool:
    scope = f"/{render_scope_name}/"
    if use_ovstage:
        import ovstage

        camera_filter = ovstage.Filter([ovstage.Predicate("usd-path", ovstage.FilterOp.PREFIX, [scope])])
        with renderer.scene.stage.query(filter=camera_filter) as query:
            return query.result().total_prim_count > 0
    return any(path.startswith(scope) for path in renderer.backend.renderer.query_prims())


@pytest.fixture(autouse=True)
def _simulation_registry(monkeypatch):
    from pxr import Usd

    from isaaclab.renderers import RenderContext

    for name in (
        "ISAAC_LAB_OVRTX_USE_OVSTAGE",
        "ISAAC_LAB_SHARE_OVSTAGE",
        "ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT",
    ):
        monkeypatch.delenv(name, raising=False)
    registry = []
    sim = types.SimpleNamespace(
        device="cpu",
        cfg=types.SimpleNamespace(physics=types.SimpleNamespace(mesh_variant_source_root=None)),
        _backend_registry=registry,
        _render_context=RenderContext(registry),
        backend_manager=types.SimpleNamespace(clone_context_type=None, backend=None, _clone_recipes=[]),
        clone_contexts={},
        stage=Usd.Stage.CreateInMemory(),
        plan=None,
    )
    sim.render_context = sim._render_context
    sim.get_rendering_dt = lambda: _RENDERING_DT
    sim.get_clone_plan = lambda: sim.plan
    sim.get_scene_data_provider = lambda: types.SimpleNamespace(
        backend=types.SimpleNamespace(transform_paths=[]), get_geometry_points=lambda: {}
    )
    sim.get_backends = SimulationContext.get_backends.__get__(sim)
    sim.get_or_create_backend = SimulationContext.get_or_create_backend.__get__(sim)
    sim.close_backend = SimulationContext.close_backend.__get__(sim)
    monkeypatch.setattr(SimulationContext, "_instance", sim)


_FAILED_FRAME = (
    "Operation 'step(dt=0.0)' failed:\n  Failed to step the stage: The renderer failed to produce a frame"
    " (render_products='/RenderCamera_0/RenderProduct'). See the preceding errors."
)


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.parametrize(
    "use_ovstage, asynchronous, geometry",
    [
        (False, False, "rigid"),
        (True, False, "rigid"),
        (False, True, "deformable"),
    ],
    ids=["legacy", "ovstage", "async-deformable"],
)
def test_ovrtx_multiple_cameras_render_independent_views(monkeypatch, capfd, use_ovstage, asynchronous, geometry):
    """Cameras preserve independent captures, GPU input lifetimes, and reset/cleanup boundaries."""
    from ovrtx import PrimMode

    from pxr import Gf, Usd, UsdGeom, UsdLux

    from isaaclab.cloner import make_clone_plan, replicate
    from isaaclab.renderers.camera_render_spec import CameraRenderSpec
    from isaaclab.scene_data import SceneDataFormat, SceneDataProvider
    from isaaclab.utils.math import convert_camera_frame_orientation_convention
    from isaaclab.utils.warp import ProxyArray

    if not torch.cuda.is_available():
        pytest.skip("OVRTX rendering requires CUDA")
    SimulationContext.instance().device = "cuda:0"
    monkeypatch.setenv("ISAAC_LAB_OVRTX_USE_OVSTAGE", str(int(use_ovstage)))
    env_template = "/Lab/Cells/Cell{}" if use_ovstage else "/World/envs/env_{}"
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, env_template.format(0))
    if not use_ovstage:
        UsdGeom.Xform.Define(stage, env_template.format(1))
    if geometry == "rigid":
        light = UsdLux.DomeLight.Define(stage, env_template.format(0) + "/Dome")
        light.CreateIntensityAttr(300.0)
        light.CreateColorAttr((0.8, 0.8, 0.8))
    else:
        UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1000.0)
        # RTX clips deforming meshes to initial partition bounds; this off-camera wall encloses their motion.
        # https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html#limitations
        wall = UsdGeom.Cube.Define(stage, env_template.format(0) + "/Wall")
        wall.CreateSizeAttr(8.0)
        wall.AddTranslateOp().Set(Gf.Vec3d(10, 0, 3))
    batches, initial_points = [], []
    # The deformable row puts a mesh under cam0, particles under cam1, and a thin cable at the edge of cam0's view
    # (column _CABLE_COLUMN). Each top surface is at the depth of the cube of the rigid rows.
    deformables = [("mesh", 0.0, 0), ("particles", 2.0, 1), ("cable", _CABLE_X, 0)]
    for index, x in enumerate((0.0, 2.0)):
        camera = UsdGeom.Camera.Define(stage, env_template.format(0) + f"/cam{index}")
        camera.CreateProjectionAttr("orthographic")
        camera.CreateHorizontalApertureAttr(20.0)
        camera.CreateVerticalApertureAttr(20.0)
        camera.AddTranslateOp().Set(Gf.Vec3d(x, 0, 5))
        if geometry == "rigid":
            cube = UsdGeom.Cube.Define(stage, env_template.format(0) + f"/object{index}")
            cube.CreateSizeAttr(1.0)
            cube.CreateDisplayColorAttr([(0.8, 0.1, 0.1) if index == 0 else (0.1, 0.8, 0.1)])
            cube.AddTranslateOp().Set(Gf.Vec3d(x, 0, index))
    for kind, x, index in deformables if geometry == "deformable" else ():
        path = env_template.format(0) + f"/{kind}"
        if kind == "mesh":
            prim = UsdGeom.Mesh.Define(stage, path)
            prim.CreateFaceVertexCountsAttr([4])
            prim.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            vertices = [(x + dx, dy, index + 0.5) for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
        elif kind == "particles":
            prim = UsdGeom.Points.Define(stage, path)
            prim.CreateWidthsAttr([1.0])
            vertices = [(x, 0, index)]
        else:
            prim = UsdGeom.BasisCurves.Define(stage, path)
            prim.CreateTypeAttr("linear")
            prim.CreateWrapAttr("nonperiodic")
            prim.CreateCurveVertexCountsAttr([3])
            prim.CreateWidthsAttr([2 * _CABLE_RADIUS])
            prim.SetWidthsInterpolation("constant")
            vertices = [(x, y, index + 0.5 - _CABLE_RADIUS) for y in (-0.5, 0, 0.5)]
        prim.CreatePointsAttr(vertices)
        initial_points.append(np.asarray(vertices, dtype=np.float32))
        source = SceneDataFormat.Points()
        source.points = wp.array(vertices, dtype=wp.vec3f, device="cuda:0")
        batches.append(
            (
                source,
                {
                    path.replace(env_template.format(0), env_template.format(world)): (0, len(vertices))
                    for world in range(2)
                },
            )
        )

    renderer = SimulationContext.instance().get_or_create_backend(OVRTXRendererCfg(async_rendering=asynchronous))
    publication = types.SimpleNamespace(
        transform_paths=[], geometry_timestamp=0, get_geometry_batches=lambda _format: batches
    )
    renderer._sdp = SceneDataProvider(publication)
    plan = make_clone_plan(
        (AssetBaseCfg(prim_path=env_template.format("[^/]+"), cloning_contexts=renderer.cfg.cloning_contexts),),
        ((0,),),
        2,
        positions=np.zeros((2, 3), dtype=np.float32),
        env_template=env_template,
    )
    sim = SimulationContext.instance()
    sim.plan = plan
    replicate(plan)
    cameras = []

    def check_depth(rd, data, expected):
        depth = data.output["distance_to_image_plane"].torch
        assert depth.shape == (2, rd.height, rd.width, 1)
        # The cable at the edge of cam0's view follows the same geometry updates as the mesh at its center.
        columns = [rd.width // 2] + (
            [int(_CABLE_COLUMN * rd.width)] if geometry == "deformable" and rd is cameras[0][0] else []
        )
        for column in columns:
            torch.testing.assert_close(
                depth[:, rd.height // 2, column, 0],
                torch.full((2,), expected, device="cuda:0"),
                atol=0.02,
                rtol=0,
                msg=lambda detail, column=column: f"column {column}: {detail}",
            )

    try:
        renderer.prepare_stage(stage, 2)
        assert renderer.visual_material_writer is not None
        sizes = ((96, 96), (384, 512)) if geometry == "rigid" else ((96, 128), (384, 512))
        for index, (height, width) in enumerate(sizes):
            cfg = _make_camera_cfg(
                ["rgb", "distance_to_image_plane"] if index == 0 else ["rgb", "distance_to_image_plane", "normals"]
            )
            cfg.height, cfg.width = height, width
            # One environment per render product splits the second camera in the asynchronous rows. The test gives
            # each sensor its own value.
            split = asynchronous and index == 1
            renderer._max_envs_per_render_product = 1 if split else "auto"
            spec = CameraRenderSpec(
                cfg=cfg,
                device="cuda:0",
                num_instances=2,
                view_count=2,
                camera_prim_paths=tuple(
                    env_template.format(i) + f"/cam{index}" for i in range(1 if use_ovstage else 2)
                ),
            )
            rd = renderer.create_render_data(spec)
            assert len(rd.products) == (2 if split else 1)
            data = CameraData.allocate(
                data_types=cfg.data_types,
                height=height,
                width=width,
                num_views=2,
                device="cuda:0",
                supported_specs=renderer.supported_output_types(),
            )
            renderer.set_outputs(rd, data.output)
            cameras.append((rd, data))
            # Register the next camera after rendering has already started.
            renderer.update_geometries()
            renderer.render(rd)
            renderer.read_output(rd, data)
            check_depth(rd, data, 5.0 - index - 0.5)
            if index == 1:
                normals = data.output["normals"].torch[:, height // 2, width // 2, :3]
                torch.testing.assert_close(
                    torch.linalg.vector_norm(normals, dim=-1), torch.ones(2, device="cuda:0"), atol=0.02, rtol=0
                )

        if geometry == "rigid":

            def capture_lighting() -> np.ndarray:
                frames = []
                for _ in range(24):
                    renderer.render(cameras[0][0])
                    renderer.read_output(*cameras[0])
                    frames.append(cameras[0][1].output["rgb"].torch.cpu().numpy().copy())
                return np.asarray(frames, dtype=np.float32)

            baseline = capture_lighting()
            ordinary = capture_lighting()
            before = ordinary[-8:].mean(axis=0)
            noise = np.abs(ordinary - baseline[-8:].mean(axis=0)).mean(axis=(2, 3, 4)).max(axis=0)
            color = np.asarray([[0.9, 0.02, 0.02]], dtype=np.float32)
            dome_path = env_template.format(0) + "/Dome"
            if use_ovstage:
                with renderer.scene.query([dome_path]) as query:
                    renderer.scene.stage.write_attribute(
                        query,
                        "inputs:color",
                        ordinal=renderer.scene.ordinal,
                        tensors=color,
                        is_array=False,
                    ).wait()
                renderer.scene.commit()
            else:
                renderer.backend.renderer.write_attribute(
                    [dome_path], "inputs:color", color, prim_mode=PrimMode.MUST_EXIST
                )
            changed = capture_lighting()
            delta = np.abs(changed - before).mean(axis=(2, 3, 4))
            assert delta[-8:, 0].mean() > 15.0, f"Selected dome update was not rendered: {delta[-8:].mean(axis=0)}"
            assert np.all(delta[:, 1:] <= np.maximum(3.0, 4.0 * noise[1:])), (
                f"Dome update changed untouched views: peak={delta.max(axis=0)}, noise={noise}"
            )

        # Move only cam1 farther away. cam0 must retain its original depth.
        positions = ProxyArray(wp.array([[2.0, 0, 7]] * 2, dtype=wp.vec3f, device="cuda:0"))
        quats = convert_camera_frame_orientation_convention(
            torch.tensor([[0.0, 0, 0, 1.0]] * 2, device="cuda:0"), origin="opengl", target="world"
        )
        orientations = ProxyArray(wp.from_torch(quats, dtype=wp.quatf))
        with monkeypatch.context() as patches:
            patches.setattr(wp, "empty", MagicMock(side_effect=AssertionError("Camera updates must reuse GPU buffers")))
            renderer.update_camera(cameras[1][0], positions, orientations, cameras[1][1].intrinsic_matrices)
        renderer.render_batch([rd for rd, _ in cameras])
        for rd, data in cameras:
            renderer.read_output(rd, data)
        check_depth(*cameras[0], 4.5)
        check_depth(*cameras[1], 3.5 if asynchronous else 5.5)

        if asynchronous:
            renderer.render_batch([rd for rd, _ in cameras])
            for rd, data in cameras:
                renderer.read_output(rd, data)
            check_depth(*cameras[1], 5.5)
            # Reuse camera buffers across producer streams without advancing the other camera.
            for height in (6.0, 8.0, 9.0):
                with wp.ScopedStream(wp.Stream("cuda:0")):
                    positions = ProxyArray(wp.array([[0.0, 0, height]] * 2, dtype=wp.vec3f, device="cuda:0"))
                    renderer.update_camera(cameras[0][0], positions, orientations, cameras[0][1].intrinsic_matrices)
                    renderer.render(cameras[0][0])
                    renderer.read_output(*cameras[0])
                    wp.synchronize_stream()
                check_depth(*cameras[1], 5.5)
            check_depth(*cameras[0], 7.5)
            renderer.reset(cameras[0][0])
            renderer.render(cameras[0][0])
            renderer.read_output(*cameras[0])
            check_depth(*cameras[0], 8.5)
            for height in (1.0, 2.0, 3.0):
                with wp.ScopedStream(wp.Stream("cuda:0")):
                    for (source, _), vertices in zip(batches, initial_points, strict=True):
                        source.points.assign(vertices + (0, 0, height))
                    publication.geometry_timestamp += 1
                    renderer.update_geometries()
                    # Physics may overwrite its storage immediately after SDP snapshots it.
                    for source, _ in batches:
                        source.points.fill_(wp.vec3f(-100))
                    renderer.render_batch([rd for rd, _ in cameras])
                    for rd, data in cameras:
                        renderer.read_output(rd, data)
                    wp.synchronize_stream()
                check_depth(*cameras[0], 8.5 - (height - 1))
                check_depth(*cameras[1], 5.5 - (height - 1))
            renderer.reset(cameras[1][0], [0])
            renderer.render(cameras[1][0])
            renderer.read_output(*cameras[1])
            check_depth(*cameras[1], 2.5)
        assert all(_camera_scope_exists(renderer, rd.render_scope_name, use_ovstage) for rd, _ in cameras)
        renderer.cleanup(cameras[0][0])
        assert not _camera_scope_exists(renderer, cameras[0][0].render_scope_name, use_ovstage)
        renderer.render(cameras[1][0])
        renderer.read_output(*cameras[1])
        check_depth(*cameras[1], 2.5 if asynchronous else 5.5)
        renderer.cleanup(cameras[1][0])
        renderer.cleanup(cameras[1][0])
        assert not _camera_scope_exists(renderer, cameras[1][0].render_scope_name, use_ovstage)
    finally:
        renderer.close()
        SimulationContext.instance().close_backend(renderer.backend)
        if use_ovstage:
            SimulationContext.instance().close_backend(renderer.scene)
    # The default log level keeps native cloning quiet; lower levels print a warning per attribute of every cloned
    # environment, over a million lines at 8192 environments.
    assert "has no valid data" not in capfd.readouterr().out


def _assert_split_outputs_match(
    reference: dict[str, ProxyArray], outputs: dict[str, ProxyArray], names: list[str]
) -> None:
    """Check that the outputs ``names`` equal those of ``reference`` in each environment.

    Color outputs match only in the mean, because path tracing and DLSS depend on the pixel position in the tiled
    image.
    """
    for name in names:
        expected, actual = reference[name].torch, outputs[name].torch
        if name in _SPLIT_COLOR_MEAN_TOLERANCES:
            expected, actual = expected.float().mean(dim=(1, 2)), actual.float().mean(dim=(1, 2))
            atol, rtol = _SPLIT_COLOR_MEAN_TOLERANCES[name]
        else:
            atol, rtol = 1e-4 if expected.is_floating_point() else 0, 0
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=lambda detail: f"{name}: {detail}")


def _segmentation_key(pixel: torch.Tensor) -> int | tuple[int, ...]:
    """Return the label map key of a segmentation pixel: the raw ID, or the RGBA color of a colorized output."""
    return int(pixel[0]) if pixel.numel() == 1 else tuple(pixel.tolist())


def _make_live_scene(env_template: str, num_envs: int, num_env_xforms: int, cfg: OVRTXRendererCfg):
    """Return an in-memory stage and a renderer on the GPU with a clone plan of ``num_envs`` environments.

    The stage has a dome light and the environment roots ``env_template.format(0)`` to ``num_env_xforms - 1``. The
    caller adds the prims of the first environment and calls ``prepare_stage``.
    """
    from pxr import Usd, UsdGeom, UsdLux

    from isaaclab.cloner import make_clone_plan, replicate
    from isaaclab.scene_data import SceneDataProvider

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1000.0)
    for index in range(num_env_xforms):
        UsdGeom.Xform.Define(stage, env_template.format(index))
    renderer = SimulationContext.instance().get_or_create_backend(cfg)
    renderer._sdp = SceneDataProvider(
        types.SimpleNamespace(transform_paths=[], geometry_timestamp=0, get_geometry_batches=lambda _format: [])
    )
    plan = make_clone_plan(
        (AssetBaseCfg(prim_path=env_template.format("[^/]+"), cloning_contexts=renderer.cfg.cloning_contexts),),
        ((0,),),
        num_envs,
        positions=np.zeros((num_envs, 3), dtype=np.float32),
        env_template=env_template,
    )
    SimulationContext.instance().plan = plan
    replicate(plan)
    return stage, renderer


def _add_live_camera(
    renderer: OVRTXRenderer, camera_cfg: CameraCfg, camera_prim_paths: tuple[str, ...], positions: torch.Tensor
) -> tuple[OVRTXCameraRenderData, CameraData]:
    """Register a camera sensor of ``camera_cfg`` with ``renderer``, with output buffers and one pose per environment.

    Each camera is at its row of ``positions`` and looks down the z axis, which is the identity orientation of the
    OpenGL convention.
    """
    from isaaclab.utils.math import convert_camera_frame_orientation_convention

    num_envs = len(positions)
    spec = CameraRenderSpec(
        cfg=camera_cfg,
        device="cuda:0",
        num_instances=num_envs,
        view_count=num_envs,
        camera_prim_paths=camera_prim_paths,
    )
    render_data = renderer.create_render_data(spec)
    data = CameraData.allocate(
        data_types=camera_cfg.data_types,
        height=camera_cfg.height,
        width=camera_cfg.width,
        num_views=num_envs,
        device="cuda:0",
        supported_specs=renderer.supported_output_types(),
    )
    renderer.set_outputs(render_data, data.output)
    quats = convert_camera_frame_orientation_convention(
        torch.tensor([[0.0, 0, 0, 1.0]] * num_envs, device="cuda:0"), origin="opengl", target="world"
    )
    renderer.update_camera(
        render_data,
        ProxyArray(wp.from_torch(positions, dtype=wp.vec3f)),
        ProxyArray(wp.from_torch(quats, dtype=wp.quatf)),
        None,
    )
    return render_data, data


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.parametrize(
    "use_ovstage, colorize_semantic, colorize_instance, simple_shading_types",
    [
        pytest.param(
            False, True, False, ("simple_shading_constant_diffuse", "simple_shading_diffuse_mdl"), id="legacy"
        ),
        pytest.param(True, False, True, ("simple_shading_full_mdl",), id="ovstage"),
    ],
)
def test_ovrtx_split_sensor_outputs_match_single_product(
    monkeypatch, use_ovstage, colorize_semantic, colorize_instance, simple_shading_types
):
    """A sensor split into render products gives the outputs of one render product, in environment order."""
    import ovrtx
    import ovstage

    from pxr import Gf, UsdGeom

    from isaaclab.sim import add_labels

    if not torch.cuda.is_available():
        pytest.skip("OVRTX rendering requires CUDA")
    num_envs = len(_SPLIT_CAMERA_POSITIONS)
    SimulationContext.instance().device = "cuda:0"
    monkeypatch.setenv("ISAAC_LAB_OVRTX_USE_OVSTAGE", str(int(use_ovstage)))
    env_template = "/Lab/Cells/Cell{}" if use_ovstage else "/World/envs/env_{}"
    cfg = OVRTXRendererCfg(
        colorize_semantic_segmentation=colorize_semantic, colorize_instance_segmentation=colorize_instance
    )
    stage, renderer = _make_live_scene(env_template, num_envs, 1 if use_ovstage else num_envs, cfg)
    # A render product has at most one simple shading type, and simple shading excludes rgb. So each simple shading
    # type needs a camera kind of its own.
    camera_kinds = [
        [
            "rgb",
            "rgb_hdr",
            "albedo",
            "normals",
            "motion_vectors",
            "distance_to_image_plane",
            "depth",
            "distance_to_camera",
            "semantic_segmentation",
            "instance_segmentation",
        ],
        *([data_type] for data_type in simple_shading_types),
    ]
    # One camera prim per sensor, so each sensor owns the pose binding of the prims it renders. Each kind has two
    # sensors, and the searched sensor has one more prim.
    for index in range(2 * len(camera_kinds) + 1):
        camera = UsdGeom.Camera.Define(stage, env_template.format(0) + f"/cam{index}")
        camera.CreateProjectionAttr("orthographic")
        camera.CreateHorizontalApertureAttr(12.0)
        camera.CreateVerticalApertureAttr(12.0)
        camera.AddTranslateOp().Set(Gf.Vec3d(*_SPLIT_CAMERA_POSITIONS[0]))
    for name, x, label, color in _SPLIT_CUBES:
        cube = UsdGeom.Cube.Define(stage, env_template.format(0) + f"/{name}")
        cube.CreateSizeAttr(_SPLIT_CUBE_SIZE)
        cube.CreateDisplayColorAttr([color])
        cube.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0))
        add_labels(cube.GetPrim(), [label])

    submissions = []
    failing = set()

    def record_products(native_step):
        def step(renderer, render_products, *args, **kwargs):
            submissions.append(set(render_products))
            if failing & submissions[-1]:
                raise RuntimeError(_FAILED_FRAME)
            return native_step(renderer, render_products, *args, **kwargs)

        return step

    # Both the legacy and the ovstage path render each frame with step.
    monkeypatch.setattr(ovrtx.Renderer, "step", record_products(ovrtx.Renderer.step))

    positions = torch.tensor(_SPLIT_CAMERA_POSITIONS, device="cuda:0")
    # The center pixel of each camera sees the top of a cube on the ground.
    center = _SPLIT_IMAGE_SIZE // 2
    expected_depth = positions[:, 2] - _SPLIT_CUBE_SIZE / 2
    cameras = []

    def add_camera(data_types, max_envs):
        # One renderer start costs seconds, so the sensors share one renderer and the test gives each sensor its own
        # value.
        renderer._max_envs_per_render_product = max_envs
        camera_cfg = _make_camera_cfg(data_types)
        camera_cfg.height = camera_cfg.width = _SPLIT_IMAGE_SIZE
        paths = tuple(env_template.format(i) + f"/cam{len(cameras)}" for i in range(1 if use_ovstage else num_envs))
        cameras.append(_add_live_camera(renderer, camera_cfg, paths, positions))
        return cameras[-1]

    def render(sensors):
        renderer.render_batch([rd for rd, _ in sensors])
        for rd, data in sensors:
            renderer.read_output(rd, data)

    def check_depth(data):
        depth = data.output["distance_to_image_plane"].torch[:, center, center, 0]
        torch.testing.assert_close(depth, expected_depth, atol=0.02, rtol=0)

    def check_labels(reference, split):
        # The split sensor takes its label maps from its first render product. That product does not see the far
        # cube, but a label map lists the labels of the whole scene.
        (near_name, _, near_label, _), (far_name, _, far_label, _) = _SPLIT_CUBES
        # Semantic IDs map to the class label, instance IDs to the prim path of the instance.
        for output, (near_text, far_text) in (
            ("semantic_segmentation", (near_label, far_label)),
            ("instance_segmentation", (f"/{near_name}", f"/{far_name}")),
        ):
            assert split.info[output] == reference.info[output], output
            id_to_labels = split.info[output]["idToLabels"]
            labels = [
                str(id_to_labels.get(_segmentation_key(pixel)))
                for pixel in split.output[output].torch[:, center, center]
            ]
            expected = [near_text] * (num_envs - 1) + [far_text]
            assert all(text in label for text, label in zip(expected, labels)), (output, labels)

    # Two settings of a background texture. The scene has no background texture, so they do not change the images.
    texture_settings = {
        "omni:rtx:background:source:texture:luminanceScale": 0.5,
        "omni:rtx:background:source:texture:colorSpace": "sRGB",
    }

    def write_texture_settings(path):
        # A script writes the settings with the runtime API, directly onto a render product.
        (scale_name, token_name), (scale, token) = texture_settings, texture_settings.values()
        if not use_ovstage:
            renderer.backend.renderer.write_attribute([path], scale_name, np.array([scale], np.float32))
            renderer.backend.renderer.write_attribute([path], token_name, [token], semantic=ovrtx.Semantic.TOKEN_STRING)
            return
        token_id = np.array([renderer.scene.paths.intern_token(token).raw_id], np.uint64)
        with renderer.scene.query([path]) as query:
            for name, tensors, semantic in (
                (scale_name, np.array([scale], np.float32), ovstage.AttributeSemantic.NONE),
                (token_name, token_id, ovstage.AttributeSemantic.TOKEN_ID),
            ):
                renderer.scene.stage.write_attribute(
                    query, name, ordinal=renderer.scene.ordinal, tensors=tensors, is_array=False, semantic=semantic
                ).wait()

    def read_texture_settings(path):
        # A token reads back as its ID. Render products with the same token have the same ID.
        if not use_ovstage:
            return [
                np.from_dlpack(renderer.backend.renderer.read_attribute(name, [path])).item()
                for name in texture_settings
            ]
        names = [renderer.scene.paths.intern_token(name) for name in texture_settings]
        current = ovstage.OrdinalRange.latest(ovstage.ORDINAL_MAX)
        with renderer.scene.query([path]) as query, renderer.scene.stage.read_attributes(query, names, current) as read:
            (group,) = read.groups()
            with group:
                return [column.array(0)[column.data_row_index(0)].item() for column in group.columns]

    def check_outputs(pairs):
        for (_, reference), (split_rd, split) in pairs:
            _assert_split_outputs_match(reference.output, split.output, split_rd.data_types)
        (_, reference), (_, split) = pairs[0]
        check_depth(reference)
        check_depth(split)
        check_labels(reference, split)

    try:
        renderer.prepare_stage(stage, num_envs)
        pairs = [tuple(add_camera(data_types, max_envs) for max_envs in ("all", 2)) for data_types in camera_kinds]
        for (single, _), (split, _) in pairs:
            assert single.render_product_paths == (f"/{single.render_scope_name}/RenderProduct",)
            assert [product.num_envs for product in split.products] == [2, 2, 1]
        assert renderer.backend.render_products == {path for rd, _ in cameras for path in rd.render_product_paths}

        render(cameras)
        assert submissions and all(submitted == renderer.backend.render_products for submitted in submissions)
        check_outputs(pairs)

        # Clear every buffer that the split sensors write. A render product that the next frame does not write then
        # keeps zeros.
        for _, (split_rd, _) in pairs:
            for buffer in split_rd.warp_buffers.values():
                buffer.zero_()
        render(cameras)
        check_outputs(pairs)

        # A sensor with "auto" joins. Its one render product fails the first frame, which the step simulates
        # here. The renderer halves the product in a new scope, and that layout renders for real.
        searched, searched_data = add_camera(["rgb", "distance_to_image_plane"], "auto")
        failed_scope = searched.render_scope_name
        (failed,) = searched.render_product_paths
        failing.add(failed)
        write_texture_settings(failed)
        render([(searched, searched_data)])
        assert [product.num_envs for product in searched.products] == [3, 2]
        # The new render products have the settings that the script wrote onto the failed one. Another render
        # product has its default settings, so the comparison sees a missing copy.
        (single, _), _ = pairs[0]
        assert read_texture_settings(failed) != read_texture_settings(single.render_product_paths[0])
        for path in searched.render_product_paths:
            assert read_texture_settings(path) == read_texture_settings(failed)
        assert not failing & renderer.backend.render_products
        assert submissions[-1] == renderer.backend.render_products
        check_depth(searched_data)
        (_, reference), _ = pairs[0]
        _assert_split_outputs_match(reference.output, searched_data.output, searched.spec.cfg.data_types)

        # Cleanup discards every render product of the sensor. The failed layout stays in the scene until then.
        # The remaining sensors do not render again here. The multi-camera test checks rendering after a cleanup.
        assert _camera_scope_exists(renderer, failed_scope, use_ovstage)
        while cameras:
            rd, _ = cameras.pop()
            renderer.cleanup(rd)
            assert not _camera_scope_exists(renderer, rd.render_scope_name, use_ovstage)
            assert renderer.backend.render_products == {
                path for other, _ in cameras for path in other.render_product_paths
            }
        assert not _camera_scope_exists(renderer, failed_scope, use_ovstage)
    finally:
        renderer.close()
        SimulationContext.instance().close_backend(renderer.backend)
        if use_ovstage:
            SimulationContext.instance().close_backend(renderer.scene)


@pytest.mark.nightly
@pytest.mark.integration
@pytest.mark.rendering
def test_ovrtx_split_search_recovers_from_a_real_failed_frame(monkeypatch, caplog):
    """A real failed first frame of OVRTX starts the search, so the error text of OVRTX still matches."""
    import ovrtx

    from pxr import Gf, UsdGeom

    if not torch.cuda.is_available():
        pytest.skip("OVRTX rendering requires CUDA")
    device = "cuda:0"
    if torch.cuda.get_device_properties(torch.device(device)).total_memory < 16 * 1024**3:
        pytest.skip("The failed frame allocates its oversized buffer first and needs about 13 GB of GPU memory")
    num_envs, image_size, spp = 4, 1024, 40
    SimulationContext.instance().device = device
    env_template = "/World/envs/env_{}"
    stage, renderer = _make_live_scene(env_template, num_envs, num_envs, OVRTXRendererCfg())
    UsdGeom.Camera.Define(stage, env_template.format(0) + "/cam0").AddTranslateOp().Set(Gf.Vec3d(0, 0, 5))
    UsdGeom.Cube.Define(stage, env_template.format(0) + "/cube").CreateSizeAttr(_SPLIT_CUBE_SIZE)

    errors = []
    native_step = ovrtx.Renderer.step

    def recording_step(renderer, render_products, *args, **kwargs):
        try:
            return native_step(renderer, render_products, *args, **kwargs)
        except RuntimeError as error:
            errors.append(str(error))
            raise

    monkeypatch.setattr(ovrtx.Renderer, "step", recording_step)
    try:
        renderer.prepare_stage(stage, num_envs)
        camera_cfg = _make_camera_cfg(["rgb"])
        camera_cfg.height = camera_cfg.width = image_size
        camera_cfg.render_settings = {"omni:rtx:rtpt:spp": ("Int", spp), "omni:rtx:post:aa:op": ("Token", "rtxaa")}
        positions = torch.tensor([[0.0, 0.0, 5.0]] * num_envs, device=device)
        rd, data = _add_live_camera(
            renderer, camera_cfg, tuple(env_template.format(i) + "/cam0" for i in range(num_envs)), positions
        )

        with caplog.at_level(logging.WARNING):
            renderer.render_batch([rd])
        renderer.read_output(rd, data)

        assert len(errors) == 1 and ovrtx_renderer_module._FAILED_FRAME_TEXT in errors[0], errors
        assert [product.num_envs for product in rd.products] == [2, 2]
        assert any("ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT=2 " in record.getMessage() for record in caplog.records)
        # The environments show the same scene, so each one has the same mean color, and none stays black.
        means = data.output["rgb"].torch.float().mean(dim=(1, 2, 3))
        assert means.min() > 0
        torch.testing.assert_close(means, means[:1].expand(num_envs), atol=1.0, rtol=0)
    finally:
        renderer.close()
        SimulationContext.instance().close_backend(renderer.backend)
