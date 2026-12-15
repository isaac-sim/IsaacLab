# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for typed visual-material writes into OVRTX-owned scenes."""

import contextlib
import importlib.util
from types import SimpleNamespace

import pytest
import torch
import warp as wp

_REQUIRED_MODULES = ("isaaclab_ov", "ovrtx")
_MISSING_MODULES = [module for module in _REQUIRED_MODULES if importlib.util.find_spec(module) is None]

pytestmark = [
    pytest.mark.skipif(bool(_MISSING_MODULES), reason=f"requires optional modules: {', '.join(_MISSING_MODULES)}"),
    pytest.mark.ov,
]

_HAS_LEGACY_BINDINGS = False
if not _MISSING_MODULES:
    from isaaclab_ov.renderers.ovrtx_compat import requires_ovstage
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXBackend, OVRTXRenderer
    from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXRendererCfg

    from isaaclab.renderers.base_renderer import VisualMaterialBatch

    _HAS_LEGACY_BINDINGS = not requires_ovstage()


class _Completion:
    def __init__(self, callback=None):
        self.wait_count = 0
        self._callback = callback

    def wait(self):
        self.wait_count += 1
        if self._callback is not None:
            self._callback()


class _NativeRecorder:
    def __init__(self, events: list[str]):
        self.events = events
        self.bindings = []
        self.writes = []

    def bind_attribute(self, prim_paths, attribute_name, **kwargs):
        binding = _NativeBinding(self, tuple(prim_paths), attribute_name, kwargs)
        self.bindings.append(binding)
        return binding

    def step(self, **kwargs):
        self.events.append("step")
        return {path: SimpleNamespace(frames=[object()]) for path in kwargs["render_products"]}

    def step_async(self, **kwargs):
        result = self.step(**kwargs)
        return SimpleNamespace(wait=lambda: SimpleNamespace(fetch=lambda: result))


class _NativeBinding:
    def __init__(self, recorder, prim_paths, attribute_name, kwargs):
        self.recorder = recorder
        self.prim_paths = prim_paths
        self.attribute_name = attribute_name
        self.kwargs = kwargs
        self.unbound = False

    def write_async(self, tensor, **kwargs):
        self.recorder.events.append(f"write:{self.attribute_name}")
        completion = _Completion(lambda: self.recorder.events.append(f"wait:{self.attribute_name}"))
        self.recorder.writes.append((self, tensor, kwargs, completion))
        return completion

    def unbind(self):
        self.unbound = True


class _OvstageRecorder:
    def __init__(self, events: list[str]):
        self.events = events
        self.writes = []
        self.completions = []
        self.released = []

    @contextlib.contextmanager
    def query_from_path_list(self, path_list):
        query = f"query:{path_list}"
        try:
            yield query
        finally:
            self.release_query(query).wait()

    def write_attribute(self, query, attribute_name, **kwargs):
        self.events.append(f"write:{attribute_name}")
        completion = _Completion(lambda: self.events.append(f"wait:{attribute_name}"))
        self.writes.append((query, attribute_name, kwargs, completion))
        self.completions.append(completion)
        return completion

    def release_query(self, query):
        self.released.append(query)
        return _Completion()

    def advance_write_floor(self, **kwargs):
        self.events.append("floor")
        return _Completion(lambda: self.events.append("wait:floor"))


class _PathRecorder:
    def __init__(self):
        self.created = []
        self.destroyed = []

    def create_path_list_from_strings(self, paths):
        path_list = tuple(paths)
        self.created.append(path_list)
        return path_list

    def destroy_path_list(self, path_list):
        self.destroyed.append(path_list)


def _renderer(*, use_ovstage: bool = False):
    events: list[str] = []

    renderer = OVRTXRenderer.__new__(OVRTXRenderer)
    renderer.backend = OVRTXBackend.__new__(OVRTXBackend)
    renderer.backend.cfg = SimpleNamespace(use_ovstage=use_ovstage)
    renderer.backend.render_products = set()
    renderer.backend.unrendered = {}
    renderer.backend.rendered_step = 0
    renderer.backend.lidars = {}
    renderer.backend.cameras = {}
    renderer.backend.scene_revision = 0
    renderer.scene = renderer.backend
    renderer._initialized_scene = True
    renderer._needs_transform_initialization = False
    renderer.backend.renderer = _NativeRecorder(events)
    renderer._visual_material_writer_ref = None
    renderer.cfg = OVRTXRendererCfg()
    renderer._sim = SimpleNamespace(get_physics_dt=lambda: 1.0 / 60.0, get_physics_step_count=lambda: 1)
    renderer._camera_render_data = {}
    if use_ovstage:
        from isaaclab_ov.stage import OvstageBackend

        renderer.scene = OvstageBackend.__new__(OvstageBackend)
        renderer.scene.stage = _OvstageRecorder(events)
        renderer.scene.paths = _PathRecorder()
        renderer.scene.ordinal = 7
    return renderer, events


def _batch(channel: str, input_names: tuple[str, ...], values: torch.Tensor) -> VisualMaterialBatch:
    material_paths = tuple(f"/Looks/{channel}_{index}" for index in range(len(values)))
    return VisualMaterialBatch(
        channel,
        material_paths,
        tuple(f"{path}/Shader" for path in material_paths),
        input_names,
        values,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skipif(not _HAS_LEGACY_BINDINGS, reason="requires renderer-owned OVRTX bindings")
def test_legacy_compiles_typed_bindings_and_publishes_selected_channels_zero_copy():
    from ovrtx import DataAccess

    renderer, _events = _renderer()
    colors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], device="cuda")
    roughness = torch.tensor([0.1, 0.9], device="cuda")
    texture_scale = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda")
    writer = renderer.visual_material_writer(
        (
            _batch("color", ("diffuse_color_constant", "diffuse_color_constant", "diffuseColor"), colors),
            _batch("roughness", ("roughness", "roughness"), roughness),
            _batch("texture_scale", ("texture_scale", "texture_scale"), texture_scale),
        )
    )

    writer(
        {"texture_scale": torch.tensor([0], dtype=torch.int32, device="cuda")},
        torch.tensor([0], dtype=torch.int32, device="cuda"),
    )
    assert renderer.backend.renderer.writes == []
    assert len(renderer.backend.renderer.bindings) == 4
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.default_stream())):
        writer.publish()

    writes = {write[0].attribute_name: write for write in renderer.backend.renderer.writes}
    assert set(writes) == {"inputs:texture_scale"}
    write = writes["inputs:texture_scale"]
    assert write[1].untyped_storage().data_ptr() == texture_scale.untyped_storage().data_ptr()
    assert write[2]["data_access"] is DataAccess.ASYNC
    assert write[2]["cuda_event"] == writer._event.cuda_event
    assert write[2]["cuda_stream"] == 1
    writer.drain()
    assert all(write[3].wait_count == 1 for write in renderer.backend.renderer.writes)


@pytest.mark.skipif(importlib.util.find_spec("ovstage") is None, reason="requires optional module: ovstage")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ovstage_compiles_queries_and_publishes_selected_channel_zero_copy():
    renderer, _events = _renderer(use_ovstage=True)
    roughness = torch.tensor([0.2, 0.8], device="cuda")
    writer = renderer.visual_material_writer((_batch("roughness", ("roughness", "roughness"), roughness),))
    writer(
        {"roughness": torch.tensor([0], dtype=torch.int32, device="cuda")},
        torch.tensor([1], dtype=torch.int32, device="cuda"),
    )

    assert renderer.scene.stage.writes == []
    writer.publish()

    assert len(renderer.scene.stage.writes) == 1
    query, attribute_name, kwargs, completion = renderer.scene.stage.writes[0]
    assert query == f"query:{renderer.scene.paths.created[0]}"
    assert attribute_name == "inputs:roughness"
    assert kwargs["tensors"].untyped_storage().data_ptr() == roughness.untyped_storage().data_ptr()
    assert kwargs["ordinal"] == 7
    assert kwargs["is_array"] is False
    assert kwargs["cuda_event"] == writer._event.cuda_event
    writer.drain()
    assert completion.wait_count == 1


@pytest.mark.parametrize(
    ("use_ovstage", "expected_events"),
    (
        (False, ["publish", "step", "drain"]),
        (True, ["publish", "floor", "wait:floor", "drain", "step"]),
    ),
)
def test_render_publishes_and_drains_material_writes_at_backend_boundary(use_ovstage, expected_events):
    renderer, events = _renderer(use_ovstage=use_ovstage)
    paths = ("/Render/Product0", "/Render/Product1")
    renderer._camera_render_data = {
        path: SimpleNamespace(
            render_product_paths=(path,),
            warp_buffers={},
            first_frame_error=None,
            spec=SimpleNamespace(pose=None),
            kept=None,
        )
        for path in paths
    }
    renderer.backend.render_products = set(paths)
    renderer._process_render_frames = lambda *args: None

    class Writer:
        def publish(self):
            events.append("publish")

        def drain(self):
            events.append("drain")

    writer = Writer()
    renderer._visual_material_writer_ref = lambda: writer
    renderer.render_batch(paths)

    assert events == expected_events


@pytest.mark.parametrize(
    ("failure", "expected_events"),
    (("publish", ["publish", "drain"]), ("floor", ["publish", "floor", "drain"])),
)
def test_ovstage_drain_does_not_mask_publish_or_floor_failure(failure, expected_events):
    renderer, events = _renderer(use_ovstage=True)
    path = "/RenderCamera_0/Product"
    renderer._camera_render_data = {
        path: SimpleNamespace(
            render_product_paths=(path,), first_frame_error=None, spec=SimpleNamespace(pose=None), kept=None
        )
    }

    class Writer:
        def publish(self):
            events.append("publish")
            if failure == "publish":
                raise ValueError("publish failed")

        def drain(self):
            events.append("drain")
            raise RuntimeError("drain failed")

    writer = Writer()
    renderer._visual_material_writer_ref = lambda: writer

    def advance_write_floor(**_kwargs):
        events.append("floor")
        raise ValueError("floor failed")

    renderer.scene.stage.advance_write_floor = advance_write_floor
    with pytest.raises(ValueError, match=failure):
        renderer.render(path)

    assert events == expected_events


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "use_ovstage",
    [
        pytest.param(False, marks=pytest.mark.skipif(not _HAS_LEGACY_BINDINGS, reason="requires legacy bindings")),
        True,
    ],
)
def test_writer_close_drains_and_releases_compiled_addresses(use_ovstage):
    renderer, _events = _renderer(use_ovstage=use_ovstage)
    writer = renderer.visual_material_writer((_batch("roughness", ("roughness",), torch.zeros(1, device="cuda")),))
    writer(None)
    writer.publish()
    writer.close()

    writer.close()
    if use_ovstage:
        assert renderer.scene.stage.released == [f"query:{paths}" for paths in renderer.scene.paths.created]
        assert renderer.scene.paths.destroyed == renderer.scene.paths.created
        assert all(op.wait_count == 1 for op in renderer.scene.stage.completions)
    else:
        assert all(binding.unbound for binding in renderer.backend.renderer.bindings)
        assert all(write[3].wait_count == 1 for write in renderer.backend.renderer.writes)


@pytest.mark.parametrize("values", [torch.zeros(1, dtype=torch.float64), torch.zeros(1, 4)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compilation_rejects_unsupported_device_buffers_before_backend_mutation(values):
    renderer, _events = _renderer()
    valid = _batch("color", ("diffuseColor",), torch.zeros(1, 3, device="cuda"))
    invalid = _batch("unsupported", ("value",), values.to(device="cuda"))

    with pytest.raises(TypeError, match="float, float2, or float3"):
        renderer.visual_material_writer((valid, invalid))

    assert renderer._visual_material_writer_ref is None
    assert renderer.backend.renderer.bindings == []


def test_compilation_rejects_host_buffers_without_fallback():
    renderer, _events = _renderer()
    with pytest.raises(RuntimeError, match="one CUDA device"):
        renderer.visual_material_writer((_batch("color", ("diffuseColor",), torch.zeros(1, 3)),))

    assert renderer._visual_material_writer_ref is None
    assert renderer.backend.renderer.bindings == []


def test_writer_factory_requires_ingested_detached_scene():
    renderer, _events = _renderer()
    renderer._initialized_scene = False
    assert renderer.visual_material_writer is None
    renderer._initialized_scene = True
    assert callable(renderer.visual_material_writer)
