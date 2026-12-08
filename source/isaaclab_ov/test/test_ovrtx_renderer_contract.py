# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for selective OVRTX lidar output publication."""

import contextlib
import importlib.util
import types
from unittest.mock import MagicMock

import pytest
import warp as wp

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
    from isaaclab_ov.renderers import OVRTXBackendCfg, OVRTXRendererCfg  # noqa: E402
    from isaaclab_ov.renderers import ovrtx_renderer as ovrtx_renderer_module  # noqa: E402
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXBackend, OVRTXRenderer  # noqa: E402
else:
    OVRTXRenderer = None
    OVRTXRendererCfg = None
    ovrtx_renderer_module = None


def _make_renderer_without_backend() -> OVRTXRenderer:
    renderer = OVRTXRenderer.__new__(OVRTXRenderer)
    renderer.cfg = OVRTXRendererCfg()
    renderer.backend = OVRTXBackend.__new__(OVRTXBackend)
    renderer.backend.cfg = OVRTXBackendCfg(
        scene_key=renderer.cfg,
        use_ovstage=False,
        read_gpu_transforms=True,
        device="cpu",
    )
    renderer.backend.render_products = set()
    renderer.backend.renderer = MagicMock()
    renderer._warp_device = types.SimpleNamespace(stream=types.SimpleNamespace(cuda_stream=0))
    return renderer


def test_lidar_render_forwards_environment_mask():
    """A lidar render forwards the due-environment mask to output publication."""
    from isaaclab.sensors import LidarData

    renderer = _make_renderer_without_backend()
    lidar = types.SimpleNamespace(render_product_path="/Render/Lidar", update_period=0.1)
    renderer.backend.render_products.add(lidar.render_product_path)
    products = {lidar.render_product_path: types.SimpleNamespace(frames=[])}
    renderer.backend.renderer.step.return_value = products
    renderer._publish_lidar_output = MagicMock()
    data = LidarData(1, 1, "cpu")
    env_mask = wp.ones(1, dtype=wp.bool, device="cpu")

    renderer.render_lidar(lidar, data, env_mask=env_mask)

    renderer.backend.renderer.step.assert_called_once_with(
        render_products={lidar.render_product_path},
        delta_time=0.1,
    )
    renderer._publish_lidar_output.assert_called_once_with(lidar, products, data, env_mask=env_mask)


def test_lidar_output_readback_forwards_environment_mask(monkeypatch):
    """Publishing a lidar frame forwards the mask to the mapped point-cloud copy."""
    from isaaclab.sensors import LidarData

    renderer = _make_renderer_without_backend()
    renderer._copy_mapped_lidar_point_cloud = MagicMock()
    lidar = ovrtx_renderer_module.OVRTXLidarRenderData("Lidar", 0.1, ["/Lidar"])
    point_cloud = object()
    products = {
        lidar.render_product_path: types.SimpleNamespace(
            frames=[types.SimpleNamespace(end_time=0.1, render_vars={lidar.point_cloud_path: point_cloud})]
        )
    }
    data = LidarData(1, 1, "cpu")
    env_mask = wp.ones(1, dtype=wp.bool, device="cpu")

    renderer._publish_lidar_output(lidar, products, data, env_mask=env_mask)

    renderer._copy_mapped_lidar_point_cloud.assert_called_once_with(
        point_cloud,
        data,
        ovrtx_renderer_module.Device.CPU,
        env_mask=env_mask,
    )


@pytest.mark.parametrize(
    ("gpu_side", "cuda_stream", "expected_stream", "consumer_fails"),
    [(True, 0, 1, False), (True, 99, 99, True), (False, 0, 1, False)],
)
def test_ovrtx_lidar_map_orders_the_copy_against_map_release(
    monkeypatch, gpu_side, cuda_stream, expected_stream, consumer_fails
):
    """Order CUDA lidar copies after rendering and release after the copy, including when it raises."""
    events = []

    class _Mapped:
        wait_event = object()

        def wait(self):
            events.append("wait")

        def unmap(self, *, stream):
            events.append(("release", stream))

        def __contains__(self, key):
            return key == "Coordinates"

        def __getitem__(self, key):
            return types.SimpleNamespace(shape=(4, 3))

    mapped = _Mapped()
    point_cloud = types.SimpleNamespace(map=MagicMock(return_value=mapped))
    monkeypatch.setattr(ovrtx_renderer_module, "_gpu_side_render_var_sync_enabled", lambda: gpu_side)

    def consume(*_args, **kwargs):
        assert kwargs["env_mask"] is env_mask
        events.append("consume")
        if consumer_fails:
            raise ValueError("consumer failed")

    monkeypatch.setattr(ovrtx_renderer_module, "copy_tiled_point_cloud", consume)

    renderer = _make_renderer_without_backend()
    renderer._warp_device = types.SimpleNamespace(stream=types.SimpleNamespace(cuda_stream=cuda_stream))
    lidar_data = types.SimpleNamespace(
        points=types.SimpleNamespace(torch=object()),
        intensity=types.SimpleNamespace(torch=object()),
        valid=types.SimpleNamespace(torch=object()),
    )
    env_mask = object()
    context = pytest.raises(ValueError, match="consumer failed") if consumer_fails else contextlib.nullcontext()
    with context:
        renderer._copy_mapped_lidar_point_cloud(
            point_cloud,
            lidar_data,
            ovrtx_renderer_module.Device.CUDA,
            env_mask=env_mask,
        )

    assert point_cloud.map.call_args.kwargs["sync_stream"] == (expected_stream if gpu_side else 0)
    assert events == ([] if gpu_side else ["wait"]) + ["consume", ("release", expected_stream)]
