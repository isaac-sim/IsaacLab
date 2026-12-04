# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for :mod:`isaaclab.utils.images`."""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch
import warp as wp

import isaaclab.utils.images as images_utils
from isaaclab.test.utils import test_devices

pytestmark = pytest.mark.unit

wp.config.quiet = True
wp.init()


@pytest.fixture(params=test_devices())
def device(request):
    """Device for tests that reach the Warp kernel; PyTorch-only paths override it with CPU."""
    return request.param


cpu_only = pytest.mark.parametrize("device", ["cpu"])
"""Run a PyTorch-only path once on CPU instead of on every device."""


class TestPredicates:
    """The is_* dispatch predicates."""

    @pytest.mark.parametrize(
        "data_type",
        ["rgb", "rgba", "albedo", "simple_shading_constant_diffuse", "simple_shading_diffuse_mdl"],
    )
    def test_is_rgb_like_matches(self, data_type):
        from isaaclab.utils.images import is_rgb_like

        assert is_rgb_like(data_type)

    @pytest.mark.parametrize("data_type", ["depth", "distance_to_camera", "normals", "semantic_segmentation"])
    def test_is_rgb_like_rejects_non_rgb(self, data_type):
        from isaaclab.utils.images import is_rgb_like

        assert not is_rgb_like(data_type)

    @pytest.mark.parametrize("data_type", ["depth", "depth_linear", "distance_to_camera", "distance_to_plane"])
    def test_is_depth_like_matches(self, data_type):
        from isaaclab.utils.images import is_depth_like

        assert is_depth_like(data_type)

    @pytest.mark.parametrize("data_type", ["rgb", "albedo", "normals"])
    def test_is_depth_like_rejects(self, data_type):
        from isaaclab.utils.images import is_depth_like

        assert not is_depth_like(data_type)

    @pytest.mark.parametrize("data_type", ["normals", "normals_object_frame"])
    def test_is_normals_like_matches(self, data_type):
        from isaaclab.utils.images import is_normals_like

        assert is_normals_like(data_type)

    @pytest.mark.parametrize("data_type", ["rgb", "albedo", "depth", "distance_to_camera"])
    def test_is_normals_like_rejects(self, data_type):
        from isaaclab.utils.images import is_normals_like

        assert not is_normals_like(data_type)


class TestNormalizeCameraImageRGBLike:
    """RGB-like dispatch: rgb, albedo, simple_shading_*."""

    def test_uint8_routes_to_warp_fast_path(self, device):
        """uint8 contiguous 4D input goes through the Warp kernel and produces ``(x/255 - per-image mean)``."""
        from isaaclab.utils.images import normalize_camera_image

        torch.manual_seed(0)
        src = torch.randint(0, 255, (2, 8, 8, 3), dtype=torch.uint8, device=device)
        with patch.object(images_utils, "_normalize_uint8", wraps=images_utils._normalize_uint8) as warp_normalize:
            out = normalize_camera_image(src, "rgb")
        warp_normalize.assert_called_once()

        expected = src.float() / 255.0
        expected = expected - torch.mean(expected, dim=(1, 2), keepdim=True)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
        assert out.dtype == torch.float32

    def test_uint8_preallocated_output_reused(self, device):
        """``out`` kwarg is forwarded so callers can reuse storage."""
        from isaaclab.utils.images import normalize_camera_image

        src = torch.randint(0, 255, (2, 8, 8, 6), dtype=torch.uint8, device=device)
        out = torch.empty(src.shape, dtype=torch.float32, device=device)
        ptr = out.data_ptr()
        result = normalize_camera_image(src, "rgb", out=out)
        assert result is out
        assert result.data_ptr() == ptr

    @cpu_only
    def test_float_input_takes_pytorch_fallback(self, device):
        """Non-uint8 input routes through the PyTorch fallback with equivalent math."""
        from isaaclab.utils.images import normalize_camera_image

        torch.manual_seed(0)
        src_f = torch.randint(0, 255, (2, 8, 8, 3), dtype=torch.uint8, device=device).float()
        out = normalize_camera_image(src_f, "rgb")

        expected = src_f / 255.0
        expected = expected - torch.mean(expected, dim=(1, 2), keepdim=True)
        torch.testing.assert_close(out, expected)
        assert out.dtype == torch.float32

    @cpu_only
    def test_non_contiguous_uint8_takes_pytorch_fallback(self, device):
        """Strided uint8 input falls back instead of raising in the Warp wrapper."""
        from isaaclab.utils.images import normalize_camera_image

        torch.manual_seed(0)
        base = torch.randint(0, 255, (2, 8, 8, 12), dtype=torch.uint8, device=device)
        src = base[..., ::2]
        assert not src.is_contiguous()
        out = normalize_camera_image(src, "rgb")

        ref = src.float() / 255.0
        expected = ref - torch.mean(ref, dim=(1, 2), keepdim=True)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)

    def test_bchw_uint8_routes_to_warp_fast_path(self, device):
        """``channel_dim=1`` produces a BCHW-correct normalize via the Warp fast path."""
        from isaaclab.utils.images import normalize_camera_image

        torch.manual_seed(0)
        src = torch.randint(0, 255, (2, 3, 8, 8), dtype=torch.uint8, device=device)
        out = normalize_camera_image(src, "rgb", channel_dim=1)

        expected = src.float() / 255.0
        expected = expected - torch.mean(expected, dim=(2, 3), keepdim=True)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
        assert out.dtype == torch.float32

    @cpu_only
    def test_bchw_float_input_takes_pytorch_fallback(self, device):
        """Non-uint8 BCHW input routes through the PyTorch fallback with BCHW reduction axes."""
        from isaaclab.utils.images import normalize_camera_image

        torch.manual_seed(0)
        src_f = torch.randint(0, 255, (2, 3, 8, 8), dtype=torch.uint8, device=device).float()
        out = normalize_camera_image(src_f, "rgb", channel_dim=1)

        expected = src_f / 255.0
        expected = expected - torch.mean(expected, dim=(2, 3), keepdim=True)
        torch.testing.assert_close(out, expected)


class TestNormalizeCameraImageSegmentation:
    """Segmentation dispatch, keyed on the tensor dtype rather than on the ``colorize`` flag."""

    def test_colorized_semantic_segmentation_is_normalized(self, device):
        """RGBA uint8 semantic segmentation produces a float32 normalized image."""
        from isaaclab.utils.images import normalize_camera_image

        torch.manual_seed(0)
        src = torch.randint(0, 255, (2, 8, 8, 4), dtype=torch.uint8, device=device)
        out = normalize_camera_image(src, "semantic_segmentation")

        expected = src.float() / 255.0
        expected = expected - torch.mean(expected, dim=(1, 2), keepdim=True)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
        assert out.dtype == torch.float32

    @cpu_only
    def test_non_colorized_semantic_segmentation_is_cast_to_float(self, device):
        """int32 label-id segmentation is cast to float32 with the ids left untouched.

        Non-colorized segmentation is ``int32`` for every renderer, and feeding it to a
        convolution raises ``Input type (int) and bias type (float) should be the same``.
        """
        from isaaclab.utils.images import normalize_camera_image

        torch.manual_seed(0)
        src = torch.randint(0, 4, (2, 8, 8, 1), dtype=torch.int32, device=device)
        out = normalize_camera_image(src, "semantic_segmentation")

        assert out.dtype == torch.float32
        torch.testing.assert_close(out, src.to(torch.float32))


class TestNormalizeDepth:
    """Depth normalization: invalid-pixel replacement and optional rescaling."""

    @cpu_only
    @pytest.mark.parametrize("data_type", ["depth", "distance_to_camera", "distance_to_plane"])
    def test_dispatch_replaces_invalid_with_zero(self, device, data_type):
        """NaN and infinite depth become zero in a new tensor; the camera buffer is left untouched."""
        from isaaclab.utils.images import normalize_camera_image

        src = torch.tensor([[1.0, float("inf"), 3.0], [float("nan"), 2.0, -float("inf")]], device=device)
        original = src.clone()
        out = normalize_camera_image(src, data_type)
        torch.testing.assert_close(out, torch.tensor([[1.0, 0.0, 3.0], [0.0, 2.0, 0.0]], device=device))
        torch.testing.assert_close(src, original, equal_nan=True)

    @cpu_only
    def test_max_depth_clips_and_scales(self, device):
        from isaaclab.utils.images import normalize_depth

        src = torch.tensor([0.0, 5.0, 20.0, float("inf")], device=device)
        out = normalize_depth(src, invalid_value=10.0, max_depth=10.0)
        torch.testing.assert_close(out, torch.tensor([0.0, 0.5, 1.0, 1.0], device=device))

    @cpu_only
    def test_tanh_scale(self, device):
        from isaaclab.utils.images import normalize_depth

        src = torch.tensor([0.0, 2.0, float("nan")], device=device)
        out = normalize_depth(src, invalid_value=float("inf"), tanh_scale=2.0)
        torch.testing.assert_close(out, torch.tensor([-0.5, math.tanh(1.0) - 0.5, 0.5], device=device))

    @pytest.mark.kitless
    @cpu_only
    @pytest.mark.parametrize("name", ["max_depth", "tanh_scale"])
    @pytest.mark.parametrize("scale", [0.0, float("inf"), float("nan")])
    def test_rejects_invalid_rescaling(self, device: str, name: str, scale: float) -> None:
        from isaaclab.utils.images import normalize_depth

        src = torch.tensor([0.0, 1.0], device=device)
        original = src.clone()
        with pytest.raises(ValueError, match=f"{name} must be finite and nonzero"):
            normalize_depth(src, **{name: scale})
        torch.testing.assert_close(src, original)

    @pytest.mark.kitless
    @cpu_only
    @pytest.mark.parametrize(
        "name, expected", [("max_depth", [1.0, 1.0]), ("tanh_scale", [-0.5, -math.tanh(1.0) - 0.5])]
    )
    def test_negative_rescaling_deprecation(self, device: str, name: str, expected: list[float]) -> None:
        from isaaclab.utils.images import normalize_depth

        src = torch.tensor([0.0, 1.0], device=device)
        with pytest.warns(FutureWarning, match=f"Negative {name} is deprecated"):
            out = normalize_depth(src, **{name: -1.0})
        torch.testing.assert_close(out, torch.tensor(expected, device=device))
        torch.testing.assert_close(src, torch.tensor([0.0, 1.0], device=device))

    @cpu_only
    def test_rejects_both_rescalings(self, device):
        from isaaclab.utils.images import normalize_depth

        with pytest.raises(ValueError, match="at most one"):
            normalize_depth(torch.zeros(1, device=device), max_depth=1.0, tanh_scale=1.0)


class TestNormalizeCameraImageNormals:
    """Normals dispatch: ``[-1, 1] -> [0, 1]``."""

    @cpu_only
    def test_range_remap(self, device):
        from isaaclab.utils.images import normalize_camera_image

        src = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=device)
        out = normalize_camera_image(src, "normals")
        expected = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=device)
        torch.testing.assert_close(out, expected)


class TestNormalizeCameraImagePassthrough:
    """Unknown data_types return the input unchanged."""

    @cpu_only
    @pytest.mark.parametrize("data_type", ["instance_segmentation", "motion_vectors"])
    def test_unknown_type_passthrough(self, device, data_type):
        from isaaclab.utils.images import normalize_camera_image

        src = torch.ones((2, 4, 4, 3), device=device)
        out = normalize_camera_image(src, data_type)
        assert out is src


@cpu_only
class TestNormalizeCameraOutputForDisplay:
    """Display normalization for capture and golden-image workflows."""

    def test_rgb_scales_to_unit_range(self, device):
        from isaaclab.utils.images import normalize_camera_output_for_display

        src = torch.tensor([[[[0.0, 127.0, 255.0]]]], device=device)
        out = normalize_camera_output_for_display(src, "rgb")
        expected = torch.tensor([[[[0.0, 127.0 / 255.0, 1.0]]]], device=device)
        torch.testing.assert_close(out, expected)

    @pytest.mark.parametrize(
        "data_type", ["depth", "distance_to_camera", "distance_to_image_plane", "rgb_hdr", "depth_custom"]
    )
    def test_depth_hdr_reference_bounds_and_default_display(self, device: str, data_type: str) -> None:
        from isaaclab.utils.images import normalize_camera_output_for_display

        src = torch.tensor([0.0, 2.0, float("inf"), 4.0, float("nan")], device=device)
        finite_src = torch.tensor([0.0, 2.0, 0.0, 4.0, 0.0], device=device)
        prepared = normalize_camera_output_for_display(finite_src, data_type, value_range=(0.0, 1.0))
        torch.testing.assert_close(prepared, finite_src)
        out = normalize_camera_output_for_display(src, data_type)
        expected = (
            src / 255.0
            if data_type in ("rgb_hdr", "depth_custom")
            else torch.tensor([0.0, 0.5, 0.0, 1.0, 0.0], device=device)
        )
        torch.testing.assert_close(out, expected, equal_nan=True)
        torch.testing.assert_close(
            normalize_camera_output_for_display(finite_src, data_type, value_range=(0.0, 4.0)),
            torch.tensor([0.0, 0.5, 0.0, 1.0, 0.0], device=device),
        )

    @pytest.mark.parametrize("value_range", [(float("nan"), 1.0), (0.0, float("inf")), (3.0, 2.0), (2.0, 2.0)])
    def test_invalid_reference_bounds_use_default_display(self, device: str, value_range: tuple[float, float]) -> None:
        from isaaclab.utils.images import normalize_camera_output_for_display

        output = normalize_camera_output_for_display(
            torch.tensor([2.0, 4.0], device=device), "depth", value_range=value_range
        )
        torch.testing.assert_close(output, torch.tensor([0.5, 1.0], device=device))

    def test_depth_handles_all_nonfinite_values(self, device):
        from isaaclab.utils.images import normalize_camera_output_for_display

        src = torch.tensor([float("inf"), float("nan")], device=device)
        out = normalize_camera_output_for_display(src, "depth")
        torch.testing.assert_close(out, torch.zeros_like(src))

    def test_albedo_keeps_rgb_channels(self, device):
        from isaaclab.utils.images import normalize_camera_output_for_display

        src = torch.tensor([[[[255.0, 128.0, 64.0, 9.0]]]], device=device)
        out = normalize_camera_output_for_display(src, "albedo")
        expected = torch.tensor([[[[1.0, 128.0 / 255.0, 64.0 / 255.0]]]], device=device)
        torch.testing.assert_close(out, expected)

    def test_motion_vectors_map_uv_to_rgb(self, device):
        from isaaclab.utils.images import normalize_camera_output_for_display

        # (u, v) offsets are clamped to [-1, 1], remapped to [0, 1], and packed with a zero B channel.
        # Values outside [-1, 1] saturate (e.g. 4.0 -> 1.0, -2.0 -> 0.0 after remap).
        src = torch.tensor([[[[4.0, -2.0], [0.0, 4.0]]]], device=device)
        out = normalize_camera_output_for_display(src, "motion_vectors")
        expected = torch.tensor([[[[1.0, 0.0, 0.0], [0.5, 1.0, 0.0]]]], device=device)
        assert out.shape[-1] == 3
        torch.testing.assert_close(out, expected)


@cpu_only
class TestMakeCameraOutputGrid:
    """Grid composition for multi-env camera capture."""

    def test_single_batch_produces_channel_first_grid(self, device):
        from isaaclab.utils.images import make_camera_output_grid

        images = torch.ones((1, 2, 3, 3), device=device)
        grid = make_camera_output_grid(images)
        assert grid.shape == (3, 2, 3)


def test_resize_preserves_dtype_device_and_storage_ownership() -> None:
    """No-op resizing borrows input storage; resizing allocates and rounds integer pixels."""
    image = torch.arange(16, dtype=torch.uint8).reshape(1, 4, 4, 1)
    assert images_utils.resize_images(image) is image
    resized = images_utils.resize_images(image, height=2, width=3)
    assert resized.shape == (1, 2, 3, 1)
    assert resized.dtype == image.dtype and resized.device == image.device
    original = image.clone()
    resized.zero_()
    torch.testing.assert_close(image, original)

    # Integer pixels round to nearest; floating images keep their fractional values.
    pixels = torch.tensor([0, 3], dtype=torch.uint8).reshape(1, 1, 2, 1)
    assert images_utils.resize_images(pixels, width=3).flatten().tolist() == [0, 2, 3]
    assert images_utils.resize_images(pixels.float(), width=3).flatten().tolist() == [0, 1.5, 3]
