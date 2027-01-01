# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GelSight image rendering and tactile contact geometry."""

import os
import tempfile

import numpy as np
import pytest
import torch
from PIL import Image

from pxr import Usd, UsdGeom

from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_render import GelsightRender, compute_penetration_depth
from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor import sample_tactile_grid
from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor_cfg import GelSightRenderCfg, VisuoTactileSensorCfg


def test_compute_penetration_depth_saturates_at_one() -> None:
    depth = np.array([[-0.001, 0.001, 0.005]])
    image = compute_penetration_depth(depth, resolution=2)
    np.testing.assert_allclose(image, [[0.0, 0.0, 0.3, 0.3, 1.0, 1.0]] * 2)


def test_gelsight_render_custom_path_missing_file():
    """Test initializing GelsightRender with custom path when file doesn't exist."""
    # Assuming 'non_existent_path' is treated as a local path or Nucleus path
    # If we pass a path that definitely doesn't exist locally or on Nucleus, it should fail
    cfg = GelSightRenderCfg(
        base_data_path="non_existent_path",
        sensor_data_dir_name="dummy",
        image_height=100,
        image_width=100,
        mm_per_pixel=0.1,
    )
    # This should raise FileNotFoundError because the directory/files won't exist
    with pytest.raises(FileNotFoundError):
        GelsightRender(cfg, device="cpu")


def test_gelsight_render_custom_path_success():
    """Test initializing GelsightRender with valid custom path and files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = "gelsight_r15_data"
        full_dir = os.path.join(tmpdir, data_dir)
        os.makedirs(full_dir, exist_ok=True)

        # Create dummy configuration
        width, height = 10, 10
        cfg = GelSightRenderCfg(
            base_data_path=tmpdir,
            sensor_data_dir_name=data_dir,
            image_width=width,
            image_height=height,
            num_bins=5,
            mm_per_pixel=0.1,
        )

        # 1. Create dummy background image
        bg_path = os.path.join(full_dir, cfg.background_path)
        dummy_img = np.zeros((height, width, 3), dtype=np.uint8)
        dummy_img[:] = (19, 80, 142)
        Image.fromarray(dummy_img).save(bg_path, format="PNG")

        # 2. Create dummy calibration file
        calib_path = os.path.join(full_dir, cfg.calib_path)
        # Calibration gradients shape: (num_bins, num_bins, 6)
        dummy_grad = np.zeros((cfg.num_bins, cfg.num_bins, 6), dtype=np.float32)
        np.savez(calib_path, grad_r=dummy_grad, grad_g=dummy_grad, grad_b=dummy_grad)

        # Test initialization
        try:
            device = torch.device("cpu")
            render = GelsightRender(cfg, device=device)
            assert render is not None
            assert render.device == device
            # Verify loaded background dimensions
            np.testing.assert_array_equal(render.background, dummy_img)
        except Exception as e:
            pytest.fail(f"GelsightRender initialization failed with valid custom files: {e}")


@pytest.fixture
def gelsight_render_setup():
    """Fixture to set up GelsightRender for testing with default (Nucleus/Cache) files."""
    # Use default GelSight R1.5 configuration
    cfg = GelSightRenderCfg(
        sensor_data_dir_name="gelsight_r15_data", image_height=320, image_width=240, mm_per_pixel=0.0877
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Create render instance; skip only when the data files cannot be fetched
    try:
        render = GelsightRender(cfg, device=device)
    except OSError as e:
        pytest.skip(f"GelsightRender data files unavailable (likely network/Nucleus issue): {e}")
    yield render, device


def test_gelsight_render_compute(gelsight_render_setup):
    """Test the render method of GelsightRender."""
    render, device = gelsight_render_setup

    # Create dummy height map
    height, width = render.cfg.image_height, render.cfg.image_width
    height_map = torch.zeros((1, height, width), device=device, dtype=torch.float32)

    # Add some features to height map
    height_map[0, height // 4 : height // 2, width // 4 : width // 2] = 0.001  # 1mm bump

    # Render
    output = render.render(height_map)
    flat_output = render.render(torch.zeros_like(height_map))

    # Check output
    assert output is not None
    assert output.shape == (1, height, width, 3)
    assert output.dtype == torch.uint8
    # The bump changes the rendered image relative to a flat gel
    bump = (0, slice(height // 4, height // 2), slice(width // 4, width // 2))
    assert not torch.equal(output[bump], flat_output[bump])


@pytest.mark.unit
def test_tactile_grid_follows_the_contact_face():
    """A tilted pad under nonuniform scale keeps its grid and inward normal on the contact face."""
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/Body")
    body.AddTranslateOp().Set((1, 2, 3))
    body.AddRotateZOp().Set(90)
    mount = UsdGeom.Xform.Define(stage, "/Body/Mount")
    mount.AddTranslateOp().Set((0.01, 0, 0.02))
    mount.AddScaleOp().Set((2, 1, 1))
    pad = UsdGeom.Mesh.Define(stage, "/Body/Mount/Pad")
    pad.AddRotateYOp().Set(45)
    pad.AddScaleOp().Set((0.001, 0.001, 0.001))
    # The wider face at z = 2 mm is the contact side.
    pad.CreatePointsAttr(
        [(-3, -4, 0), (3, -4, 0), (3, 4, 0), (-3, 4, 0), (-4, -5, 2), (4, -5, 2), (4, 5, 2), (-4, 5, 2)]
    )
    pad.CreateFaceVertexCountsAttr([4] * 6)
    pad.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])

    cfg = VisuoTactileSensorCfg(tactile_array_size=(2, 3), tactile_margin=0.001)
    points, frame = sample_tactile_grid(body.GetPrim(), cfg)
    # Stretching X doubles the run of the 45° slope. The 10 mm Y span sets a 2 mm pitch.
    center = [10 + 2 * np.sqrt(2), 0, 20 + np.sqrt(2)]
    along = np.array([2, 0, -1]) / np.sqrt(5)
    inward = np.array([-1, 0, -2]) / np.sqrt(5)
    grid = [center + x * along + [0, y, 0] for x in (-1, 1) for y in (-2, 0, 2)]
    np.testing.assert_allclose(points, np.array(grid) * 0.001, atol=1e-7)
    np.testing.assert_allclose(frame, np.column_stack((-along, [0, 1, 0], inward)), atol=1e-6)
