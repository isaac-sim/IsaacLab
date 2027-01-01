# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Split-search test that needs about 13 GB of GPU memory, in its own file so that CI can run it alone."""

import logging
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("isaaclab_ov")
pytest.importorskip("ovrtx")

from isaaclab_ov.renderers import OVRTXRendererCfg, RtxRenderSettingsCfg  # noqa: E402
from isaaclab_ov.renderers import ovrtx_renderer as ovrtx_renderer_module  # noqa: E402

from isaaclab.sim import SimulationContext  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

# Local imports should be imported last
from test_ovrtx_renderer_contract import (  # noqa: E402, F401  # isort: skip
    _SPLIT_CUBE_SIZE,
    _add_live_camera,
    _make_camera_cfg,
    _make_live_scene,
    _simulation_registry,
)

pytestmark = pytest.mark.ov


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
    SimulationContext.from_stage().device = device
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
        camera_cfg.render_settings = RtxRenderSettingsCfg(
            samples_per_pixel=spp, attributes={"omni:rtx:post:aa:op": ("Token", "rtxaa")}
        )
        positions = torch.tensor([[0.0, 0.0, 5.0]] * num_envs, device=device)
        path, data = _add_live_camera(
            renderer, camera_cfg, tuple(env_template.format(i) + "/cam0" for i in range(num_envs)), positions
        )

        with caplog.at_level(logging.WARNING):
            renderer.render(path)
        renderer.read_output(path, data)

        assert len(errors) == 1 and ovrtx_renderer_module._FAILED_FRAME_TEXT in errors[0], errors
        assert [product.num_envs for product in renderer._camera_render_data[path].products] == [2, 2]
        assert any("ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT=2 " in record.getMessage() for record in caplog.records)
        # The environments show the same scene, so each one has the same mean color, and none stays black.
        means = data.output["rgb"].torch.float().mean(dim=(1, 2, 3))
        assert means.min() > 0
        torch.testing.assert_close(means, means[:1].expand(num_envs), atol=1.0, rtol=0)
    finally:
        renderer.close()
        SimulationContext.from_stage().close_backend(renderer.backend)
