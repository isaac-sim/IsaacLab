# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render tests for the foveated camera on the Newton (Warp and OptiX) renderers.

The cases live in :mod:`foveated_render_cases`; OVRTX runs them in ``test_foveated_camera_render_ovrtx``.
"""

import os

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(cfg=NewtonCfg())

import foveated_render_cases as cases  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from isaaclab_fovi.sensors import FoveatedNewtonCamera  # noqa: E402
from isaaclab_newton.renderers import NewtonOptixRendererCfg, NewtonWarpRendererCfg  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.rendering, pytest.mark.isaacsim_ci]

# Each backend pairs a physics engine with the renderer under test and the implementation it selects.
BACKENDS = {
    "newton_warp": (NewtonCfg(solver_cfg=MJWarpSolverCfg()), NewtonWarpRendererCfg, FoveatedNewtonCamera),
    "newton_optix": (NewtonCfg(solver_cfg=MJWarpSolverCfg()), NewtonOptixRendererCfg, FoveatedNewtonCamera),
}


def backend_cfg(name: str):
    """The backend, after checking that its renderer can run here.

    OptiX needs the ``optix`` extra and a driver that supports its ABI; without them its cases skip, unless
    ``ISAACLAB_TEST_REQUIRE_OPTIX`` is set, as in Isaac Lab's own OptiX rendering tests.
    """
    if name == "newton_optix":
        if os.environ.get("ISAACLAB_TEST_REQUIRE_OPTIX"):
            import optix  # noqa: F401
        else:
            pytest.importorskip("optix", exc_type=ImportError)
    return BACKENDS[name]


@pytest.mark.parametrize("backend", ["newton_warp"])
def test_hybrid_gaze_turns_the_head_onto_the_fixation(backend):
    cases.hybrid_gaze_turns_the_head_onto_the_fixation(backend_cfg(backend))


@pytest.mark.parametrize("backend", ["newton_warp"])
def test_binocular_gaze_fixates_a_near_point_with_both_eyes(backend):
    cases.binocular_gaze_fixates_a_near_point_with_both_eyes(backend_cfg(backend))


@pytest.fixture(scope="module", params=list(BACKENDS))
def ground(request):
    """One ground scene per backend, which every case below renders in turn."""
    with cases.ground_scene(backend_cfg(request.param)) as scene:
        yield scene


def test_foveated_camera_follows_gaze(ground):
    cases.foveated_camera_follows_gaze(ground)


def test_gaze_stays_relative_to_moved_mounts(ground):
    cases.gaze_stays_relative_to_moved_mounts(ground)


def test_foveated_camera_samples_densest_at_the_fixation(ground):
    cases.foveated_camera_samples_densest_at_the_fixation(ground)


# Only Newton traces rays a camera can replace; test_camera_gaze checks that the RTX camera refuses.
@pytest.mark.parametrize("ground", ["newton_warp", "newton_optix"], indirect=True)
def test_cmf_a_switches_the_retina_at_runtime(ground):
    cases.cmf_a_switches_the_retina_at_runtime(ground)


@pytest.mark.parametrize("ground", ["newton_warp"], indirect=True)
def test_traversal_mask_skips_hidden_ground_without_changing_published_depth(ground):
    """The renderer clears hidden pixels before publication while the foveated depth stays the same."""
    camera = ground.calibrated
    if not camera._renderer.supports_camera_pixel_mask:
        pytest.skip("Newton Warp does not support per-pixel masks")

    ground.reset_mounts(camera)
    angles = torch.zeros(cases.NUM_ENVS, 2, device=ground.sim.device)
    angles[1, 1] = 36.0
    camera.set_gaze_angles(angles)
    masked, _, _, _ = ground.render(camera, frames=1)
    raw = camera._flat_render_output["distance_to_camera"].torch
    masked_raw = raw.clone()
    # Capture the same scene and gaze with full traversal. Inspect raw ray depth because the camera
    # masks both frames when it publishes them, regardless of the renderer's culling support.
    pixel_mask = camera._render_mask.reshape((cases.NUM_ENVS, camera.cfg.height, camera.cfg.width))
    camera._renderer.set_camera_pixel_mask(camera._render_data, None)
    try:
        full, _, _, _ = ground.render(camera, frames=1)
        assert (raw[1] > 0).sum() > (masked_raw[1] > 0).sum()
        torch.testing.assert_close(masked, full, rtol=0, atol=0)
    finally:
        camera._renderer.set_camera_pixel_mask(camera._render_data, pixel_mask)
