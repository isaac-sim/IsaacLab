# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Golden scenes rendered by Newton Warp without Kit while Newton advances physics."""

import os

import pytest
import rendering_runner
from isaaclab_newton.renderers import NewtonOptixRendererCfg
from rendering_cases import RenderCase, kitless_params, kitless_rendering_cases
from rendering_runner import run_kitless_rendering_case

pytestmark = [pytest.mark.isaacsim_ci, pytest.mark.arm_ci]

# The synthetic scene is the cheapest pixel oracle for Camera -> RenderContext -> renderer -> CameraData, so it alone
# gates PRs; the rest of the matrix runs post-merge or nightly.
_PR_CASE = (
    "legacy",
    next(case for stage, case in kitless_rendering_cases("newton", "newton_warp") if case.scene == "rendering_scene"),
)


@pytest.mark.pr
@pytest.mark.gpu  # Newton Warp renders on CUDA
@pytest.mark.parametrize("stage_variant,case", [pytest.param(*_PR_CASE, id=f"{_PR_CASE[0]}-{_PR_CASE[1].id}")])
def test_rendering_pr(
    stage_variant: str, case: RenderCase, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare every Newton Warp output of the synthetic scene."""
    run_kitless_rendering_case(stage_variant, case, request, monkeypatch)


@pytest.mark.parametrize(
    "stage_variant,case",
    [param for param in kitless_params(__file__, "newton", "newton_warp") if param.values[1] is not _PR_CASE[1]],
)
def test_rendering(
    stage_variant: str, case: RenderCase, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare every compatible camera output from one scene construction."""
    run_kitless_rendering_case(stage_variant, case, request, monkeypatch)


@pytest.mark.parametrize(
    "stage_variant,case",
    [
        param
        for param in kitless_params(__file__, "newton", "newton_warp", "test_rendering_optix")
        if param.values[1].scene == "rendering_scene"
    ],
)
def test_rendering_optix(
    stage_variant: str, case: RenderCase, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Newton OptiX renders the Newton Warp golden images.

    Skips without the ``optix`` extra, unless ``ISAACLAB_TEST_REQUIRE_OPTIX`` is set: the kitless legacy
    rendering CI job sets it so a broken OptiX install fails instead of passing with nothing run.
    """
    if os.environ.get("ISAACLAB_TEST_REQUIRE_OPTIX"):
        import warp_optix  # noqa: F401
    else:
        pytest.importorskip("warp_optix")
    monkeypatch.setattr(rendering_runner, "NewtonWarpRendererCfg", NewtonOptixRendererCfg)
    run_kitless_rendering_case(stage_variant, case, request, monkeypatch)
