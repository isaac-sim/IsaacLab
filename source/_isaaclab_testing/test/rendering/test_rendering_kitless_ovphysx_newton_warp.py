# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Golden scenes rendered by Newton Warp without Kit while OVPhysX advances physics."""

import pytest
from rendering_cases import RenderCase, kitless_params
from rendering_runner import run_kitless_rendering_case

pytestmark = [pytest.mark.isaacsim_ci, pytest.mark.arm_ci, pytest.mark.ov]


@pytest.mark.parametrize("stage_variant,case", kitless_params(__file__, "ovphysx", "newton_warp"))
def test_rendering(
    stage_variant: str, case: RenderCase, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare every compatible camera output from one scene construction."""
    run_kitless_rendering_case(stage_variant, case, request, monkeypatch)
