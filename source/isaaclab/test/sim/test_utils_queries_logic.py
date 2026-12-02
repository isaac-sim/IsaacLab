# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kit-less tests of the regex path-expression helpers and prim queries, on in-memory stages."""

import pytest

from pxr import Usd

import isaaclab.sim as sim_utils

pytestmark = [pytest.mark.unit, pytest.mark.pr]


def test_matches_path_expr_prefix():
    path_expr = "/World/envs/env_[^/]+/Robot"
    assert sim_utils.matches_path_expr_prefix(path_expr, "/World/envs/env_0")
    assert sim_utils.matches_path_expr_prefix(path_expr, "/World/envs/env_0/Robot")
    assert not sim_utils.matches_path_expr_prefix(path_expr, "/World/envs/env_0/Object")
    assert not sim_utils.matches_path_expr_prefix(path_expr, "/World/envs/env_0/Robot/base")
    assert not sim_utils.matches_path_expr_prefix(
        "/World/envs/env_[^/]+/Robot/cart|pole", "/World/envs/env_0/Robot/cartXX"
    )


def test_path_expression_helpers_preserve_supported_regex_text():
    """Path adapters touch only the syntax they explicitly support."""
    path_expr = r"/World/envs/env_[^/]+/Robot/link_[0-9]{2}"

    assert sim_utils.split_path_expr(path_expr) == ["", "World", "envs", "env_[^/]+", "Robot", "link_[0-9]{2}"]
    assert sim_utils.path_expr_to_glob(path_expr) == r"/World/envs/env_*/Robot/link_[0-9]{2}"
    assert sim_utils.path_expr_to_glob(r"/World/Robot/[^/]{2}") == r"/World/Robot/[^/]{2}"


def test_find_matching_prims_fullmatches_top_level_alternation():
    """Anchoring applies to the complete expression rather than individual alternatives."""
    stage = Usd.Stage.CreateInMemory()
    for path in ("/World/Robot/foo/bar", "/World/Robot/foo/bar/baz", "/World/Floor"):
        stage.DefinePrim(path, "Xform")

    matches = sim_utils.find_matching_prims(r"/World/Robot/foo/bar|/World/Floor", stage=stage)

    assert [prim.GetPath().pathString for prim in matches] == ["/World/Robot/foo/bar", "/World/Floor"]
