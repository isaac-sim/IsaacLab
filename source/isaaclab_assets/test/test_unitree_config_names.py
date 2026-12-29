# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the changed and deprecated names of the Unitree G1 configurations."""

import importlib

import pytest

from isaaclab_assets.robots import unitree


@pytest.mark.parametrize("module", ["isaaclab_assets", "isaaclab_assets.robots", "isaaclab_assets.robots.unitree"])
@pytest.mark.parametrize(
    ("name", "category", "alternative"),
    [
        ("G1_CFG", UserWarning, "G1_LEGACY_CFG"),
        ("G1_MINIMAL_CFG", UserWarning, "G1_LEGACY_MINIMAL_CFG"),
        ("G1_LEGACY_CFG", DeprecationWarning, "G1_CFG"),
        ("G1_LEGACY_MINIMAL_CFG", DeprecationWarning, "G1_MINIMAL_CFG"),
        ("G1_29DOF_CFG", DeprecationWarning, "G1_HIGH_PD_CFG"),
    ],
)
def test_name_warns_at_the_caller_and_names_the_alternative(module, name, category, alternative):
    package = importlib.import_module(module)
    with pytest.warns(category, match=rf"^{name} is .*\b{alternative}\b") as record:
        getattr(package, name)
    assert {warning.filename for warning in record} == {__file__}


@pytest.mark.filterwarnings("ignore")
def test_wildcard_import_provides_only_configurations():
    namespace = {}
    exec("from isaaclab_assets.robots.unitree import *", namespace)
    assert namespace["G1_29DOF_CFG"] is unitree.G1_HIGH_PD_CFG
    assert {"G1_CFG", "G1_LEGACY_CFG", "UNITREE_GO2_CFG"} <= namespace.keys()
    assert not {"CHANGED_CONFIGS", "DEPRECATED_CONFIGS", "LAZY_LOADER_PREFIX", "os"} & namespace.keys()
