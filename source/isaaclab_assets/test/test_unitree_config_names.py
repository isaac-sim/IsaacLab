# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the public and deprecated names of the Unitree G1 configurations."""

import importlib

import pytest

from isaaclab_assets.robots import unitree


@pytest.mark.parametrize(
    "module, name, replacement",
    [
        ("isaaclab_assets", "G1_LEGACY_CFG", "G1_CFG"),
        ("isaaclab_assets.robots", "G1_LEGACY_MINIMAL_CFG", "G1_MINIMAL_CFG"),
        ("isaaclab_assets.robots.unitree", "G1_29DOF_CFG", "G1_HIGH_PD_CFG"),
    ],
)
def test_deprecated_name_warns_at_the_caller(module, name, replacement):
    package = importlib.import_module(module)
    with pytest.warns(DeprecationWarning, match=rf"^{name} is .*\b{replacement}\b") as record:
        getattr(package, name)
    assert {warning.filename for warning in record} == {__file__}


@pytest.mark.filterwarnings("error")
def test_recommended_names_are_discoverable_without_warnings():
    assert {"G1_CFG", "G1_MINIMAL_CFG"} <= set(dir(unitree))
    from isaaclab_assets import G1_CFG, G1_MINIMAL_CFG

    assert G1_CFG is unitree.G1_CFG
    assert G1_MINIMAL_CFG is unitree.G1_MINIMAL_CFG


@pytest.mark.filterwarnings("ignore")
def test_wildcard_import_provides_only_configurations():
    namespace = {}
    exec("from isaaclab_assets.robots.unitree import *", namespace)
    assert namespace["G1_29DOF_CFG"] is unitree.G1_HIGH_PD_CFG
    assert {"G1_CFG", "G1_LEGACY_CFG", "UNITREE_GO2_CFG"} <= namespace.keys()
    assert all("_CFG" in name for name in namespace if not name.startswith("_"))
