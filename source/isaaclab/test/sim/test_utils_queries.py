# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# note: need to enable cameras to be able to make replicator core available
from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(enable_cameras=True)

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pxr import Sdf, Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.cloner import make_clone_plan, path
from isaaclab.sim.utils import queries
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def test_setup_teardown():
    """Create a blank new stage for each test."""
    # Setup: Create a new stage
    sim_utils.create_new_stage()

    # Yield for the test
    yield

    # Teardown: Clear stage after each test
    sim_utils.clear_stage()


"""
USD Stage Querying.
"""


def test_get_next_free_prim_path():
    """Test get_next_free_prim_path() function."""
    # create scene
    sim_utils.create_prim("/World/Floor")
    sim_utils.create_prim("/World/Floor/Box", "Cube", position=[75, 75, -150.1], attributes={"size": 300})
    sim_utils.create_prim("/World/Wall", "Sphere", attributes={"radius": 1e3})

    # test
    isaaclab_result = sim_utils.get_next_free_prim_path("/World/Floor")
    assert isaaclab_result == "/World/Floor_01"

    # create another prim
    sim_utils.create_prim("/World/Floor/Box_01", "Cube", position=[75, 75, -150.1], attributes={"size": 300})

    # test again
    isaaclab_result = sim_utils.get_next_free_prim_path("/World/Floor/Box")
    assert isaaclab_result == "/World/Floor/Box_02"


def test_get_first_matching_ancestor_prim():
    """Test get_first_matching_ancestor_prim() function."""
    # create scene
    sim_utils.create_prim("/World/Floor")
    sim_utils.create_prim("/World/Floor/Box", "Cube", position=[75, 75, -150.1], attributes={"size": 300})
    sim_utils.create_prim("/World/Floor/Box/Sphere", "Sphere", attributes={"radius": 1e3})

    # test with input prim not having the predicate
    isaaclab_result = sim_utils.get_first_matching_ancestor_prim(
        "/World/Floor/Box/Sphere", predicate=lambda x: x.GetTypeName() == "Cube"
    )
    assert isaaclab_result is not None
    assert isaaclab_result.GetPrimPath() == "/World/Floor/Box"

    # test with input prim having the predicate
    isaaclab_result = sim_utils.get_first_matching_ancestor_prim(
        "/World/Floor/Box", predicate=lambda x: x.GetTypeName() == "Cube"
    )
    assert isaaclab_result is not None
    assert isaaclab_result.GetPrimPath() == "/World/Floor/Box"

    # test with no predicate match
    isaaclab_result = sim_utils.get_first_matching_ancestor_prim(
        "/World/Floor/Box/Sphere", predicate=lambda x: x.GetTypeName() == "Cone"
    )
    assert isaaclab_result is None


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


def test_find_matching_prims_uses_unbounded_full_path_regex():
    """Regex tokens retain their Python semantics across prim path separators."""
    sim_utils.create_prim("/World/Robot/foo")
    sim_utils.create_prim("/World/Robot/foo/bar")
    sim_utils.create_prim("/World/Robot/Arm")
    sim_utils.create_prim("/World/A/foo")
    sim_utils.create_prim("/World/B/foo")

    matches = sim_utils.find_matching_prims(r"/World/Robot/[^A]+")

    assert [prim.GetPath().pathString for prim in matches] == ["/World/Robot/foo", "/World/Robot/foo/bar"]
    matches = sim_utils.find_matching_prims(r"/World/[^/]+/foo")
    assert [prim.GetPath().pathString for prim in matches] == ["/World/Robot/foo", "/World/A/foo", "/World/B/foo"]


def test_find_matching_prims_fullmatches_top_level_alternation():
    """Anchoring applies to the complete expression rather than individual alternatives."""
    sim_utils.create_prim("/World/Robot/foo/bar")
    sim_utils.create_prim("/World/Robot/foo/bar/baz")
    sim_utils.create_prim("/World/Floor")

    matches = sim_utils.find_matching_prims(r"/World/Robot/foo/bar|/World/Floor")

    assert [prim.GetPath().pathString for prim in matches] == ["/World/Robot/foo/bar", "/World/Floor"]


def test_find_matching_prims_includes_inactive_and_undefined_prims():
    """An unscoped query exposes authored prims instead of silently filtering stage state."""
    stage = sim_utils.get_current_stage()
    stage.DefinePrim("/World/Inactive", "Xform").SetActive(False)
    stage.OverridePrim("/World/Undefined")

    matches = sim_utils.find_matching_prims(r"/World/(Inactive|Undefined)")

    assert [prim.GetPath().pathString for prim in matches] == ["/World/Inactive", "/World/Undefined"]


def test_resolve_prim_path_mapping_uses_selected_stage():
    """Mapping returns eager root triples from the explicit stage or the current stage, without a clone plan."""
    current_prim = sim_utils.get_current_stage().DefinePrim("/Source/Mount/Child", "Xform")
    other_stage = Usd.Stage.CreateInMemory()
    other_prim = other_stage.DefinePrim("/Source/Geometry/link/Mount/Child", "Xform")
    source, destination = "/Source/(Geometry/.*/)?Mount", "/Target/env_{}/(Geometry/.*/)?Mount_1"

    assert queries.resolve_prim_path_mapping(source, destination, suffix_regex="/Child") == [
        (current_prim, "/Source/Mount", "/Target/env_{}/Mount_1")
    ]
    assert queries.resolve_prim_path_mapping(source, destination, other_stage, suffix_regex="/Child") == [
        (other_prim, "/Source/Geometry/link/Mount", "/Target/env_{}/Geometry/link/Mount_1")
    ]
    assert queries.resolve_prim_path_mapping(source, destination, suffix_regex="/Missing") == []


def test_resolve_matching_prims_skips_template_rebuild_for_shared_only_plan(monkeypatch):
    """Resolving an authored shared prim must not rebuild unrelated shared asset names."""
    prim_path = "/World/Shared/Cube"
    stage = sim_utils.get_current_stage()
    prim = stage.DefinePrim(prim_path, "Cube")
    plan = make_clone_plan((AssetBaseCfg(prim_path=prim_path),), ((),), 2, shared_assets=(0,))
    sim = SimpleNamespace(get_clone_plan=lambda: plan)
    monkeypatch.setattr(queries.SimulationContext, "instance", lambda: sim)

    with patch.object(
        path, "get_world_prototype_asset_templates", wraps=path.get_world_prototype_asset_templates
    ) as get_templates:
        assert queries.resolve_matching_prims_from_source(prim_path) == [(prim, prim_path)]

    get_templates.assert_not_called()


def test_get_all_matching_child_prims():
    """Test get_all_matching_child_prims() function."""
    # create scene
    sim_utils.create_prim("/World/Floor")
    sim_utils.create_prim("/World/Floor/Box", "Cube", position=[75, 75, -150.1], attributes={"size": 300})
    sim_utils.create_prim("/World/Wall", "Sphere", attributes={"radius": 1e3})

    # add articulation root prim -- this asset has instanced prims
    # note: isaac sim function does not support instanced prims so we add it here
    #  after the above test for the above test to still pass.
    sim_utils.create_prim(
        "/World/Franka", "Xform", usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd"
    )

    # test with predicate
    isaaclab_result = sim_utils.get_all_matching_child_prims("/World", predicate=lambda x: x.GetTypeName() == "Cube")
    assert len(isaaclab_result) == 1
    assert isaaclab_result[0].GetPrimPath() == "/World/Floor/Box"

    # test with predicate and instanced prims
    isaaclab_result = sim_utils.get_all_matching_child_prims(
        "/World/Franka/panda_hand/visuals", predicate=lambda x: x.GetTypeName() == "Mesh"
    )
    assert len(isaaclab_result) == 1
    assert isaaclab_result[0].GetPrimPath() == "/World/Franka/panda_hand/visuals/panda_hand"

    # test expected number of matches
    isaaclab_result = sim_utils.get_all_matching_child_prims(
        "/World", predicate=lambda x: x.GetTypeName() == "Cube", expected_num_matches=1
    )
    assert len(isaaclab_result) == 1
    with pytest.raises(RuntimeError, match="Expected 2 prims under '/World', found 1"):
        sim_utils.get_all_matching_child_prims(
            "/World", predicate=lambda x: x.GetTypeName() == "Cube", expected_num_matches=2
        )
    with pytest.raises(ValueError, match="Expected number of matches must be non-negative"):
        sim_utils.get_all_matching_child_prims("/World", expected_num_matches=-1)

    # test valid path
    with pytest.raises(ValueError):
        sim_utils.get_all_matching_child_prims("World/Room")


def test_get_first_matching_child_prim():
    """Test get_first_matching_child_prim() function."""
    # create scene
    sim_utils.create_prim("/World/Floor")
    sim_utils.create_prim(
        "/World/env_1/Franka",
        "Xform",
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd",
    )
    sim_utils.create_prim(
        "/World/env_2/Franka",
        "Xform",
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd",
    )
    sim_utils.create_prim(
        "/World/env_0/Franka",
        "Xform",
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd",
    )

    # test
    isaaclab_result = sim_utils.get_first_matching_child_prim(
        "/World", predicate=lambda prim: prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    )
    assert isaaclab_result is not None
    assert isaaclab_result.GetPrimPath() == "/World/env_1/Franka"

    # test with instanced prims
    isaaclab_result = sim_utils.get_first_matching_child_prim(
        "/World/env_1/Franka", predicate=lambda prim: prim.GetTypeName() == "Mesh"
    )
    assert isaaclab_result is not None
    assert isaaclab_result.GetPrimPath() == "/World/env_1/Franka/panda_link0/visuals/panda_link0"


def test_find_matching_prims_traverses_instance_proxies():
    """Stage queries expose instance proxies while only explicit mappings can target backing prototypes."""
    stage = sim_utils.get_current_stage()
    stage.DefinePrim("/World/Source", "Xform")
    stage.DefinePrim("/World/Source/body", "Xform")
    instance_path = "/World/Asset"
    instance = stage.DefinePrim(instance_path, "Xform")
    instance.GetReferences().AddInternalReference("/World/Source")
    instance.SetInstanceable(True)

    proxy_path = f"{instance_path}/body"
    assert sim_utils.find_matching_prim_paths(f"{instance_path}(/.*)?") == [instance_path, proxy_path]
    assert sim_utils.find_matching_prim_paths(proxy_path) == [proxy_path]

    prototype = instance.GetPrototype()
    prototype_path = prototype.GetPath().pathString
    prototype_body_path = f"{prototype_path}/body"
    assert sim_utils.find_matching_prim_paths(f"{prototype_path}(/.*)?") == []
    assert sim_utils.find_matching_prim_paths(prototype_path) == []
    assert sim_utils.find_matching_prim_paths(prototype_body_path) == []
    assert queries.resolve_prim_path_mapping(prototype_path, "/World/Target", stage) == [
        (prototype, prototype_path, "/World/Target")
    ]


def test_find_global_fixed_joint_prim():
    """Test find_global_fixed_joint_prim() function."""
    # create scene
    sim_utils.create_prim("/World")
    sim_utils.create_prim("/World/ANYmal", usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/ANYbotics/ANYmal-C/anymal_c.usd")
    sim_utils.create_prim(
        "/World/Franka", usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd"
    )
    if "4.5" in ISAAC_NUCLEUS_DIR:
        franka_usd = f"{ISAAC_NUCLEUS_DIR}/Robots/Franka/franka.usd"
    else:
        franka_usd = f"{ISAAC_NUCLEUS_DIR}/Robots/FrankaRobotics/FrankaPanda/franka.usd"
    sim_utils.create_prim("/World/Franka_Isaac", usd_path=franka_usd)

    # test
    assert sim_utils.find_global_fixed_joint_prim("/World/ANYmal") is None
    assert sim_utils.find_global_fixed_joint_prim("/World/Franka") is not None
    assert sim_utils.find_global_fixed_joint_prim("/World/Franka_Isaac") is not None
    assert sim_utils.find_global_fixed_joint_prim(Sdf.Path("/World/Franka")) is not None

    # make fixed joint disabled manually
    joint_prim = sim_utils.find_global_fixed_joint_prim("/World/Franka")
    joint_prim.GetJointEnabledAttr().Set(False)
    assert sim_utils.find_global_fixed_joint_prim("/World/Franka") is not None
    assert sim_utils.find_global_fixed_joint_prim("/World/Franka", check_enabled_only=True) is None
