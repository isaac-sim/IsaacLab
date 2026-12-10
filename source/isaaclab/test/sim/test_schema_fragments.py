# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from pxr import UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils

pytestmark = pytest.mark.integration


def _make_xform(stage, path="/World/Body"):
    UsdGeom.Xform.Define(stage, path)
    return stage.GetPrimAtPath(path)


# -------------------------------------------------------------------------------------
# apply_namespaced generic applier
# -------------------------------------------------------------------------------------


def test_apply_namespaced_writes_only_set_fields():
    from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg, apply_namespaced

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    prim = _make_xform(stage)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    apply_namespaced(UsdPhysicsRigidBodyCfg(rigid_body_enabled=True), "/World/Body", stage)
    assert prim.GetAttribute("physics:rigidBodyEnabled").Get() is True
    # ``kinematicEnabled`` is a RigidBodyAPI fallback attr (so HasAttribute is True), but the
    # None field must not be authored by apply_namespaced.
    assert not prim.GetAttribute("physics:kinematicEnabled").HasAuthoredValue()


# -------------------------------------------------------------------------------------
# apply_rigid_body_properties dispatch (explicit anchor creation + multi-namespace)
# -------------------------------------------------------------------------------------


def test_apply_rigid_body_properties_composes_namespaces():
    from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
    from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg

    from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg, apply_rigid_body_properties

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    _make_xform(stage, "/World/B4")
    apply_rigid_body_properties(
        "/World/B4",
        [
            UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(linear_damping=0.2, disable_gravity=True),
            MujocoRigidBodyCfg(gravcomp=1.0),
        ],
        create_if_missing=True,
        stage=stage,
    )
    prim = stage.GetPrimAtPath("/World/B4")
    assert bool(UsdPhysics.RigidBodyAPI(prim))  # anchor created on the bare prim
    assert prim.GetAttribute("physics:rigidBodyEnabled").Get() is True
    assert abs(prim.GetAttribute("physxRigidBody:linearDamping").Get() - 0.2) < 1e-6
    assert prim.GetAttribute("physxRigidBody:disableGravity").Get() is True
    assert abs(prim.GetAttribute("mjc:gravcomp").Get() - 1.0) < 1e-6


# -------------------------------------------------------------------------------------
# Review follow-ups -- prim-validity guard, aggregated return, namespace invariant guard
# -------------------------------------------------------------------------------------


def test_apply_namespaced_raises_on_invalid_prim():
    from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg, apply_namespaced

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    # no prim authored at this path -> GetPrimAtPath returns an invalid prim
    with pytest.raises(ValueError):
        apply_namespaced(UsdPhysicsRigidBodyCfg(rigid_body_enabled=True), "/World/DoesNotExist", stage)


@pytest.mark.parametrize("family", ["rigid_body", "mass"])
def test_apply_family_properties_aggregates_fragment_results(family):
    from isaaclab.sim.schemas import MassCfg, UsdPhysicsRigidBodyCfg, apply_mass_properties, apply_rigid_body_properties

    writer, make_fragment = {
        "rigid_body": (apply_rigid_body_properties, lambda: UsdPhysicsRigidBodyCfg(rigid_body_enabled=True)),
        "mass": (apply_mass_properties, lambda: MassCfg(mass=1.0)),
    }[family]

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    _make_xform(stage, "/World/Agg")

    # a fragment whose applier reports failure must make the aggregate return False
    failing = make_fragment()
    failing.func = lambda cfg, prim_path, stage=None: False
    assert writer("/World/Agg", [failing], create_if_missing=True, stage=stage) is False

    # all-succeeding fragments return True
    ok = make_fragment()
    assert writer("/World/Agg", [ok], create_if_missing=True, stage=stage) is True


def test_apply_namespaced_raises_without_namespace():
    from typing import ClassVar

    from isaaclab.sim.schemas import RigidBodyFragment, apply_namespaced
    from isaaclab.utils import configclass

    @configclass
    class _NoNamespaceFragment(RigidBodyFragment):
        # deliberately leaves ``_usd_namespace`` as None, violating the fragment invariant that
        # every field is authored as a namespaced USD attribute
        _usd_namespace: ClassVar[str | None] = None
        rigid_body_enabled: bool | None = None

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    prim = _make_xform(stage, "/World/NoNs")
    UsdPhysics.RigidBodyAPI.Apply(prim)
    with pytest.raises(ValueError):
        apply_namespaced(_NoNamespaceFragment(rigid_body_enabled=True), "/World/NoNs", stage)


def test_fragment_mapping_normalizes_bare_fragment_and_list():
    """A bare fragment (or list) on a spawner field is shorthand for the anchor-prim mapping."""
    from isaaclab.sim.schemas import MassCfg, MassPropertiesCfg, UsdPhysicsRigidBodyCfg
    from isaaclab.sim.spawners.utils import fragment_mapping

    frag = UsdPhysicsRigidBodyCfg(rigid_body_enabled=True)
    assert fragment_mapping(frag) == {"": [frag]}

    a, b = MassCfg(mass=1.0), MassCfg(density=10.0)
    assert fragment_mapping([a, b]) == {"": [a, b]}
    assert fragment_mapping((a, b)) == {"": [a, b]}

    # an explicit mapping is passed through untouched
    mapping = {"/.*": [frag]}
    assert fragment_mapping(mapping) is mapping

    # legacy dataclass cfgs report None so callers route them to the legacy writers
    assert fragment_mapping(MassPropertiesCfg(mass=1.0)) is None
    assert fragment_mapping(None) is None


def test_shape_spawner_accepts_bare_fragment_for_props():
    """A bare fragment authors on the shape's anchor prim, exactly as ``{"": [...]}`` would."""
    from pxr import UsdPhysics

    from isaaclab.sim.schemas import MassCfg, UsdPhysicsRigidBodyCfg

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    cfg = sim_utils.CuboidCfg(
        size=(0.1, 0.1, 0.1),
        rigid_props=UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
        mass_props=MassCfg(mass=0.5),
    )
    cfg.func("/World/Bare", cfg)

    prim = stage.GetPrimAtPath("/World/Bare")
    assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
    assert prim.GetAttribute("physics:rigidBodyEnabled").Get() is True
    assert abs(prim.GetAttribute("physics:mass").Get() - 0.5) < 1e-6


# -------------------------------------------------------------------------------------
# Standalone MuJoCo fixed-tendon authoring and tendon target-validation contracts
# -------------------------------------------------------------------------------------


def test_apply_mujoco_fixed_tendon_writes_mjc_namespace_and_rejects_non_mjc():
    """``MujocoFixedTendonCfg`` writes ``mjc:*`` attributes on ``MjcTendon`` and rejects other prim types."""
    from isaaclab_newton.sim.schemas import MujocoFixedTendonCfg, apply_mujoco_fixed_tendon

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    tendon = stage.DefinePrim("/World/MjcT", "MjcTendon")
    assert apply_mujoco_fixed_tendon(MujocoFixedTendonCfg(stiffness=2.0, damping=0.25), "/World/MjcT", stage) is True
    assert tendon.GetAttribute("mjc:stiffness").Get() == pytest.approx(2.0)
    assert tendon.GetAttribute("mjc:damping").Get() == pytest.approx(0.25)

    non_mjc = _make_xform(stage, "/World/NotMjc")
    assert apply_mujoco_fixed_tendon(MujocoFixedTendonCfg(stiffness=2.0), "/World/NotMjc", stage) is False
    assert not non_mjc.HasAttribute("mjc:stiffness")


def test_legacy_physx_tendon_cfg_does_not_leak_physx_only_fields_to_mujoco():
    """Legacy ``PhysxFixedTendonPropertiesCfg`` only forwards shared stiffness/damping to ``MjcTendon``."""
    import inspect

    from isaaclab_ov.sim.schemas import PhysxFixedTendonPropertiesCfg

    from isaaclab.sim.schemas import modify_fixed_tendon_properties

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    prim = stage.DefinePrim("/World/LegacyMjcTendon", "MjcTendon")
    cfg = PhysxFixedTendonPropertiesCfg(stiffness=2.0, damping=0.25, lower_limit=-1.0, upper_limit=1.0)
    assert inspect.unwrap(modify_fixed_tendon_properties)("/World/LegacyMjcTendon", cfg, stage) is True
    assert prim.GetAttribute("mjc:stiffness").Get() == pytest.approx(2.0)
    assert prim.GetAttribute("mjc:damping").Get() == pytest.approx(0.25)
    assert not prim.HasAttribute("mjc:lowerLimit")
    assert not prim.HasAttribute("mjc:upperLimit")


def test_fixed_tendon_writer_descends_and_dispatches_multiple_fragments():
    """``apply_fixed_tendon_properties`` descends to matched ``MjcTendon`` targets and applies all fragments."""
    from isaaclab_newton.sim.schemas import MujocoFixedTendonCfg

    from isaaclab.sim.schemas import apply_fixed_tendon_properties

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    _make_xform(stage, "/World/Robot")
    tendon_a = stage.DefinePrim("/World/Robot/tendonA", "MjcTendon")
    tendon_b = stage.DefinePrim("/World/Robot/tendonB", "MjcTendon")
    other = _make_xform(stage, "/World/Robot/link")

    fragments = [MujocoFixedTendonCfg(stiffness=5.0), MujocoFixedTendonCfg(damping=0.75)]
    assert apply_fixed_tendon_properties("/World/Robot/tendonA", fragments, stage) is True
    assert tendon_a.GetAttribute("mjc:stiffness").Get() == pytest.approx(5.0)
    assert tendon_a.GetAttribute("mjc:damping").Get() == pytest.approx(0.75)
    assert not tendon_b.GetAttribute("mjc:stiffness").HasAuthoredValue()
    assert not other.HasAttribute("mjc:stiffness")


@pytest.mark.parametrize("family", ["fixed", "spatial"])
def test_tendon_writers_validate_empty_and_unmatched_targets(family, caplog):
    """Empty fragment lists no-op with ``True``; unmatched non-empty lists warn and return ``False``."""
    from isaaclab_newton.sim.schemas import MujocoFixedTendonCfg

    from isaaclab.sim.schemas import (
        SpatialTendonFragment,
        apply_fixed_tendon_properties,
        apply_spatial_tendon_properties,
    )

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    _make_xform(stage, "/World/Bare")

    if family == "fixed":
        writer = apply_fixed_tendon_properties
        fragment = MujocoFixedTendonCfg(stiffness=2.0)
    else:
        writer = apply_spatial_tendon_properties
        fragment = SpatialTendonFragment(func=lambda cfg, prim_path, stage=None: True)

    assert writer("/World/Bare", [], stage) is True
    with caplog.at_level("WARNING"):
        assert writer("/World/Bare", [fragment], stage) is False
    assert "/World/Bare" in caplog.text


def test_fixed_tendon_writer_skips_instanced_targets(caplog):
    """Tendon targets inside an instance proxy are skipped with a warning and a ``False`` return."""
    from isaaclab_newton.sim.schemas import MujocoFixedTendonCfg

    from isaaclab.sim.schemas import apply_fixed_tendon_properties

    sim_utils.create_new_stage(set_current=True)
    stage = sim_utils.get_current_stage()
    source = _make_xform(stage, "/World/Source")
    stage.DefinePrim("/World/Source/tendon", "MjcTendon")
    instance = _make_xform(stage, "/World/Asset")
    instance.GetReferences().AddInternalReference(source.GetPath())
    instance.SetInstanceable(True)
    proxy_tendon = stage.GetPrimAtPath("/World/Asset/tendon")
    assert proxy_tendon.IsInstanceProxy()

    with caplog.at_level("WARNING"):
        result = apply_fixed_tendon_properties("/World/Asset(/.*)?", [MujocoFixedTendonCfg(stiffness=2.0)], stage)

    assert result is False
    assert not proxy_tendon.GetAttribute("mjc:stiffness").HasAuthoredValue()
    assert "/World/Asset/tendon" in caplog.text


def test_spawn_from_file_with_empty_tendon_lists_is_noop(tmp_path):
    """Spawning a USD file with empty fixed/spatial tendon fragment lists succeeds as a no-op."""
    from pxr import Usd

    asset = tmp_path / "mini.usda"
    src = Usd.Stage.CreateNew(str(asset))
    UsdGeom.Xform.Define(src, "/Root")
    src.SetDefaultPrim(src.GetPrimAtPath("/Root"))
    src.GetRootLayer().Save()
    del src

    sim_utils.create_new_stage(set_current=True)
    cfg = sim_utils.UsdFileCfg(
        usd_path=str(asset), fixed_tendons_props={"(/.*)?": []}, spatial_tendons_props={"(/.*)?": []}
    )
    cfg.func("/World/Asset", cfg)
    assert sim_utils.get_current_stage().GetPrimAtPath("/World/Asset").IsValid()
