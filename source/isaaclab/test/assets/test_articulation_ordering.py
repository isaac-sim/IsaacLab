# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import logging
import sys
import types

import numpy as np
import pytest

from pxr import Sdf, Usd

import isaaclab.assets.articulation.ordering_resolvers as ordering_resolvers
from isaaclab.assets.articulation.articulation_cfg import ArticulationCfg
from isaaclab.assets.articulation.base_articulation import BaseArticulation
from isaaclab.assets.articulation.ordering import (
    ArticulationOrderingConvention,
    apply_articulation_ordering_preset,
    build_articulation_name_map,
    parse_articulation_ordering_convention,
)
from isaaclab.assets.articulation.ordering_resolvers import (
    _resolve_articulation_ordering_names,
    get_articulation_name_ordering,
)


def test_parse_articulation_ordering_convention_rejects_unknown_string() -> None:
    """Reject unknown symbolic articulation ordering conventions."""
    with pytest.raises(ValueError, match="Unsupported articulation ordering convention"):
        parse_articulation_ordering_convention("backend")


def test_ordering_resolvers_reject_invalid_kind() -> None:
    """Reject a misspelled element kind before parsing the convention."""

    class _Articulation:
        __backend_name__ = "physx"
        backend_joint_names = ("joint",)
        backend_body_names = ("body",)

    with pytest.raises(ValueError, match="kind must be 'joint' or 'body'; got 'dof'"):
        get_articulation_name_ordering(_Articulation(), "physx", kind="dof")  # type: ignore[arg-type]


def test_apply_articulation_ordering_preset_sets_joint_and_body_ordering() -> None:
    """Apply one ergonomic ordering preset to both joints and bodies."""
    cfg = ArticulationCfg(prim_path="/World/Robot", actuators={})

    ordered_cfg = apply_articulation_ordering_preset(cfg, "physx")

    assert ordered_cfg is not cfg
    assert ordered_cfg.joint_ordering is ArticulationOrderingConvention.PHYSX
    assert ordered_cfg.body_ordering is ArticulationOrderingConvention.PHYSX
    assert apply_articulation_ordering_preset(cfg, None) is cfg


@pytest.mark.parametrize(
    ("backend_names", "message"),
    [
        # A scalar string must not be split into per-character names.
        ("joint_0", r"^backend_names must be a list or tuple of strings; got str"),
        (("joint_0", 7), r"^backend_names element 1 must be str; got 7 \(int\)\.$"),
    ],
)
def test_build_articulation_name_map_rejects_malformed_name_sequences(backend_names, message: str) -> None:
    """Reject scalar name sequences and identify malformed elements in map-construction inputs."""
    with pytest.raises(TypeError, match=message):
        build_articulation_name_map(
            kind="joint", backend_names=backend_names, user_names=("joint_0", "joint_1"), device="cpu"
        )


@pytest.mark.parametrize("sequence_type", [list, tuple])
def test_resolve_articulation_ordering_names_accepts_list_and_tuple(sequence_type) -> None:
    """Resolve explicit orderings from both plain sequence forms, normalized to a tuple."""
    user_names = _resolve_articulation_ordering_names(
        kind="joint",
        backend_names=("joint_0", "joint_1", "joint_2"),
        ordering=sequence_type(["joint_2", "joint_0", "joint_1"]),
        active_backend_name="physx",
    )

    assert user_names == ("joint_2", "joint_0", "joint_1")
    assert type(user_names) is tuple


@pytest.mark.parametrize(
    ("ordering", "message"),
    [
        pytest.param(7, "joint_ordering must be a name list or tuple, convention string/enum, or None; got int."),
        # Bytes must not be silently iterated into per-character names.
        pytest.param(
            b"joint_0", "joint_ordering must be a name list or tuple, convention string/enum, or None; got bytes."
        ),
        pytest.param(("joint_1", 7), "joint_ordering element 1 must be str; got 7 (int)."),
    ],
)
def test_resolve_articulation_ordering_names_reports_unsupported_type(ordering, message: str) -> None:
    """Report the offending type or element of unsupported explicit orderings."""
    with pytest.raises(TypeError) as exc_info:
        _resolve_articulation_ordering_names(
            kind="joint",
            backend_names=("joint_0", "joint_1", "joint_2"),
            ordering=ordering,
            active_backend_name="physx",
        )

    assert str(exc_info.value) == message


def test_resolve_articulation_ordering_names_keeps_matching_backend_preset_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve presets a backend declares as native to its own order, without invoking the USD builder.

    The identity fast path keys off ``__backend_native_orderings__`` rather than a hardcoded backend-name set,
    so a new backend opts into a convention purely by declaring it.
    """
    for builder_name in ("_get_physx_names_from_newton_usd_builder", "_get_mjwarp_names_from_newton_usd_builder"):
        monkeypatch.setattr(
            ordering_resolvers, builder_name, lambda _: pytest.fail("a native convention must not invoke the builder")
        )

    class _Articulation:
        __backend_name__ = "fourth_backend"
        __backend_native_orderings__ = ("physx", "mjwarp")
        _ordering_convention_name_cache: dict = {}
        backend_joint_names = ("shoulder", "elbow")
        backend_body_names = ("base", "arm")

    articulation = _Articulation()
    user_names = _resolve_articulation_ordering_names(
        kind="body",
        backend_names=("base", "arm"),
        ordering=ArticulationOrderingConvention.PHYSX,
        active_backend_name="fourth_backend",
        articulation=articulation,
    )
    assert user_names == ("base", "arm")
    for convention in ("physx", "mjwarp"):
        assert get_articulation_name_ordering(articulation, convention, kind="joint") == ("shoulder", "elbow")
        assert get_articulation_name_ordering(articulation, convention, kind="body") == ("base", "arm")


def test_mjwarp_ordering_helper_reports_actionable_cross_backend_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explain how to recover when MJWarp ordering discovery is unavailable, forwarding the specific reason."""

    class _Articulation:
        __backend_name__ = "physx"
        # A convention absent from the native declaration bypasses the identity fast path.
        __backend_native_orderings__ = ("physx",)
        _ordering_convention_name_cache: dict = {}
        backend_joint_names = ("hip", "knee")
        backend_body_names = ("base", "foot")

    monkeypatch.setattr(ordering_resolvers, "_get_mjwarp_names_from_newton_usd_builder", lambda _: None)

    with pytest.raises(NotImplementedError) as exc_info:
        get_articulation_name_ordering(_Articulation(), "mjwarp", kind="body")

    message = str(exc_info.value)
    assert "Unable to resolve 'mjwarp' body ordering" in message
    assert "active backend 'physx'" in message
    assert "ArticulationCfg.body_ordering" in message
    assert "explicit body-name permutation" in message
    assert "mjwarp_usd_builder: the Newton USD builder returned no articulation names" in message

    monkeypatch.setattr(
        ordering_resolvers, "_describe_newton_usd_builder_unavailability", lambda _: "no current USD stage is available"
    )
    with pytest.raises(NotImplementedError, match="mjwarp_usd_builder: no current USD stage is available"):
        get_articulation_name_ordering(_Articulation(), "mjwarp", kind="joint")


def _install_source_asset_resolver(monkeypatch: pytest.MonkeyPatch, resolve_matching_prims_from_source) -> None:
    """Route the resolver's lazy ``isaaclab.sim.utils.queries`` imports to the given source-prim query."""
    import isaaclab.sim.utils.queries as queries

    monkeypatch.setattr(queries, "resolve_matching_prims_from_source", resolve_matching_prims_from_source)
    monkeypatch.setattr(queries, "path_expr_to_glob", lambda path_expr: path_expr)


_ROBOT_SCHEMA_PRIM_PATH = "/World/envs/env_0/Robot"
_ROBOT_SCHEMA_SOURCE_EXPR = "/World/envs/env_[^/]+/Robot"


def _author_robot_schema_relationship(prim: Usd.Prim, relationship_name: str, target_paths: list[str]) -> None:
    """Author a robot-schema relationship on a real prim with the given target prim paths."""
    prim.CreateRelationship(relationship_name).SetTargets([Sdf.Path(path) for path in target_paths])


def _author_robot_schema_stage(child_names: tuple[str, ...]) -> tuple[Usd.Stage, Usd.Prim]:
    """Create an in-memory stage with a robot prim and the named leaf child prims."""
    stage = Usd.Stage.CreateInMemory()
    robot_prim = stage.DefinePrim(_ROBOT_SCHEMA_PRIM_PATH, "Xform")
    for child in child_names:
        stage.DefinePrim(f"{_ROBOT_SCHEMA_PRIM_PATH}/{child}", "Xform")
    return stage, robot_prim


def _install_robot_schema_source_asset(monkeypatch: pytest.MonkeyPatch, robot_prim: Usd.Prim) -> None:
    """Route source-asset resolution to a single authored robot prim for robot-schema discovery."""

    def _resolve_matching_prims_from_source(path_expr, predicate=None, expected_num_matches=None):
        assert path_expr == _ROBOT_SCHEMA_SOURCE_EXPR
        return [(robot_prim, _ROBOT_SCHEMA_SOURCE_EXPR)]

    _install_source_asset_resolver(monkeypatch, _resolve_matching_prims_from_source)


def _make_robot_schema_articulation(
    *,
    backend_joint_names: tuple[str, ...] | None = None,
    backend_body_names: tuple[str, ...] | None = None,
) -> types.SimpleNamespace:
    """Build an articulation surface that resolves robot-schema ordering from an in-memory stage."""
    return types.SimpleNamespace(
        __backend_name__="newton",
        _ordering_convention_name_cache={},
        cfg=types.SimpleNamespace(prim_path=_ROBOT_SCHEMA_SOURCE_EXPR, articulation_root_prim_path=None),
        backend_joint_names=list(backend_joint_names) if backend_joint_names is not None else [],
        backend_body_names=list(backend_body_names) if backend_body_names is not None else [],
    )


def test_robot_schema_ordering_helper_resolves_canonical_name_override_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve joint ordering from authored relationships honoring the canonical ``isaac:NameOverride``."""
    stage, robot_prim = _author_robot_schema_stage(("joint_a_prim", "joint_b", "joint_c"))
    _author_robot_schema_relationship(
        robot_prim,
        "isaac:physics:robotJoints",
        [
            f"{_ROBOT_SCHEMA_PRIM_PATH}/joint_b",
            f"{_ROBOT_SCHEMA_PRIM_PATH}/joint_a_prim",
            f"{_ROBOT_SCHEMA_PRIM_PATH}/joint_c",
        ],
    )
    # The canonical uppercase ``NameOverride`` renames the target prim to its backend joint name.
    stage.GetPrimAtPath(f"{_ROBOT_SCHEMA_PRIM_PATH}/joint_a_prim").CreateAttribute(
        "isaac:NameOverride", Sdf.ValueTypeNames.String
    ).Set("joint_a")
    _install_robot_schema_source_asset(monkeypatch, robot_prim)

    articulation = _make_robot_schema_articulation(backend_joint_names=("joint_a", "joint_b", "joint_c"))

    assert get_articulation_name_ordering(articulation, "robot_schema", kind="joint") == (
        "joint_b",
        "joint_a",
        "joint_c",
    )
    # The public resolver entry point routes through the same authored-relationship discovery.
    assert _resolve_articulation_ordering_names(
        kind="joint",
        backend_names=tuple(articulation.backend_joint_names),
        ordering="robot_schema",
        active_backend_name=articulation.__backend_name__,
        articulation=articulation,
    ) == ("joint_b", "joint_a", "joint_c")


def test_robot_schema_ordering_helper_resolves_fallback_name_override_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve body ordering via the fallback ``isaac:nameOverride`` spelling, dropping extra targets."""
    stage, robot_prim = _author_robot_schema_stage(("base_prim", "tool_site", "thigh", "foot"))
    _author_robot_schema_relationship(
        robot_prim,
        "isaac:physics:robotLinks",
        [
            f"{_ROBOT_SCHEMA_PRIM_PATH}/base_prim",
            f"{_ROBOT_SCHEMA_PRIM_PATH}/tool_site",
            f"{_ROBOT_SCHEMA_PRIM_PATH}/thigh",
            f"{_ROBOT_SCHEMA_PRIM_PATH}/foot",
        ],
    )
    # The fallback lowercase ``nameOverride`` renames the root target; tool_site is absent from the
    # backend names and must be dropped by the complete-permutation filter.
    stage.GetPrimAtPath(f"{_ROBOT_SCHEMA_PRIM_PATH}/base_prim").CreateAttribute(
        "isaac:nameOverride", Sdf.ValueTypeNames.String
    ).Set("base")
    _install_robot_schema_source_asset(monkeypatch, robot_prim)

    articulation = _make_robot_schema_articulation(backend_body_names=("base", "thigh", "foot"))

    assert get_articulation_name_ordering(articulation, "robot_schema", kind="body") == ("base", "thigh", "foot")


def test_robot_schema_ordering_helper_rejects_incomplete_relationships(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject robot schema relationships that are not complete backend-name permutations."""
    stage, robot_prim = _author_robot_schema_stage(("joint_a", "joint_b"))
    _author_robot_schema_relationship(
        robot_prim,
        "isaac:physics:robotJoints",
        [f"{_ROBOT_SCHEMA_PRIM_PATH}/joint_b", f"{_ROBOT_SCHEMA_PRIM_PATH}/joint_a"],
    )
    _install_robot_schema_source_asset(monkeypatch, robot_prim)

    articulation = _make_robot_schema_articulation(backend_joint_names=("joint_a", "joint_b", "joint_c"))

    with pytest.raises(NotImplementedError) as exc_info:
        get_articulation_name_ordering(articulation, "robot_schema", kind="joint")

    message = str(exc_info.value)
    assert "Unable to resolve 'robot_schema' joint ordering" in message
    assert "robot_schema: incomplete permutation (missing=['joint_c'], extra=[])" in message


def test_robot_schema_ordering_helper_reports_unresolvable_relationship_target(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Name the unresolvable target in both the warning log and the terminal failure message."""
    stage, robot_prim = _author_robot_schema_stage(("joint_a",))
    # joint_typo is authored as a relationship target but never defined on the stage, so USD resolves
    # it to an invalid prim.
    unresolved_target_path = f"{_ROBOT_SCHEMA_PRIM_PATH}/joint_typo"
    _author_robot_schema_relationship(
        robot_prim,
        "isaac:physics:robotJoints",
        [f"{_ROBOT_SCHEMA_PRIM_PATH}/joint_a", unresolved_target_path],
    )
    _install_robot_schema_source_asset(monkeypatch, robot_prim)

    # A second backend joint name that the single resolvable target cannot cover, so resolution falls
    # through to the terminal failure instead of an incomplete-but-silent success.
    articulation = _make_robot_schema_articulation(backend_joint_names=("joint_a", "joint_b"))

    caplog.set_level(logging.WARNING, logger="isaaclab.assets.articulation.ordering_resolvers")

    with pytest.raises(NotImplementedError) as exc_info:
        get_articulation_name_ordering(articulation, "robot_schema", kind="joint")

    message = str(exc_info.value)
    assert unresolved_target_path in message
    assert any(unresolved_target_path in record.message for record in caplog.records)


def test_robot_schema_ordering_helper_rejects_duplicate_relationship_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise instead of silently deduplicating a target reached twice through nested robots.

    USD collapses a relationship that lists the same target path twice, so the duplicate a real
    stage can express is the same leaf prim reached through two distinct nested robot-schema
    relationships. That nested case is exactly what the resolver must reject rather than dedupe.
    """
    stage, robot_prim = _author_robot_schema_stage(("sub_a", "sub_b"))
    sub_a_prim = stage.GetPrimAtPath(f"{_ROBOT_SCHEMA_PRIM_PATH}/sub_a")
    sub_b_prim = stage.GetPrimAtPath(f"{_ROBOT_SCHEMA_PRIM_PATH}/sub_b")
    duplicated_target_path = f"{_ROBOT_SCHEMA_PRIM_PATH}/joint_a"
    stage.DefinePrim(duplicated_target_path, "Xform")
    _author_robot_schema_relationship(
        robot_prim,
        "isaac:physics:robotJoints",
        [f"{_ROBOT_SCHEMA_PRIM_PATH}/sub_a", f"{_ROBOT_SCHEMA_PRIM_PATH}/sub_b"],
    )
    _author_robot_schema_relationship(sub_a_prim, "isaac:physics:robotJoints", [duplicated_target_path])
    _author_robot_schema_relationship(sub_b_prim, "isaac:physics:robotJoints", [duplicated_target_path])
    _install_robot_schema_source_asset(monkeypatch, robot_prim)

    articulation = _make_robot_schema_articulation(backend_joint_names=("joint_a", "joint_b"))

    with pytest.raises(ValueError, match=f"Duplicate .* target '{duplicated_target_path}'"):
        get_articulation_name_ordering(articulation, "robot_schema", kind="joint")


def _install_newton_usd_builder_mocks(
    monkeypatch: pytest.MonkeyPatch, stage: Usd.Stage, calls: dict, view_names: dict, model: object = None
):
    """Install mocked Newton modules and a current-stage provider around a real in-memory stage.

    Only the optional Newton dependency (unavailable in this unit-test env) is mocked; ``pxr`` stays
    real so the resolver reads real prims and a real stage. Returns nothing; records builder activity
    into :paramref:`calls`, serves :paramref:`view_names` from the mocked articulation view, and
    finalizes to :paramref:`model`.
    """

    class _JointType:
        FREE = 0
        FIXED = 1
        REVOLUTE = 2
        PRISMATIC = 3
        BALL = 4

    class _SolverMuJoCo:
        @staticmethod
        def register_custom_attributes(builder) -> None:
            calls["registered"] += 1

    class _ModelBuilder:
        def __init__(self, up_axis):
            self.up_axis = up_axis

        def add_usd(self, stage, **kwargs):
            calls["add_usd"].append(kwargs)

        def finalize(self, **kwargs):
            calls["finalize"].append(kwargs)
            return model

    class _ArticulationView:
        def __init__(self, model, pattern, **kwargs):
            calls["views"].append((pattern, kwargs))
            self.joint_dof_names = list(view_names["joint"])
            self.link_names = list(view_names["body"])
            self.articulation_ids = types.SimpleNamespace(numpy=lambda: np.array([[0]]))

    newton_mod = types.ModuleType("newton")
    newton_mod.JointType = _JointType
    newton_mod.ModelBuilder = _ModelBuilder
    newton_mod.solvers = types.SimpleNamespace(SolverMuJoCo=_SolverMuJoCo)
    selection_mod = types.ModuleType("newton.selection")
    selection_mod.ArticulationView = _ArticulationView
    schemas_mod = types.ModuleType("newton._src.usd.schemas")
    schemas_mod.SchemaResolverNewton = lambda: "newton_schema"
    schemas_mod.SchemaResolverPhysx = lambda: "physx_schema"
    monkeypatch.setitem(sys.modules, "newton", newton_mod)
    monkeypatch.setitem(sys.modules, "newton.selection", selection_mod)
    monkeypatch.setitem(sys.modules, "newton._src.usd.schemas", schemas_mod)
    monkeypatch.setattr("isaaclab.sim.utils.stage.get_current_stage", lambda: stage)


def _install_newton_model_case(
    monkeypatch: pytest.MonkeyPatch, bodies: tuple, joints: tuple, root: str = "base", loop_joints: int = 0
):
    """Serve a mocked Newton model of ``(name, parent, child, type)`` joints; the last ``loop_joints`` close loops.

    ``root`` is the ArticulationRootAPI prim, a container unless it names a body.
    """
    calls = {"add_usd": [], "finalize": [], "views": [], "registered": 0}

    stage = Usd.Stage.CreateInMemory()
    robot_prim = stage.DefinePrim("/World/envs/env_0/Robot", "Xform")
    root_prim = stage.DefinePrim("/World/envs/env_0/Robot/base", "Xform")

    def _resolve_matching_prims_from_source(path_expr, predicate=None, expected_num_matches=None):
        assert path_expr == "/World/envs/env_[^/]+/Robot"
        if predicate is None:
            return [(robot_prim, "/World/envs/env_[^/]+/Robot")]
        return [(root_prim, "/World/envs/env_[^/]+/Robot/base")]

    def _array(values):
        return types.SimpleNamespace(numpy=lambda: np.array(values))

    joint_names, parents, children, joint_types = zip(*joints)
    model = types.SimpleNamespace(
        joint_label=[f"/World/envs/env_0/Robot/{name}" for name in joint_names],
        joint_parent=_array(parents),
        joint_child=_array(children),
        joint_type=_array(joint_types),
        body_label=[f"/World/envs/env_0/Robot/{body}" for body in bodies],
        articulation_start=_array([0, len(joints)]),
        articulation_end=_array([len(joints) - loop_joints]),
        articulation_label=[f"/World/envs/env_0/Robot/{root}"],
    )
    dof_names = tuple(name for name, _, _, joint_type in joints[: len(joints) - loop_joints] if joint_type > 1)
    body_names = tuple(body.rsplit("/", 1)[-1] for body in bodies)
    _install_newton_usd_builder_mocks(monkeypatch, stage, calls, {"joint": dof_names, "body": body_names}, model)
    _install_source_asset_resolver(monkeypatch, _resolve_matching_prims_from_source)

    class _Articulation:
        __backend_name__ = "newton"
        _ordering_convention_name_cache: dict = {}
        cfg = types.SimpleNamespace(prim_path="/World/envs/env_[^/]+/Robot", articulation_root_prim_path=None)
        backend_joint_names = dof_names
        backend_body_names = body_names

    return _Articulation(), calls


def test_physx_ordering_helper_builds_bfs_newton_view_from_usd_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve PhysX ordering from Newton's BFS USD builder, re-rooted and re-sorted the way PhysX walks the tree.

    The articulation root is a container, so Newton's "bfs" starts at the first body of the joint chain while PhysX
    starts at the graph center ``b``. PhysX also visits ``b``'s links by joint type before joint path.
    """
    # Links a-b, then b-c (prismatic), b-d (revolute) and b-m (fixed); Newton adds a free joint to a.
    joints = (("free", -1, 0, 0), ("ab", 0, 1, 2), ("bc", 1, 2, 3), ("bd", 1, 3, 2), ("bm", 1, 4, 1))
    articulation, calls = _install_newton_model_case(monkeypatch, ("a", "b", "c", "d", "m"), joints)

    assert get_articulation_name_ordering(articulation, "physx", kind="joint") == ("ab", "bd", "bc")
    assert get_articulation_name_ordering(articulation, "physx", kind="body") == ("b", "m", "a", "d", "c")
    assert calls["registered"] == 1
    assert len(calls["add_usd"]) == 1
    assert calls["add_usd"][0]["root_path"] == "/World/envs/env_0/Robot"
    assert calls["add_usd"][0]["joint_ordering"] == "bfs"
    assert calls["add_usd"][0]["bodies_follow_joint_ordering"] is True
    assert calls["views"] == [("/World/envs/env_0/Robot/base", {"verbose": False, "exclude_joint_types": [0, 1]})]


def test_physx_ordering_helper_roots_at_the_root_api_body_before_world_joints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Root the "physx" order at the ArticulationRootAPI body even when another body is jointed to the world."""
    joints = (("a_world", -1, 0, 1), ("ab", 0, 1, 2))
    articulation, _ = _install_newton_model_case(monkeypatch, ("a", "b"), joints, root="b")

    assert get_articulation_name_ordering(articulation, "physx", kind="body") == ("b", "a")


@pytest.mark.parametrize(
    ("bodies", "joints", "loop_joints", "reason"),
    [
        (("a", "b"), (("free", -1, 0, 0), ("ab", 0, 1, 2)), 0, "two bodies tie as its graph center"),
        (("a", "a/b", "a/b/c"), (("free", -1, 0, 0), ("ab", 0, 1, 2), ("bc", 1, 2, 2)), 0, "nested in each other"),
        (("a", "b", "c"), (("free", -1, 0, 0), ("ab", 0, 1, 2), ("bc", 1, 2, 2), ("ca", 2, 0, 2)), 1, "loop-closing"),
        (
            ("a", "b", "c", "d"),
            (("wa", -1, 0, 1), ("ab", 0, 1, 2), ("wc", -1, 2, 1), ("cd", 2, 3, 2)),
            0,
            "not reached",
        ),
    ],
)
def test_physx_ordering_helper_rejects_root_choices_it_does_not_emulate(
    monkeypatch: pytest.MonkeyPatch, bodies: tuple, joints: tuple, loop_joints: int, reason: str
) -> None:
    """Refuse the "physx" order where OVPhysX's root choice is not emulated, rather than guess one."""
    articulation, _ = _install_newton_model_case(monkeypatch, bodies, joints, loop_joints=loop_joints)

    with pytest.raises(NotImplementedError, match=reason):
        get_articulation_name_ordering(articulation, "physx", kind="joint")


def test_symbolic_resolver_does_not_cache_incomplete_builder_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cache a builder result only when both joint and body orders are complete."""
    calls = []

    class _Articulation:
        __backend_name__ = "physx"
        _ordering_convention_name_cache: dict = {}
        backend_joint_names = ("joint_0", "joint_1")
        backend_body_names = ("body_0", "body_1")

    articulation = _Articulation()
    builder_names = {
        "joint": ("joint_0",),
        "body": ("body_1", "body_0"),
    }

    def _build_names(candidate):
        calls.append(candidate)
        return builder_names

    monkeypatch.setattr(ordering_resolvers, "_get_mjwarp_names_from_newton_usd_builder", _build_names)

    with pytest.raises(NotImplementedError, match="Unable to resolve 'mjwarp' joint ordering") as exc_info:
        get_articulation_name_ordering(articulation, "mjwarp", kind="joint")
    assert "mjwarp_usd_builder: joint names are not a complete permutation" in str(exc_info.value)
    assert "missing=['joint_1']" in str(exc_info.value)
    assert articulation._ordering_convention_name_cache == {}

    builder_names["joint"] = ("joint_1", "joint_0")
    assert get_articulation_name_ordering(articulation, "mjwarp", kind="joint") == ("joint_1", "joint_0")
    assert get_articulation_name_ordering(articulation, "mjwarp", kind="body") == ("body_1", "body_0")
    assert calls == [articulation, articulation]


def test_symbolic_cross_backend_resolver_normalizes_newton_multi_dof_joint_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normalize Newton multi-DoF spelling only when each match is unique."""

    class _Articulation:
        __backend_name__ = "physx"
        _ordering_convention_name_cache: dict = {}
        backend_joint_names = ("hinge", "ball_rot_z", "ball_rot_x", "ball_rot_y")
        backend_body_names = ("base",)

    articulation = _Articulation()
    monkeypatch.setattr(
        ordering_resolvers,
        "_get_mjwarp_names_from_newton_usd_builder",
        lambda _: {
            "joint": ("ball:rot_x", "ball:rot_y", "ball:rot_z", "hinge"),
            "body": ("base",),
        },
    )

    user_names = _resolve_articulation_ordering_names(
        kind="joint",
        backend_names=articulation.backend_joint_names,
        ordering=ArticulationOrderingConvention.MJWARP,
        active_backend_name=articulation.__backend_name__,
        articulation=articulation,
    )

    assert user_names == ("ball_rot_x", "ball_rot_y", "ball_rot_z", "hinge")
    name_map = build_articulation_name_map(
        kind="joint",
        backend_names=articulation.backend_joint_names,
        user_names=user_names,
        device="cpu",
    )
    assert name_map.user_to_backend_indices == (2, 3, 1, 0)


def test_multi_dof_name_normalization_keeps_ambiguous_spellings() -> None:
    """Do not rewrite separator variants when canonical backend names collide."""
    convention_names = ("ball:rot_x", "ball_rot:x")
    backend_names = ("ball_rot_x", "ball:rot_x")

    assert ordering_resolvers._match_backend_joint_name_spellings(convention_names, backend_names) == convention_names


class _LegacyArticulation(BaseArticulation):
    """Old-style backend that predates the ordering introspection properties."""

    @property
    def data(self):
        return self._data

    @property
    def joint_names(self) -> list[str]:
        return self._joint_names

    @property
    def body_names(self) -> list[str]:
        return self._body_names


# The real AssetBase is abstract; these doubles only exercise BaseArticulation's ordering helpers.
_LegacyArticulation.__abstractmethods__ = frozenset()


class _IncompleteArticulation(BaseArticulation):
    """Backend overriding neither the public nor the backend name properties."""

    @property
    def data(self):
        return self._data


_IncompleteArticulation.__abstractmethods__ = frozenset()


def _make_ordering_resolution_articulation(
    *,
    body_ordering,
    backend_body_names: tuple[str, ...] = ("base", "foot"),
    is_fixed_base: bool,
):
    """Create a minimal articulation-shaped object for base ordering resolution."""
    data = types.SimpleNamespace(
        joint_ordering=None,
        body_ordering=None,
        joint_names=None,
        body_names=None,
        _apply_ordering_maps_after_resolve=lambda: None,
    )
    articulation = types.SimpleNamespace(
        __backend_name__="mock",
        _ordering_convention_name_cache={},
        cfg=types.SimpleNamespace(
            prim_path="/World/Robot",
            joint_ordering=None,
            body_ordering=body_ordering,
        ),
        data=data,
        backend_joint_names=["joint"],
        backend_body_names=list(backend_body_names),
        is_fixed_base=is_fixed_base,
        device="cpu",
    )
    articulation._resolve_axis_ordering = BaseArticulation._resolve_axis_ordering.__get__(articulation)
    return articulation


def test_base_articulation_ordering_contract_preserves_legacy_subclasses() -> None:
    """Keep third-party backends instantiable while ordering properties are deprecated fallbacks."""
    articulation = object.__new__(_LegacyArticulation)
    articulation._joint_names = ["hip", "knee"]
    articulation._body_names = ["base", "foot"]
    articulation._data = types.SimpleNamespace(joint_ordering=None, body_ordering=None)

    with pytest.warns(DeprecationWarning, match="override backend_joint_names"):
        assert articulation.backend_joint_names == ["hip", "knee"]
    with pytest.warns(DeprecationWarning, match="override backend_body_names"):
        assert articulation.backend_body_names == ["base", "foot"]
    assert articulation.joint_ordering is None
    assert articulation.body_ordering is None


def test_backend_name_fallbacks_reject_missing_overrides() -> None:
    """Raise instead of recursing when a backend overrides neither name property of an axis."""
    articulation = object.__new__(_IncompleteArticulation)
    articulation._data = types.SimpleNamespace(
        joint_ordering=None, body_ordering=None, joint_names=None, body_names=None
    )

    with pytest.raises(NotImplementedError, match="joint_names"):
        _ = articulation.backend_joint_names
    with pytest.raises(NotImplementedError, match="body_names"):
        _ = articulation.backend_body_names
    # The public properties funnel into the same fallbacks and must fail identically.
    with pytest.raises(NotImplementedError, match="joint_names"):
        _ = articulation.joint_names
    with pytest.raises(NotImplementedError, match="body_names"):
        _ = articulation.body_names


def _make_map_ids_articulation(*, permuted: bool) -> _LegacyArticulation:
    """Create a name-mapping articulation with a 3-cycle joint/body permutation or identity maps."""
    articulation = object.__new__(_LegacyArticulation)
    articulation._joint_names = ["j_b", "j_c", "j_a"]
    articulation._body_names = ["link", "foot", "base"]
    if permuted:
        # Opposite 3-cycles per axis: joint user_to_backend == (1, 2, 0) differs from its
        # backend_to_user == (2, 0, 1) and from the body maps (u2b == (2, 0, 1)), so neither
        # a direction-swapped nor an axis-swapped implementation can pass.
        joint_ordering = build_articulation_name_map(
            kind="joint", backend_names=("j_a", "j_b", "j_c"), user_names=("j_b", "j_c", "j_a"), device="cpu"
        )
        body_ordering = build_articulation_name_map(
            kind="body", backend_names=("base", "link", "foot"), user_names=("foot", "base", "link"), device="cpu"
        )
    else:
        joint_ordering = None
        body_ordering = None
    articulation._data = types.SimpleNamespace(joint_ordering=joint_ordering, body_ordering=body_ordering)
    return articulation


@pytest.mark.pr
def test_map_ids_to_backend_applies_three_cycle_permutation() -> None:
    """Translate public indices through the exact user-to-backend direction of a 3-cycle."""
    articulation = _make_map_ids_articulation(permuted=True)

    assert articulation.map_joint_ids_to_backend([0, 1, 2]) == [1, 2, 0]
    assert articulation.map_joint_ids_to_backend([2, 0]) == [0, 1]
    assert articulation.map_body_ids_to_backend([0, 1, 2]) == [2, 0, 1]
    assert articulation.map_body_ids_to_backend([1]) == [0]


def test_map_ids_to_backend_handles_slice_selectors() -> None:
    """Accept slice selectors on both the identity and the permutation paths."""
    permuted = _make_map_ids_articulation(permuted=True)
    assert permuted.map_joint_ids_to_backend(slice(None)) == [1, 2, 0]
    assert permuted.map_joint_ids_to_backend(slice(1, 3)) == [2, 0]
    assert permuted.map_body_ids_to_backend(slice(None)) == [2, 0, 1]
    assert permuted.map_body_ids_to_backend(slice(0, 3, 2)) == [2, 1]

    identity = _make_map_ids_articulation(permuted=False)
    all_items = slice(None)
    assert identity.map_joint_ids_to_backend(all_items) is all_items
    assert identity.map_body_ids_to_backend(all_items) is all_items
    # The default (``None``) ordering returns list selectors unchanged as well.
    ids = [2, 0, 1]
    assert identity.map_joint_ids_to_backend(ids) is ids
    assert identity.map_body_ids_to_backend(ids) is ids


@pytest.mark.parametrize("ordering", [("foot", "base"), ArticulationOrderingConvention.MJWARP])
def test_fixed_base_body_ordering_rejects_root_relocation(ordering, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject explicit and symbolic fixed-base orders that move the root from public index zero."""
    monkeypatch.setattr(
        ordering_resolvers,
        "_get_mjwarp_names_from_newton_usd_builder",
        lambda _: {"joint": ("joint",), "body": ("foot", "base")},
    )
    articulation = _make_ordering_resolution_articulation(body_ordering=ordering, is_fixed_base=True)

    with pytest.raises(ValueError) as exc_info:
        BaseArticulation._resolve_and_install_ordering_maps(articulation)

    assert str(exc_info.value) == (
        "Invalid body_ordering for fixed-base articulation '/World/Robot': root body 'base' must remain at public "
        "index 0, but was requested at index 1. Put 'base' first; all remaining bodies may be reordered freely."
    )
    assert articulation.data.body_ordering is None


def test_floating_base_body_ordering_accepts_root_relocation() -> None:
    """Allow a complete body permutation to move the root for floating-base articulations."""
    articulation = _make_ordering_resolution_articulation(
        body_ordering=("foot", "base"),
        is_fixed_base=False,
    )

    BaseArticulation._resolve_and_install_ordering_maps(articulation)

    assert articulation.data.body_names == ["foot", "base"]


@pytest.mark.pr
def test_build_articulation_name_map_builds_permutation_indices_and_device_maps() -> None:
    """Build CPU and device maps for an explicit user ordering permutation."""
    name_map = build_articulation_name_map(
        kind="body",
        backend_names=("base", "left_foot", "right_foot"),
        user_names=("right_foot", "base", "left_foot"),
        device="cpu",
    )

    assert name_map.user_to_backend_indices == (2, 0, 1)
    assert name_map.backend_to_user_indices == (1, 2, 0)
    assert name_map.user_to_backend is not None
    assert name_map.backend_to_user is not None
    np.testing.assert_array_equal(name_map.user_to_backend.numpy(), np.asarray([2, 0, 1], dtype=np.int32))
    np.testing.assert_array_equal(name_map.backend_to_user.numpy(), np.asarray([1, 2, 0], dtype=np.int32))


@pytest.mark.parametrize(
    ("kind", "backend_names", "user_names", "message"),
    [
        ("joint", ("hip", "hip"), ("hip", "knee"), "Duplicate backend joint names"),
        ("body", ("base", "foot"), ("base", "base"), "Duplicate requested body names"),
        ("joint", ("hip", "knee"), ("hip", "wheel"), r"Missing=\['knee'\], extra=\['wheel'\]"),
    ],
)
def test_build_articulation_name_map_rejects_ambiguous_or_incomplete_names(
    kind: str, backend_names: tuple, user_names: tuple, message: str
) -> None:
    """Reject duplicate backend/requested names and requested names that are not a complete permutation."""
    with pytest.raises(ValueError, match=message):
        build_articulation_name_map(kind=kind, backend_names=backend_names, user_names=user_names, device="cpu")


def test_build_articulation_name_map_returns_none_for_identity() -> None:
    """Identity orderings have no map object; None is the single identity state."""
    backend_names = ("j_a", "j_b", "j_c")
    assert (
        build_articulation_name_map(kind="joint", backend_names=backend_names, user_names=backend_names, device="cpu")
        is None
    )
    assert build_articulation_name_map(kind="joint", backend_names=backend_names, user_names=None, device="cpu") is None
