# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

"""Simulation-free Newton articulation logic: index kernels, the shape-count axis, and joint target-mode resolution
on a model builder before solver initialization."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from isaaclab_newton.assets import Articulation
from isaaclab_newton.assets.articulation import kernels as articulation_kernels
from isaaclab_newton.assets.articulation.actuator_control import NewtonActuatorControl
from isaaclab_newton.physics import NewtonBuilderCfg, NewtonCfg
from newton import JointTargetMode, JointType, ModelBuilder
from newton.solvers import SolverMuJoCo

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuator, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import SimulationContext

pytestmark = pytest.mark.pr


def _selector(values: list[int], dtype: type) -> wp.array:
    """Create a CPU Warp selector with the requested integer width."""
    return wp.array(values, dtype=dtype, device="cpu")


@pytest.mark.parametrize(("env_dtype", "joint_dtype"), [(wp.int32, wp.int32), (wp.int64, wp.int64)])
def test_write_joint_limit_data_to_user_and_backend_index_accepts_index_dtypes(
    env_dtype: type, joint_dtype: type
) -> None:
    """Write partial user-order joint limits into user and backend-order buffers."""
    limits_np = np.asarray([[[1.0, 3.0], [2.0, 5.0]], [[-1.0, 1.0], [4.0, 8.0]]], dtype=np.float32)
    limits = wp.array(limits_np, dtype=wp.vec2f, device="cpu")
    env_ids = _selector([0, 1], env_dtype)
    user_ids = _selector([2, 0], joint_dtype)
    user_to_backend = wp.array(np.asarray([1, 2, 0], dtype=np.int32), dtype=wp.int32, device="cpu")
    user_lower = wp.zeros((2, 3), dtype=wp.float32, device="cpu")
    user_upper = wp.zeros((2, 3), dtype=wp.float32, device="cpu")
    user_limits = wp.zeros((2, 3), dtype=wp.vec2f, device="cpu")
    backend_lower = wp.zeros((2, 3), dtype=wp.float32, device="cpu")
    backend_upper = wp.zeros((2, 3), dtype=wp.float32, device="cpu")
    soft_limits = wp.zeros((2, 3), dtype=wp.vec2f, device="cpu")
    default_pos = wp.array(
        np.asarray([[0.0, 0.0, 4.0], [0.0, 0.0, 0.0]], dtype=np.float32), dtype=wp.float32, device="cpu"
    )
    clamped_defaults = wp.zeros(1, dtype=wp.int32, device="cpu")
    kernel = articulation_kernels.write_joint_limit_data_to_user_and_backend_index
    if env_dtype != wp.int32 or joint_dtype != wp.int32:
        kernel = articulation_kernels.write_joint_limit_data_to_user_and_backend_index_kernel(env_ids, user_ids)

    wp.launch(
        kernel,
        dim=limits.shape,
        inputs=[limits, 1.0, env_ids, user_ids, user_to_backend, True],
        outputs=[
            user_lower,
            user_upper,
            user_limits,
            backend_lower,
            backend_upper,
            soft_limits,
            default_pos,
            clamped_defaults,
        ],
        device="cpu",
    )

    np.testing.assert_allclose(user_lower.numpy(), np.asarray([[2.0, 0.0, 1.0], [4.0, 0.0, -1.0]], dtype=np.float32))
    np.testing.assert_allclose(user_upper.numpy(), np.asarray([[5.0, 0.0, 3.0], [8.0, 0.0, 1.0]], dtype=np.float32))
    np.testing.assert_allclose(backend_lower.numpy(), np.asarray([[1.0, 2.0, 0.0], [-1.0, 4.0, 0.0]], dtype=np.float32))
    np.testing.assert_allclose(backend_upper.numpy(), np.asarray([[3.0, 5.0, 0.0], [1.0, 8.0, 0.0]], dtype=np.float32))
    np.testing.assert_allclose(
        user_limits.numpy(),
        np.asarray([[[2.0, 5.0], [0.0, 0.0], [1.0, 3.0]], [[4.0, 8.0], [0.0, 0.0], [-1.0, 1.0]]], dtype=np.float32),
    )
    np.testing.assert_allclose(default_pos.numpy(), np.asarray([[2.0, 0.0, 3.0], [4.0, 0.0, 0.0]], dtype=np.float32))
    assert clamped_defaults.numpy()[0] == 3


def test_num_shapes_per_body_follows_public_body_order() -> None:
    """Align Newton shape counts with the public body-name axis."""

    class _ShapeCountSurface:
        backend_num_shapes_per_body = Articulation.backend_num_shapes_per_body
        num_shapes_per_body = Articulation.num_shapes_per_body

    articulation = _ShapeCountSurface()
    articulation._num_shapes_per_body_backend = None
    articulation._root_view = SimpleNamespace(
        body_shapes=((), (object(), object()), (object(), object(), object())),
    )
    articulation.body_ordering = SimpleNamespace(
        user_to_backend_indices=(2, 0, 1),
    )

    assert articulation.num_shapes_per_body == [3, 0, 2]


def test_joint_target_modes_are_resolved_once_for_replicas(monkeypatch):
    """Target modes are resolved on the first replica and copied to the others."""
    builder = SimpleNamespace(
        articulation_label=["/World/Env_0/Robot", "/World/Env_1/Robot"],
        articulation_start=[0, 1],
        articulation_end=[1, 2],
        joint_type=[JointType.REVOLUTE, JointType.REVOLUTE],
        joint_qd_start=[0, 1],
        joint_label=["/World/Env_0/Robot/joint", "/World/Env_1/Robot/joint"],
        joint_target_mode=[int(JointTargetMode.NONE)] * 2,
        joint_target_ke=[0.0] * 2,
        joint_target_kd=[0.0] * 2,
    )
    cfg = SimpleNamespace(
        prim_path="/World/Env_[^/]*/Robot",
        articulation_root_prim_path="",
        actuators={"joint": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=10.0, damping=0.0)},
    )
    monkeypatch.setattr(
        SimulationContext, "instance", lambda: SimpleNamespace(backend_manager=SimpleNamespace(builder=builder))
    )

    Articulation._configure_joint_target_modes(SimpleNamespace(cfg=cfg), None)

    assert builder.joint_target_mode == [int(JointTargetMode.POSITION)] * 2


class CustomDrive(ImplicitActuator):
    """Implicit actuator with a class name that does not encode its execution type."""


def _make_target_mode_builder(
    monkeypatch, joint_names: list[str], modes: list[JointTargetMode], stiffness: list[float], damping: list[float]
) -> ModelBuilder:
    """Build a zero-gain articulated model builder for target-mode tests."""
    sim = object.__new__(sim_utils.SimulationContext)
    sim.cfg = SimpleNamespace(physics=NewtonCfg())
    sim._backend_registry = []
    monkeypatch.setattr(sim_utils.SimulationContext, "instance", lambda: sim)
    builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
    sim.backend_manager = SimpleNamespace(builder=builder)
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    parent = -1
    joint_ids = []
    for joint_name in joint_names:
        link = builder.add_link(mass=1.0, inertia=inertia, label=f"/World/Env_0/Robot/{joint_name}_link")
        joint_ids.append(
            builder.add_joint_revolute(
                parent,
                link,
                target_ke=0.0,
                target_kd=0.0,
                label=f"/World/Env_0/Robot/{joint_name}",
            )
        )
        parent = link
    builder.add_articulation(joint_ids, label="/World/Env_0/Robot")
    builder.articulation_label = ["/World/Env_0/Robot"]
    builder.joint_target_mode = [int(mode) for mode in modes]
    builder.joint_target_ke = stiffness
    builder.joint_target_kd = damping
    return builder


@pytest.mark.parametrize(
    ("actuator_cfg", "expected_native_groups"),
    [
        (ImplicitActuatorCfg(joint_names_expr=["joint"], stiffness=10.0, damping=1.0), set()),
        (IdealPDActuatorCfg(joint_names_expr=["joint"], stiffness=None, damping=None), {"explicit"}),
    ],
    ids=["implicit", "explicit"],
)
def test_prepare_native_actuators_activates_only_explicit_groups(monkeypatch, actuator_cfg, expected_native_groups):
    """Keep implicit-only articulations on the solver-drive path and leave solver gains untouched.

    Explicit groups activate the Newton-actuator path without writing gains; collection construction resolves
    the actuator defaults later.
    """
    activation_calls = []
    gain_writes = []
    articulation = SimpleNamespace(
        _sim_cfg=SimpleNamespace(use_newton_actuators=True),
        device="cpu",
        find_joints=lambda _: ([0], ["joint"]),
        write_joint_stiffness_to_sim_index=lambda **_: gain_writes.append("stiffness"),
        write_joint_damping_to_sim_index=lambda **_: gain_writes.append("damping"),
        _backend_manager=SimpleNamespace(
            backend=None, activate_newton_actuator_path=lambda: activation_calls.append(True)
        ),
    )

    control = NewtonActuatorControl(articulation)
    group_name = "explicit" if expected_native_groups else "implicit"
    native_groups = control.prepare_native_actuators(collection=None, actuator_cfgs={group_name: actuator_cfg})

    assert native_groups == expected_native_groups
    assert gain_writes == []
    if expected_native_groups:
        assert activation_calls == [True]
    else:
        assert not control.native_actuator_path_active
        assert not articulation._has_newton_actuators
        assert activation_calls == []


@pytest.mark.parametrize(
    ("actuator_cfg", "expected_mode", "expected_actuator_indices"),
    [
        (
            ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=10.0, damping=0.0),
            JointTargetMode.POSITION,
            [0, 1],
        ),
        (
            ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=2.0),
            JointTargetMode.VELOCITY,
            [-2, -3],
        ),
        (
            ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=10.0, damping=2.0),
            JointTargetMode.POSITION_VELOCITY,
            [0, -2, 1, -3],
        ),
        (
            ImplicitActuatorCfg(
                class_type=f"{__name__}:CustomDrive", joint_names_expr=[".*"], stiffness=10.0, damping=2.0
            ),
            JointTargetMode.POSITION_VELOCITY,
            [0, -2, 1, -3],
        ),
        (
            ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0),
            JointTargetMode.EFFORT,
            None,
        ),
        (
            IdealPDActuatorCfg(joint_names_expr=[".*"], stiffness=10.0, damping=2.0),
            JointTargetMode.EFFORT,
            None,
        ),
    ],
)
def test_actuator_cfg_sets_newton_target_mode_before_solver_init(
    monkeypatch, actuator_cfg, expected_mode, expected_actuator_indices
):
    """Resolve configured modes before finalization constructs MuJoCo actuators."""
    articulation_cfg = ArticulationCfg(
        prim_path="/World/Env_[^/]*/Robot",
        articulation_root_prim_path="",
        actuators={"joint": actuator_cfg},
    )
    builder = _make_target_mode_builder(
        monkeypatch, ["left_joint", "right_joint"], [JointTargetMode.NONE, JointTargetMode.NONE], [0.0, 0.0], [0.0, 0.0]
    )
    Articulation._configure_joint_target_modes(SimpleNamespace(cfg=articulation_cfg), None)
    model = builder.finalize(device="cpu")
    solver = SolverMuJoCo(model, use_mujoco_cpu=True)
    assert model.joint_target_mode.numpy().tolist() == [int(expected_mode), int(expected_mode)]
    assert (
        solver.mjc_actuator_to_newton_idx.numpy().tolist() if solver.mjc_actuator_to_newton_idx is not None else None
    ) == expected_actuator_indices


def test_actuator_cfg_matches_explicit_descendant_articulation_root(monkeypatch):
    """Match target modes against an explicitly configured descendant articulation root."""
    articulation_cfg = ArticulationCfg(
        prim_path="/World/Env_[^/]*/Robot",
        articulation_root_prim_path="/base",
        actuators={"joint": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=10.0, damping=0.0)},
    )
    builder = _make_target_mode_builder(monkeypatch, ["joint"], [JointTargetMode.NONE], [0.0], [0.0])
    builder.articulation_label = ["/World/Env_0/Robot/base"]
    Articulation._configure_joint_target_modes(SimpleNamespace(cfg=articulation_cfg), None)
    assert builder.joint_target_mode == [int(JointTargetMode.POSITION)]


def test_actuator_cfg_matches_clone_plan_root_expr(monkeypatch):
    """Match builder labels against the clone slot spelling clone-plan root resolution returns."""
    articulation_cfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        actuators={"joint": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=10.0, damping=0.0)},
    )
    monkeypatch.setattr(
        "isaaclab_newton.assets.articulation.articulation.resolve_matching_prims_from_source",
        lambda *_args, **_kwargs: [(None, "/World/envs/env_[^/]+/Robot/base")],
    )
    builder = _make_target_mode_builder(monkeypatch, ["joint"], [JointTargetMode.NONE], [0.0], [0.0])
    builder.articulation_label = ["/World/envs/env_0/Robot/base"]
    Articulation._configure_joint_target_modes(SimpleNamespace(cfg=articulation_cfg), None)
    assert builder.joint_target_mode == [int(JointTargetMode.POSITION)]


@pytest.mark.parametrize("joint_type", [JointType.FREE, JointType.FIXED])
def test_actuator_cfg_leaves_excluded_joint_types_imported(monkeypatch, joint_type):
    """Leave target modes for free and fixed joints unchanged."""
    articulation_cfg = ArticulationCfg(
        prim_path="/World/Env_[^/]*/Robot",
        articulation_root_prim_path="",
        actuators={"joint": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=10.0, damping=0.0)},
    )
    builder = _make_target_mode_builder(monkeypatch, ["joint"], [JointTargetMode.NONE], [0.0], [0.0])
    builder.joint_type[0] = joint_type
    Articulation._configure_joint_target_modes(SimpleNamespace(cfg=articulation_cfg), None)
    assert builder.joint_target_mode == [int(JointTargetMode.NONE)]


def test_actuator_cfg_uses_imported_gain_for_none_stiffness(monkeypatch):
    """Retain the imported stiffness when an implicit actuator config leaves it unset."""
    articulation_cfg = ArticulationCfg(
        prim_path="/World/Env_[^/]*/Robot",
        articulation_root_prim_path="",
        actuators={"joint": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=0.0)},
    )
    builder = _make_target_mode_builder(monkeypatch, ["joint"], [JointTargetMode.EFFORT], [10.0], [0.0])
    Articulation._configure_joint_target_modes(SimpleNamespace(cfg=articulation_cfg), None)
    assert builder.joint_target_mode == [int(JointTargetMode.POSITION)]


def test_actuator_cfg_leaves_unconfigured_newton_target_modes_imported(monkeypatch):
    """Leave target modes for DOFs outside an actuator group unchanged."""
    subset_cfg = ArticulationCfg(
        prim_path="/World/Env_[^/]*/Robot",
        articulation_root_prim_path="",
        actuators={
            "shoulder": ImplicitActuatorCfg(joint_names_expr=["left_shoulder"], stiffness=10.0, damping=0.0),
        },
    )
    builder = _make_target_mode_builder(
        monkeypatch,
        ["left_shoulder", "right_shoulder"],
        [JointTargetMode.NONE, JointTargetMode.VELOCITY],
        [0.0, 0.0],
        [0.0, 2.0],
    )
    Articulation._configure_joint_target_modes(SimpleNamespace(cfg=subset_cfg), None)
    assert builder.joint_target_mode == [int(JointTargetMode.POSITION), int(JointTargetMode.VELOCITY)]


@pytest.mark.parametrize(
    ("stiffness", "damping", "expected_modes"),
    [
        ({"left_joint": 10.0}, 0.0, [JointTargetMode.POSITION, JointTargetMode.EFFORT]),
        ({"left_joint": 10.0}, {"right_joint": 2.0}, [JointTargetMode.POSITION, JointTargetMode.VELOCITY]),
    ],
)
def test_actuator_cfg_aligns_partial_dictionary_gains_by_joint_name(monkeypatch, stiffness, damping, expected_modes):
    """Resolve sparse stiffness and damping dictionaries independently by joint name."""
    articulation_cfg = ArticulationCfg(
        prim_path="/World/Env_[^/]*/Robot",
        articulation_root_prim_path="",
        actuators={"joint": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=stiffness, damping=damping)},
    )
    builder = _make_target_mode_builder(
        monkeypatch, ["left_joint", "right_joint"], [JointTargetMode.NONE, JointTargetMode.NONE], [0.0, 0.0], [0.0, 0.0]
    )
    Articulation._configure_joint_target_modes(SimpleNamespace(cfg=articulation_cfg), None)
    assert builder.joint_target_mode == [int(mode) for mode in expected_modes]
