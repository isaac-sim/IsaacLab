# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for MDP action terms."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from isaaclab.controllers import DifferentialIKControllerCfg, OperationalSpaceControllerCfg
from isaaclab.controllers.rmp_flow import RmpFlowController
from isaaclab.controllers.rmp_flow_cfg import RmpFlowControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    AbsBinaryJointPositionActionCfg,
    BinaryJointPositionActionCfg,
    DifferentialInverseKinematicsActionCfg,
    JointEffortActionCfg,
    JointPositionActionCfg,
    JointPositionToLimitsActionCfg,
    JointVelocityActionCfg,
    OperationalSpaceControllerActionCfg,
    RelativeJointPositionActionCfg,
)
from isaaclab.envs.mdp.actions.binary_joint_actions import AbsBinaryJointPositionAction, BinaryJointPositionAction
from isaaclab.envs.mdp.actions.joint_actions import (
    JointEffortAction,
    JointPositionAction,
    JointVelocityAction,
    RelativeJointPositionAction,
)
from isaaclab.envs.mdp.actions.joint_actions_to_limits import JointPositionToLimitsAction
from isaaclab.envs.mdp.actions.rmpflow_actions_cfg import RMPFlowActionCfg
from isaaclab.envs.mdp.actions.rmpflow_task_space_actions import RMPFlowAction
from isaaclab.envs.mdp.actions.task_space_actions import (
    DifferentialInverseKinematicsAction,
    OperationalSpaceControllerAction,
)
from isaaclab.managers import ActionTerm, ActionTermCfg

pytestmark = pytest.mark.unit

NUM_ENVS = 2
JOINT_NAMES = [f"joint{i}" for i in range(7)]


class _JointIds:
    """Stand-in for the proxy returned by ``find_joints(..., as_proxy=True)``."""

    def __init__(self, count: int):
        self.warp = self.torch = torch.arange(count, dtype=torch.int32)

    def __len__(self) -> int:
        return len(self.warp)


def _make_env(joint_names: list[str] | None = None, num_envs: int = NUM_ENVS, decimation: int = 1) -> SimpleNamespace:
    """Create a minimal environment whose robot resolves every joint query to ``joint_names``."""
    if joint_names is None:
        joint_names = JOINT_NAMES

    def find_joints(_names, *, as_proxy: bool = False, **_kwargs):
        joint_ids = _JointIds(len(joint_names)) if as_proxy else list(range(len(joint_names)))
        return joint_ids, list(joint_names)

    robot = SimpleNamespace(
        num_joints=len(joint_names),
        find_joints=find_joints,
        find_bodies=lambda _name: ([len(joint_names)], ["tool"]),
        num_base_dofs=0,
        is_fixed_base=True,
    )
    sim = SimpleNamespace(get_physics_dt=lambda: 0.01)
    cfg = SimpleNamespace(decimation=decimation)
    return SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene={"robot": robot},
        sim=sim,
        cfg=cfg,
        _physics_handles_decimation=False,
        _physics_handles_actions=False,
    )


def _diff_ik_cfg(
    command_type: str, use_relative_mode: bool, clip: dict[str, tuple[float, float]] | None = None
) -> DifferentialInverseKinematicsActionCfg:
    return DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        body_name="tool",
        controller=DifferentialIKControllerCfg(
            command_type=command_type, use_relative_mode=use_relative_mode, ik_method="dls"
        ),
        clip=clip,
    )


def _rmpflow_cfg(use_relative_mode: bool, clip: dict[str, tuple[float, float]] | None = None) -> RMPFlowActionCfg:
    return RMPFlowActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        body_name="tool",
        controller=RmpFlowControllerCfg(),
        use_relative_mode=use_relative_mode,
        clip=clip,
    )


def _osc_cfg(
    target_types: tuple[str, ...], impedance_mode: str, clip: dict[str, tuple[float, float]] | None = None
) -> OperationalSpaceControllerActionCfg:
    return OperationalSpaceControllerActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        body_name="tool",
        controller_cfg=OperationalSpaceControllerCfg(
            target_types=target_types,
            impedance_mode=impedance_mode,
            motion_stiffness_limits_task=(0.0, 500.0),
            motion_damping_ratio_limits_task=(0.0, 2.0),
        ),
        clip=clip,
    )


@pytest.mark.parametrize(
    "action_cls, cfg_cls",
    [
        (BinaryJointPositionAction, BinaryJointPositionActionCfg),
        (AbsBinaryJointPositionAction, AbsBinaryJointPositionActionCfg),
    ],
)
def test_binary_joint_action_clips_each_processed_joint(action_cls, cfg_cls) -> None:
    """Per-joint clip ranges cover every processed joint, not just the 1-D binary input."""
    cfg = cfg_cls(
        asset_name="robot",
        joint_names=["finger_.*"],
        open_command_expr={"finger_left": 1.0, "finger_right": 2.0},
        close_command_expr={"finger_left": -1.0, "finger_right": -2.0},
        clip={"finger_left": (-0.5, 0.5), "finger_right": (-1.5, 1.5)},
    )
    action = action_cls(cfg, _make_env(["finger_left", "finger_right"]))

    action.process_actions(torch.ones((2, 1)))

    torch.testing.assert_close(action.processed_actions, torch.tensor([[0.5, 1.5], [0.5, 1.5]]))


@pytest.mark.parametrize(
    ("command_type", "use_relative_mode", "expected"),
    [
        ("position", False, ["pos_x", "pos_y", "pos_z"]),
        ("pose", False, ["pos_x", "pos_y", "pos_z", "quat_x", "quat_y", "quat_z", "quat_w"]),
    ],
)
def test_diff_ik_action_names(command_type: str, use_relative_mode: bool, expected: list[str]) -> None:
    """The action names follow the command layout and have one entry per action dimension."""
    action = DifferentialInverseKinematicsAction(_diff_ik_cfg(command_type, use_relative_mode), _make_env())
    assert action.action_names == expected
    assert len(action.action_names) == action.action_dim


@pytest.mark.parametrize(
    ("action_cls", "make_cfg"),
    [
        (DifferentialInverseKinematicsAction, lambda clip: _diff_ik_cfg("pose", True, clip=clip)),
        (RMPFlowAction, lambda clip: _rmpflow_cfg(True, clip=clip)),
    ],
    ids=["diff_ik", "rmpflow"],
)
def test_task_space_clip_matches_task_space_names(
    monkeypatch: pytest.MonkeyPatch,
    action_cls: type[ActionTerm],
    make_cfg: Callable[[dict[str, tuple[float, float]]], ActionTermCfg],
) -> None:
    """Clip keys select task-space components; unmatched components are left alone."""
    action = action_cls(make_cfg({"pos_.*": (-0.05, 0.05), "rot_z": (-0.1, 0.1)}), _make_env())
    assert action.action_names == ["pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z"]
    assert len(action.action_names) == action.action_dim
    ee_pos = torch.zeros(NUM_ENVS, 3)
    ee_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(NUM_ENVS, 1)
    monkeypatch.setattr(action, "_compute_frame_pose", lambda: (ee_pos, ee_quat))
    monkeypatch.setattr(RmpFlowController, "set_command", lambda self, command: None)

    raw = torch.tensor([[0.2, -0.2, 0.01, 0.5, -0.5, 0.5], [-0.01, 0.03, -0.3, -1.0, 1.0, -1.0]])
    expected = torch.tensor([[0.05, -0.05, 0.01, 0.5, -0.5, 0.1], [-0.01, 0.03, -0.05, -1.0, 1.0, -0.1]])

    action.process_actions(raw)

    torch.testing.assert_close(action.processed_actions, expected)


@pytest.mark.parametrize(
    ("action_cls", "make_cfg"),
    [
        (DifferentialInverseKinematicsAction, lambda clip: _diff_ik_cfg("pose", True, clip=clip)),
        (RMPFlowAction, lambda clip: _rmpflow_cfg(True, clip=clip)),
    ],
    ids=["diff_ik", "rmpflow"],
)
def test_task_space_clip_with_joint_names_raises(
    action_cls: type[ActionTerm], make_cfg: Callable[[dict[str, tuple[float, float]]], ActionTermCfg]
) -> None:
    """Joint-name keys do not describe task-space components and are rejected instead of mis-indexing."""
    with pytest.raises(ValueError, match="action names"):
        action_cls(make_cfg({"joint.*": (-1.0, 1.0)}), _make_env())


@pytest.mark.parametrize(
    ("action_cls", "make_cfg"),
    [
        (DifferentialInverseKinematicsAction, lambda clip: _diff_ik_cfg("pose", False, clip=clip)),
        (RMPFlowAction, lambda clip: _rmpflow_cfg(False, clip=clip)),
    ],
    ids=["diff_ik", "rmpflow"],
)
def test_task_space_clip_quaternion_raises(
    action_cls: type[ActionTerm], make_cfg: Callable[[dict[str, tuple[float, float]]], ActionTermCfg]
) -> None:
    """Clamping quaternion components does not give a valid orientation, so it is rejected."""
    with pytest.raises(ValueError, match="quaternion"):
        action_cls(make_cfg({"quat_.*": (-1.0, 1.0)}), _make_env())


def test_osc_action_names() -> None:
    """Target types contribute their components in order, followed by the impedance parameters."""
    action = OperationalSpaceControllerAction(_osc_cfg(("pose_rel", "wrench_abs"), "variable"), _make_env())
    expected = (
        ["pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z"]
        + ["force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z"]
        + [f"stiffness_{axis}" for axis in ("x", "y", "z", "rx", "ry", "rz")]
        + [f"damping_ratio_{axis}" for axis in ("x", "y", "z", "rx", "ry", "rz")]
    )
    assert action.action_names == expected
    assert len(action.action_names) == action.action_dim


def test_osc_action_names_prefixed_when_ambiguous() -> None:
    """With both pose targets, the pose names are prefixed with their target type; the impedance names are not."""
    action = OperationalSpaceControllerAction(_osc_cfg(("pose_abs", "pose_rel"), "variable"), _make_env())
    axes = ("x", "y", "z", "rx", "ry", "rz")
    assert action.action_names[:3] == ["pose_abs_pos_x", "pose_abs_pos_y", "pose_abs_pos_z"]
    assert action.action_names[7:10] == ["pose_rel_pos_x", "pose_rel_pos_y", "pose_rel_pos_z"]
    assert action.action_names[13:19] == [f"stiffness_{axis}" for axis in axes]
    assert action.action_names[19:25] == [f"damping_ratio_{axis}" for axis in axes]
    assert len(set(action.action_names)) == action.action_dim


def test_osc_clip_prefixed_quaternion_raises() -> None:
    """The quaternion components are rejected under their block prefix as well."""
    cfg = _osc_cfg(("pose_abs", "pose_rel"), "fixed", clip={"pose_abs_quat_.*": (-0.1, 0.1)})
    with pytest.raises(ValueError, match="quaternion"):
        OperationalSpaceControllerAction(cfg, _make_env())


@pytest.mark.parametrize(
    ("clip", "expected_z", "expected_stiffness"),
    [
        ({"pos_z": (-0.01, 0.01), "stiffness_.*": (0.0, 100.0)}, [0.01, -0.01], [100.0, 0.0]),
        ({}, [1.0, -1.0], [500.0, 0.0]),
    ],
)
def test_osc_clip_applies_to_processed_actions(
    clip: dict[str, tuple[float, float]], expected_z: list[float], expected_stiffness: list[float]
) -> None:
    """Scaled actions are clipped before the controller limits on the gains are applied."""
    cfg = _osc_cfg(("pose_rel",), "variable_kp", clip=clip)
    cfg.position_scale = 2.0
    cfg.stiffness_scale = 0.5
    action = OperationalSpaceControllerAction(cfg, _make_env())

    raw = torch.zeros(NUM_ENVS, action.action_dim)
    raw[:, :2] = torch.tensor([[0.02, -0.03], [-0.04, 0.05]])
    raw[0, 2] = 0.5  # pos_z above the clip range
    raw[1, 2] = -0.5
    raw[0, 6:12] = 2000.0  # scaled stiffness above both the clip range and the controller limit
    raw[1, 6:12] = -10.0  # scaled stiffness below the controller limit

    action._preprocess_actions(raw)

    processed = action.processed_actions
    torch.testing.assert_close(processed[:, 2], torch.tensor(expected_z))
    torch.testing.assert_close(processed[:, 6:12], torch.tensor(expected_stiffness)[:, None].expand(-1, 6))
    # Unclipped components retain their scaled values.
    torch.testing.assert_close(processed[:, :2], torch.tensor([[0.04, -0.06], [-0.08, 0.1]]))


def test_osc_controller_limits_bound_clip() -> None:
    """A clip range outside the controller limits cannot move the gains past them."""
    cfg = _osc_cfg(("pose_rel",), "variable_kp", clip={"stiffness_.*": (600.0, 1000.0)})
    action = OperationalSpaceControllerAction(cfg, _make_env())
    raw = torch.zeros(NUM_ENVS, action.action_dim)
    raw[0, 6:12] = 2000.0  # clipped to 1000, then limited to 500
    raw[1, 6:12] = 0.0  # raised to 600 by the clip, then limited to 500

    action._preprocess_actions(raw)

    torch.testing.assert_close(action.processed_actions[:, 6:12], torch.full((NUM_ENVS, 6), 500.0))


@pytest.mark.parametrize(
    "action_cls, cfg",
    [
        (
            BinaryJointPositionAction,
            BinaryJointPositionActionCfg(open_command_expr={".*": 1.0}, close_command_expr={".*": -1.0}),
        ),
        (JointEffortAction, JointEffortActionCfg(scale=2.0, clip={".*": (-1.0, 1.0)})),
        (JointPositionToLimitsAction, JointPositionToLimitsActionCfg(scale=2.0, rescale_to_limits=False)),
        (JointPositionAction, JointPositionActionCfg(scale=2.0, use_default_offset=False, chunk_length=1)),
        (JointPositionAction, JointPositionActionCfg(scale=2.0, use_default_offset=False, chunk_length=4)),
        (JointEffortAction, JointEffortActionCfg(scale=2.0, chunk_length=4)),
    ],
)
def test_recordable_joint_actions_process_into_the_same_buffer(action_cls, cfg) -> None:
    """A step that records ``apply_actions`` reads the processed buffer, so processing writes it in place."""
    cfg.asset_name, cfg.joint_names = "robot", [".*"]
    action = action_cls(cfg, _make_env(["a", "b"], decimation=4))
    processed = action.processed_actions

    action.process_actions(torch.full((2, action.action_dim), -0.25))

    assert action.processed_actions is processed
    assert torch.all(processed < 0.0)


# The joint action terms that chunks apply to, their configurations and the setter of their command.
_KINDS = {
    "position": (JointPositionAction, JointPositionActionCfg, "set_joint_position_target_index"),
    "velocity": (JointVelocityAction, JointVelocityActionCfg, "set_joint_velocity_target_index"),
    "effort": (JointEffortAction, JointEffortActionCfg, "set_joint_effort_target_index"),
}


def _joint_action(
    kind: str,
    chunk_length: int,
    interpolate: bool = False,
    device: str = "cpu",
    cfg_options: dict | None = None,
    **env_attrs,
) -> tuple[ActionTerm, list]:
    """A joint action over four physics steps on joints at 1.0, and the list of applied commands."""
    action_cls, cfg_cls, setter = _KINDS[kind]
    env = _make_env(["a", "b"], decimation=4)
    env.device = device
    env.__dict__.update(env_attrs)
    robot = env.scene["robot"]
    applied = []
    robot.data = SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.full((NUM_ENVS, 2), 1.0, device=device)))
    setattr(robot, setter, lambda *, target, joint_ids: applied.append(target.clone()))
    options = {"interpolate": interpolate} if kind == "position" else {}
    if kind != "effort":
        options["use_default_offset"] = False
    cfg = cfg_cls(asset_name="robot", joint_names=[".*"], chunk_length=chunk_length, **options, **(cfg_options or {}))
    return action_cls(cfg, env), applied


# Per mode: the action kind, chunk_length, interpolate, and each action with the first joint's command on the four
# physics steps.
_CHUNK = [([2.0, 2.0, 4.0, 4.0], [2.0, 2.0, 4.0, 4.0]), ([5.0, 5.0, 7.0, 7.0], [5.0, 5.0, 7.0, 7.0])]
_STEPS = {
    # The default holds one command for the environment step, as before chunks.
    "held": ("position", 1, False, [([2.0, 2.0], [2.0] * 4), ([4.0, 4.0], [4.0] * 4)]),
    "chunk": ("position", 2, False, _CHUNK),
    # From the joints at 1.0, then from the last target 3.0 rather than the joints, which a physics step may lag; the
    # third action follows a reset of the second environment only, so only it starts from the joints again.
    "interpolate": (
        "position",
        2,
        True,
        [
            ([3.0, 3.0], [2.0, 2.0, 3.0, 3.0]),
            ([5.0, 5.0], [4.0, 4.0, 5.0, 5.0]),
            ([3.0, 3.0], [[4.0, 4.0, 3.0, 3.0], [2.0, 2.0, 3.0, 3.0]]),
        ],
    ),
    # Velocity and effort commands chunk the same way.
    "velocity chunk": ("velocity", 2, False, _CHUNK),
    "effort chunk": ("effort", 2, False, _CHUNK),
}


@pytest.mark.parametrize("mode", _STEPS)
def test_joint_actions_apply_their_commands_in_order_over_the_physics_steps(mode: str) -> None:
    """Each of a chunk's commands holds for ``decimation / chunk_length`` physics steps; the next action restarts it."""
    kind, chunk_length, interpolate, steps = _STEPS[mode]
    action, applied = _joint_action(kind, chunk_length, interpolate)
    assert action.action_dim == len(steps[0][0])
    for i, (actions, expected) in enumerate(steps):
        if i == 2:
            action.reset([1])
        applied.clear()
        action.process_actions(torch.tensor([actions] * NUM_ENVS))
        for _ in range(4):
            action.apply_actions()
        # the first joint's command per environment; one list holds for every environment
        torch.testing.assert_close(torch.stack(applied)[:, :, 0].T, torch.tensor(expected).expand(NUM_ENVS, -1))
    # Flat like every term's processed actions, so recorders can concatenate the terms.
    assert action.processed_actions.shape == (NUM_ENVS, chunk_length * 2)


def test_joint_chunk_scales_and_clips_each_command() -> None:
    """Per-joint scale and clip apply to every command of a chunk."""
    cfg_options = {"scale": {"a": 2.0, "b": 3.0}, "clip": {".*": (-1.0, 1.5)}}
    action, applied = _joint_action("position", 2, cfg_options=cfg_options)
    action.process_actions(torch.tensor([[0.25, 0.25, 1.0, 1.0]] * NUM_ENVS))
    for _ in range(4):
        action.apply_actions()
    torch.testing.assert_close(
        torch.stack(applied)[:, 0, :], torch.tensor([[0.5, 0.75], [0.5, 0.75], [1.5, 1.5], [1.5, 1.5]])
    )


def test_joint_actions_reject_chunks_they_cannot_apply() -> None:
    """A chunk must divide the physics steps, and its commands need a backend that runs the actions between them."""
    action, _ = _joint_action("position", chunk_length=2)
    for chunk_length in (0, -2, 3, 2.0):
        with pytest.raises(ValueError, match="positive divisor"):
            JointPositionAction(action.cfg.replace(chunk_length=chunk_length), action._env)
    # Interpolation reaches its target in chunk_length increments, so one increment is no interpolation.
    with pytest.raises(ValueError, match="needs a chunk_length"):
        JointPositionAction(action.cfg.replace(interpolate=True, chunk_length=1), action._env)
    action, _ = _joint_action("effort", 2, _physics_handles_decimation=True, _physics_handles_actions=False)
    with pytest.raises(RuntimeError, match="first command"):
        action.apply_actions()
    # A relative action adds itself to the joint positions on every physics step, so it has no chunk of targets.
    relative = RelativeJointPositionActionCfg(asset_name="robot", joint_names=[".*"], chunk_length=2)
    with pytest.raises(ValueError, match="chunk_length must be 1"):
        RelativeJointPositionAction(relative, action._env)


def test_action_chunks_guide_example_builds() -> None:
    """The terms of the "Applying action chunks" guide take 16 commands per joint over 64 physics steps."""
    env = _make_env(["a", "b"], decimation=16 * 4)
    arm = JointPositionActionCfg(asset_name="robot", joint_names=[".*"], chunk_length=16)
    feedforward = JointEffortActionCfg(asset_name="robot", joint_names=[".*"], chunk_length=16)
    env.scene["robot"].data = SimpleNamespace(default_joint_pos=SimpleNamespace(torch=torch.zeros(NUM_ENVS, 2)))
    for cfg in (arm, feedforward):
        term = cfg.class_type(cfg, env)
        assert term.action_dim == 16 * 2
        assert term.IO_descriptor.commands_per_joint == 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_joint_position_chunk_advances_when_replayed_from_a_cuda_graph() -> None:
    """A backend records ``apply_actions`` once and replays it on every physics step."""
    action, applied = _joint_action("position", chunk_length=2, device="cuda")
    action.process_actions(torch.zeros(NUM_ENVS, 4, device="cuda"))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        action.apply_actions()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        action.apply_actions()
    target = applied[-1]
    for actions, expected in _CHUNK:
        action.process_actions(torch.tensor([actions] * NUM_ENVS, device="cuda"))
        seen = []
        for _ in range(4):
            graph.replay()
            seen.append(target[0, 0].item())
        assert seen == expected


def test_subclass_overriding_action_methods_does_not_inherit_its_flags() -> None:
    """A subclass with its own ``process_actions`` or ``apply_actions`` is not recorded, nor applies chunks, unless it
    says so."""

    class Processes(JointEffortAction):
        def process_actions(self, actions):
            self._processed_actions = actions.clamp(-1.0, 1.0)

    class Declares(Processes):
        is_graphable = True

        def process_actions(self, actions):
            super().process_actions(actions)

    class Inherits(JointEffortAction):
        pass

    assert not Processes.is_graphable
    assert Declares.is_graphable
    assert Inherits.is_graphable
    assert not Processes.supports_chunks
    assert not Declares.supports_chunks
    assert Inherits.supports_chunks


@pytest.mark.parametrize("chunk_length", [1, 2])
@pytest.mark.parametrize(
    ("cfg_type", "default_name", "sign"),
    [(JointPositionActionCfg, "default_joint_pos", 1.0), (JointVelocityActionCfg, "default_joint_vel", -1.0)],
)
def test_reset_refreshes_default_offset(cfg_type, default_name, sign, chunk_length):
    """Reset reads current asset defaults for selected environments; explicit offsets stay fixed."""
    env = _make_env(["a", "b"], decimation=chunk_length)
    env.scene["robot"].num_joints = 3
    defaults = torch.empty(2, 3)
    env.scene["robot"].data = SimpleNamespace(**{default_name: SimpleNamespace(torch=defaults)})
    for use_default in (True, False):
        defaults.fill_(-1.0)
        cfg = cfg_type(
            asset_name="robot",
            joint_names=["a", "b"],
            offset=-1.0,
            use_default_offset=use_default,
            chunk_length=chunk_length,
        )
        action = cfg.class_type(cfg, env)
        defaults.copy_(sign * torch.arange(6.0).reshape(2, 3))
        expected = torch.full((2, 2), -1.0)
        for rows in (torch.tensor([1]), (0, 1), None):
            action.reset(rows)
            if use_default:
                selected = slice(None) if rows is None else torch.as_tensor(rows)
                expected[selected] = defaults[selected, :2]
            action.process_actions(torch.zeros(2, 2 * chunk_length))
            # every command of a chunk carries the offset
            torch.testing.assert_close(action.processed_actions, expected.repeat(1, chunk_length))
