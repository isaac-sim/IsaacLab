# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for building and running MDP2 tasks on an analytic point-mass scene."""

import dataclasses
import math
import threading
import time
from collections.abc import Collection
from types import SimpleNamespace

import pytest
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import MISSING
from isaaclab_experimental.mdp2.fusion import Fusion

from isaaclab.utils import configclass
from isaaclab.utils.warp import ProxyArray

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
# Captured runs replay CUDA graphs; on the CPU, CapturedMDP runs eagerly, which the eager rows already cover.
CAPTURES = (False, True) if torch.cuda.is_available() else (False,)

robot = mdp2.Entity("robot")


class PointMassScene:
    """Scene for the tests: one ``"robot"``, or other entities, whose joints are unit point masses driven by their
    effort targets."""

    def __init__(
        self,
        num_worlds: int,
        joint_names: tuple[str, ...] = ("x",),
        dt: float = 0.01,
        decimation: int = 2,
        device: str = "cpu",
        entities: tuple[str, ...] = ("robot",),
    ):
        fields = dict.fromkeys(
            ("joint_pos", "joint_vel", "joint_effort_target"), mdp2.FieldSchema(("joints",), writable=True)
        )
        # Derived by the simulation, as joint accelerations are: read-only. The tip is computed from the joints, as body
        # poses are, so reading it after joint writes needs a commit.
        fields["joint_acc"] = mdp2.FieldSchema(("joints",))
        fields["tip"] = mdp2.FieldSchema(("joints",), derived_from=("joint_pos",))

        self.schema = mdp2.SceneSchema(
            num_worlds=num_worlds,
            step_dt=dt * decimation,
            entities={entity: mdp2.EntitySchema(names={"joints": joint_names}, fields=fields) for entity in entities},
        )
        self.dt = dt
        self.decimation = decimation

        shape = (num_worlds, len(joint_names))
        self._data = {
            entity: {name: ProxyArray(wp.zeros(shape, dtype=wp.float32, device=device)) for name in fields}
            for entity in entities
        }

    def data(self, entity: str, field: str) -> ProxyArray:
        return self._data[entity][field]

    def entity(self, name: str) -> "PointMassScene":
        """The scene object of an entity: the scene itself, whose data it reads."""
        return self

    def commit(self, mask: wp.array, fields: Collection[mdp2.FieldSelector]) -> None:
        """Nothing to commit: the fields are the simulation state."""

    def step(self) -> None:
        """Advance one control step: ``decimation`` substeps of semi-implicit Euler."""
        robot = {name: value.torch for name, value in self._data["robot"].items()}
        for _ in range(self.decimation):
            robot["joint_vel"].add_(robot["joint_effort_target"], alpha=self.dt)
            robot["joint_pos"].add_(robot["joint_vel"], alpha=self.dt)

    def reset(self, mask: torch.Tensor) -> None:
        """Zero every field of the worlds selected by a boolean mask."""
        for value in self._data["robot"].values():
            value.torch.masked_fill_(mask[:, None], 0.0)


@wp.func
def joint_pos_warp(world: int, joint: int, joint_pos: wp.array2d(dtype=float)) -> float:
    return joint_pos[world, joint]


joint_pos = mdp2.Term(torch=lambda joint_pos: joint_pos, warp=joint_pos_warp, shape=("worlds", "joints"))


@wp.func
def joint_vel_warp(world: int, joint: int, joint_vel: wp.array2d(dtype=float)) -> float:
    return joint_vel[world, joint]


joint_vel = mdp2.Term(torch=lambda joint_vel: joint_vel, warp=joint_vel_warp, shape=("worlds", "joints"))


@wp.func
def joint_pos_subset_warp(
    world: int, joint: int, joint_pos: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32)
) -> float:
    return joint_pos[world, joint_ids[joint]]


joint_pos_subset = mdp2.Term(
    torch=lambda joint_pos, joint_ids: joint_pos[:, joint_ids],
    warp=joint_pos_subset_warp,
    shape=("worlds", "joint_ids"),
)


@wp.func
def is_alive_warp(world: int, joint_pos: wp.array2d(dtype=float)) -> float:
    return 1.0


is_alive = mdp2.Term(torch=lambda joint_pos: torch.ones_like(joint_pos[:, 0]), warp=is_alive_warp)


@wp.func
def joint_pos_l2_warp(world: int, joint_pos: wp.array2d(dtype=float)) -> float:
    total = float(0.0)
    for j in range(joint_pos.shape[1]):
        total += joint_pos[world, j] * joint_pos[world, j]
    return total


joint_pos_l2 = mdp2.Term(torch=lambda joint_pos: joint_pos.square().sum(dim=-1), warp=joint_pos_l2_warp)


@wp.func
def joint_pos_out_of_manual_limit_warp(world: int, joint_pos: wp.array2d(dtype=float), limit: float) -> bool:
    outside = bool(False)
    for j in range(joint_pos.shape[1]):
        outside = outside or wp.abs(joint_pos[world, j]) > limit
    return outside


joint_pos_out_of_manual_limit = mdp2.Term(
    torch=lambda joint_pos, *, limit: (joint_pos.abs() > limit).any(dim=-1), warp=joint_pos_out_of_manual_limit_warp
)


@wp.func
def last_action_warp(world: int, action: int, actions: wp.array2d(dtype=float)) -> float:
    return actions[world, action]


last_action = mdp2.Term(torch=lambda actions: actions, warp=last_action_warp, shape=("worlds", "actions"))


@wp.func
def episode_length_warp(world: int, episode_length: wp.array(dtype=wp.int32)) -> float:
    return float(episode_length[world])


episode_length = mdp2.Term(torch=lambda episode_length: episode_length.float(), warp=episode_length_warp)


@wp.func
def generated_commands_warp(world: int, command: wp.array(dtype=float)) -> float:
    return command[world]


generated_commands = mdp2.Term(torch=lambda command: command, warp=generated_commands_warp)

mdp_observations = {
    "last_action": mdp2.Observation(last_action, inputs={"actions": mdp2.last_action}),
    "episode_length": mdp2.Observation(episode_length, inputs={"episode_length": mdp2.episode_length}),
    "joint_pos_subset": mdp2.Observation(
        joint_pos_subset, inputs={"joint_pos": robot.joint_pos, "joint_ids": robot.joints("[xz]")}
    ),
}
"""Observations of the MDP's own fields and of the joints named x and z."""


@wp.func
def delta_warp(world: int, joint: int, value: wp.array2d(dtype=float), last_value: wp.array2d(dtype=float)) -> float:
    return value[world, joint] - last_value[world, joint]


@wp.func
def delta_update_warp(world: int, value: wp.array2d(dtype=float), last_value: wp.array2d(dtype=float)):
    for j in range(value.shape[1]):
        last_value[world, j] = value[world, j]


@wp.kernel
def _copy_masked_kernel(
    mask: wp.array(dtype=bool), value: wp.array2d(dtype=float), last_value: wp.array2d(dtype=float)
):
    world, j = wp.tid()
    if mask[world]:
        last_value[world, j] = value[world, j]


def delta_reset_warp(mask, value, last_value):
    wp.launch(_copy_masked_kernel, dim=value.shape, inputs=[mask, value], outputs=[last_value], device=value.device)


delta = mdp2.Term(
    torch=mdp2.Implementation(
        compute=lambda value, last_value: value - last_value,
        update=lambda value, last_value: last_value.copy_(value),
        reset=lambda mask, value, last_value: last_value.copy_(torch.where(mask[:, None], value, last_value)),
    ),
    warp=mdp2.Implementation(compute=delta_warp, update=delta_update_warp, reset=delta_reset_warp),
    shape=("worlds", "joints"),
    state={"last_value": mdp2.State(("worlds", "joints"))},
)
"""Change of a field since the last step, zero after a reset."""


@wp.func
def joint_vel_delta_warp(
    world: int, joint_vel: wp.array2d(dtype=float), last_joint_vel: wp.array(dtype=float)
) -> float:
    return joint_vel[world, 0] - last_joint_vel[world]


@wp.func
def joint_vel_delta_update_warp(world: int, joint_vel: wp.array2d(dtype=float), last_joint_vel: wp.array(dtype=float)):
    last_joint_vel[world] = joint_vel[world, 0]


joint_vel_delta = mdp2.Term(
    torch=mdp2.Implementation(
        compute=lambda joint_vel, last_joint_vel: joint_vel[:, 0] - last_joint_vel,
        update=lambda joint_vel, last_joint_vel: last_joint_vel.copy_(joint_vel[:, 0]),
    ),
    warp=mdp2.Implementation(compute=joint_vel_delta_warp, update=joint_vel_delta_update_warp),
    state={"last_joint_vel": mdp2.State()},
)
"""Change of the first joint's velocity since the last step. Its state restarts at zero."""


@wp.func
def uniform_command_warp(world: int, command: wp.array(dtype=float), rng: wp.int32):
    command[world] = wp.randf(wp.rand_init(rng, 0), -1.0, 1.0)


def uniform_command_torch(mask, command, rng):
    command.copy_(torch.where(mask, mdp2.uniform(rng, -1.0, 1.0), command))


uniform_command = mdp2.Term(torch=uniform_command_torch, warp=uniform_command_warp, random=True)


@wp.func
def copy_command_warp(world: int, command: wp.array(dtype=float), source: wp.array(dtype=float)):
    command[world] = source[world]


copy_command = mdp2.Term(
    torch=lambda mask, command, source: command.copy_(torch.where(mask, source, command)), warp=copy_command_warp
)


@wp.kernel
def _add_uniform_noise_kernel(
    joint_pos: wp.array2d(dtype=float), rng: wp.array(dtype=wp.int32), out: wp.array2d(dtype=float)
):
    world, j = wp.tid()
    out[world, j] = joint_pos[world, j] + wp.randf(wp.rand_init(rng[world], j), -0.1, 0.1)


def noisy_joint_pos_warp(out, joint_pos, rng):
    wp.launch(_add_uniform_noise_kernel, dim=out.shape, inputs=[joint_pos, rng], outputs=[out], device=out.device)


noisy_joint_pos = mdp2.Term(
    torch=lambda joint_pos, rng: joint_pos + mdp2.uniform(rng, -0.1, 0.1, joint_pos.shape[1:]),
    warp=noisy_joint_pos_warp,
    shape=("worlds", "joints"),
    random=True,
)


@wp.func
def push_by_adding_velocity_warp(world: int, joint_vel: wp.array2d(dtype=float)):
    for j in range(joint_vel.shape[1]):
        joint_vel[world, j] += 1.0


push_by_adding_velocity = mdp2.Term(
    torch=lambda mask, joint_vel: joint_vel.add_(mask[:, None].float()), warp=push_by_adding_velocity_warp
)
"""Add one to the joint velocities of the masked worlds."""


@wp.func
def scale_joint_vel_warp(world: int, joint_vel: wp.array2d(dtype=float), factor: float):
    for j in range(joint_vel.shape[1]):
        joint_vel[world, j] *= factor


scale_joint_vel = mdp2.Term(
    torch=lambda mask, joint_vel, *, factor: joint_vel.mul_(torch.where(mask[:, None], factor, 1.0)),
    warp=scale_joint_vel_warp,
)


@wp.kernel
def _reset_joints_by_offset_kernel(
    mask: wp.array(dtype=bool), rng: wp.array(dtype=wp.int32), joint_pos: wp.array2d(dtype=float)
):
    world, j = wp.tid()
    if mask[world]:
        joint_pos[world, j] += wp.randf(wp.rand_init(rng[world], j), -0.5, 0.5)


def reset_joints_by_offset_warp(mask, joint_pos, rng):
    wp.launch(
        _reset_joints_by_offset_kernel,
        dim=joint_pos.shape,
        inputs=[mask, rng],
        outputs=[joint_pos],
        device=joint_pos.device,
    )


def _reset_joints_by_offset_torch(mask, joint_pos, rng):
    joint_pos.add_(mask[:, None] * mdp2.uniform(rng, -0.5, 0.5, joint_pos.shape[1:]))


reset_joints_by_offset = mdp2.Term(torch=_reset_joints_by_offset_torch, warp=reset_joints_by_offset_warp, random=True)
"""Offset the joint positions of the masked worlds by uniform samples."""

push_robot = mdp2.Event(
    push_by_adding_velocity,
    outputs={"joint_vel": robot.joint_vel},
    mode=mdp2.EventMode.INTERVAL,
    interval_range_s=(0.04, 0.04),
)


def host_joint_pos_l2_fn(joint_pos):
    # Reading a value on the host fails inside a CUDA graph, which hooks that are not capturable never run in.
    if joint_pos.isfinite().all().item():
        return joint_pos.square().sum(dim=-1)
    return torch.zeros_like(joint_pos[:, 0])


def host_reset_joints_by_offset_fn(mask, joint_pos, rng):
    joint_pos.add_(mask[:, None] * mdp2.uniform(rng, -0.5, 0.5, joint_pos.shape[1:]))


host_joint_pos_l2 = mdp2.Term(torch=host_joint_pos_l2_fn, capturable=False)
host_reset_joints_by_offset = mdp2.Term(torch=host_reset_joints_by_offset_fn, random=True, capturable=False)
"""Versions of joint_pos_l2 and reset_joints_by_offset that run on the host, between CUDA graphs."""


def make_task(
    scene: PointMassScene,
    backend: str = "torch",
    episode_length_s: float = 1.0,
    random: bool = False,
    host: bool = False,
    torch_hooks: bool = False,
) -> tuple[mdp2.MDP, mdp2.MDPState]:
    """Finalize the task of :func:`make_builder`, with final observations, and create its state."""
    builder = make_builder(scene.schema, episode_length_s, random, host, torch_hooks=torch_hooks)
    mdp = builder.finalize(device=DEVICE, backend=backend, final_observations=True)
    return mdp, mdp.state(scene)


def make_builder(
    schema: mdp2.SceneSchema,
    episode_length_s: float = 1.0,
    random: bool = False,
    host: bool = False,
    joint_pos_weight: float = -10.0,
    torch_hooks: bool = False,
) -> mdp2.MDPBuilder:
    """Return a point-mass task. With ``random``, it also has a command, noisy observations, and events.

    With ``host``, the joint position penalty and the reset event run on the host, between CUDA graphs. With
    ``torch_hooks``, terms with
    state, random draws, or masks have Torch hooks only, which a Warp MDP runs between its kernels.
    """

    def torch_only(term: mdp2.Term) -> mdp2.Term:
        return dataclasses.replace(term, warp=None) if torch_hooks else term

    task = mdp2.TaskCfg(
        actions={"joint_effort": mdp2.DirectAction(robot.joint_effort_target, scale=2.0)},
        observations={
            "policy": {
                "joint_pos": mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos}),
                "joint_vel": mdp2.Observation(joint_vel, inputs={"joint_vel": robot.joint_vel}),
                "joint_pos_delta": mdp2.Observation(torch_only(delta), inputs={"value": robot.joint_pos}),
                "joint_vel_delta": mdp2.Observation(delta, inputs={"value": robot.joint_vel}),
            }
        },
        rewards={
            "alive": mdp2.Reward(is_alive, inputs={"joint_pos": robot.joint_pos}),
            "joint_pos_l2": mdp2.Reward(
                host_joint_pos_l2 if host else joint_pos_l2,
                inputs={"joint_pos": robot.joint_pos},
                weight=joint_pos_weight,
            ),
            "disabled": None,
        },
        terminations={
            "time_out": mdp2.TimeLimit(episode_length_s=episode_length_s),
            "out_of_bounds": mdp2.Termination(
                joint_pos_out_of_manual_limit,
                inputs={"joint_pos": robot.joint_pos},
                params={"limit": 0.5 if random else 1e-3},
            ),
        },
    )
    builder = mdp2.MDPBuilder(schema)
    builder.add_task(task)
    if not random:
        return builder

    builder.add_command("target", mdp2.Command(torch_only(uniform_command), resampling_time_range=(0.02, 0.06)))
    builder.add_reward("target", mdp2.Reward(generated_commands, inputs={"command": mdp2.commands.target}))

    # Its state must advance before the push event writes the velocity.
    builder.add_reward(
        "joint_vel_delta", mdp2.Reward(torch_only(joint_vel_delta), inputs={"joint_vel": robot.joint_vel})
    )

    for name in ("joint_pos", "joint_pos_again"):
        observation = mdp2.Observation(torch_only(noisy_joint_pos), inputs={"joint_pos": robot.joint_pos})
        builder.add_observation("noisy", name, observation)
    modified_joint_vel = mdp2.Observation(
        joint_vel,
        inputs={"joint_vel": robot.joint_vel},
        noise=mdp2.UniformNoise(-0.05, 0.05),
        clip=(-1.5, 1.5),
        scale=0.5,
    )
    builder.add_observation("noisy", "joint_vel", modified_joint_vel)
    noisy_history = mdp2.Observation(
        noisy_joint_pos,
        inputs={"joint_pos": robot.joint_pos},
        noise=mdp2.UniformNoise(-0.01, 0.01),
        history_length=3,
    )
    builder.add_observation("noisy", "joint_pos_history", noisy_history)

    target = mdp2.Observation(generated_commands, inputs={"command": mdp2.commands.target})
    builder.add_observation("policy", "target", target)
    for name, observation in mdp_observations.items():
        builder.add_observation("policy", name, observation)

    reset_term = host_reset_joints_by_offset if host else torch_only(reset_joints_by_offset)
    builder.add_event("push_robot", push_robot)
    builder.add_event("reset_robot_joints", mdp2.Event(reset_term, outputs={"joint_pos": robot.joint_pos}))
    return builder


def env_step(mdp, state, scene, actions, transition) -> None:
    """Step in the phase order of ``MDP2RLEnv.step``, with the analytic scene standing in for the simulation."""
    mdp2.apply_actions(mdp, state, ProxyArray(wp.from_torch(actions)))
    scene.step()
    mdp2.evaluate(mdp, state, transition)
    scene.reset(transition.done.torch)
    mdp2.reset(mdp, state, transition.done)
    mdp2.observe(mdp, state, transition.observations, transition.done)


def env_reset(mdp, state, scene, observations, mask):
    """Reset in the phase order of ``MDP2RLEnv.reset``."""
    scene.reset(mask)
    mdp2.reset(mdp, state, ProxyArray(wp.from_torch(mask)))
    mdp2.observe(mdp, state, observations, ProxyArray(wp.from_torch(mask)))


def test_finalize_reports_all_errors():
    """Finalizing reports every invalid use at once, each prefixed with its name."""
    builder = mdp2.MDPBuilder(PointMassScene(num_worlds=1).schema)
    builder.add_reward("unknown_entity", mdp2.Reward(is_alive, inputs={"joint_pos": mdp2.Entity("table").joint_pos}))
    builder.add_reward("unknown_field", mdp2.Reward(is_alive, inputs={"joint_pos": robot.joint_angle}))
    builder.add_reward("unknown_command", mdp2.Reward(generated_commands, inputs={"command": mdp2.commands.typo}))
    builder.add_reward("unmatched_subset", mdp2.Reward(is_alive, inputs={"joint_pos": robot.joints("x", "elbow")}))
    for name in ("joint_effort", "second_writer"):
        builder.add_action(name, mdp2.DirectAction(robot.joint_effort_target))
    builder.add_action("unmatched_scale", mdp2.DirectAction(robot.joint_pos, scale={"elbow": 2.0}))
    builder.add_reward("array_type", mdp2.Reward(generated_commands, inputs={"command": robot.joint_pos}))
    builder.add_termination("return_type", mdp2.Termination(is_alive, inputs={"joint_pos": robot.joint_pos}))
    builder.add_reward("no_warp", mdp2.Reward(mdp2.Term(), inputs={"joint_pos": robot.joint_pos}))
    name_clash = mdp2.Observation(delta, inputs={"value": robot.joint_pos, "last_value": robot.joint_pos})
    builder.add_observation("policy", "name_clash", name_clash)
    no_interval = mdp2.Event(
        push_by_adding_velocity, outputs={"joint_vel": robot.joint_vel}, mode=mdp2.EventMode.INTERVAL
    )
    builder.add_event("no_interval", no_interval)
    builder.add_reward("func_arguments", mdp2.Reward(joint_pos_l2, inputs={"pos": robot.joint_pos}))
    builder.add_event("function_arguments", mdp2.Event(reset_joints_by_offset, outputs={"pos": robot.joint_pos}))
    # A misspelled param of a term with a default would otherwise leave the default in place.
    with_default = dataclasses.replace(joint_pos_out_of_manual_limit, params={"limit": 0.5})
    misspelled = mdp2.Termination(with_default, inputs={"joint_pos": robot.joint_pos}, params={"limits": 1.0})
    builder.add_termination("param_name", misspelled)
    builder.add_event("read_only", mdp2.Event(push_by_adding_velocity, outputs={"joint_vel": robot.joint_acc}))
    builder.add_reward("scale", mdp2.Reward(is_alive, inputs={"joint_pos": robot.joint_pos}, scale=robot.joint_pos))

    with pytest.raises(ValueError) as error:
        builder.finalize(backend="warp")

    message = str(error.value)
    assert "rewards.unknown_entity: unknown entity 'table' in 'table.joint_pos'" in message
    assert "rewards.unknown_field: unknown field 'robot.joint_angle'" in message
    assert "rewards.unknown_command: unknown field 'commands.typo'. Fields of the MDP:" in message
    assert "rewards.unmatched_subset: 'robot.joints('x', 'elbow')' matches no name with ['elbow']" in message
    assert "actions.second_writer: 'robot.joint_effort_target' is already written by 'actions.joint_effort'" in message
    assert "actions.unmatched_scale: " in message
    assert "rewards.array_type: wp.func 'generated_commands_warp' takes 'command' as a 1-dimensional array" in message
    assert "terminations.return_type: wp.func 'is_alive_warp' must return bool" in message
    assert "rewards.no_warp: the term has no 'warp' implementation" in message
    assert "observations.policy.name_clash: inputs, outputs, state, params, and rng must have distinct names" in message
    assert "events.no_interval: interval events need an interval_range_s" in message
    assert "rewards.func_arguments: its term takes no input 'pos'; it takes 'joint_pos'." in message
    assert "events.function_arguments: its term needs 'joint_pos', which the use does not bind" in message
    assert "terminations.param_name: its term takes no param 'limits'; did you mean 'limit'?" in message
    assert "events.read_only: 'robot.joint_acc' is read-only" in message
    assert "rewards.scale: the scale 'robot.joint_pos' must be a float field of one per world" in message


def test_schedule_edits_keep_phases_and_dependencies():
    """Edits that would break a phase or a read-after-write order fail and leave the schedule unchanged."""
    builder = mdp2.MDPBuilder(PointMassScene(num_worlds=1).schema)
    target = builder.add_command("target", mdp2.Command(uniform_command))
    target_copy = builder.add_command(
        "target_copy", mdp2.Command(copy_command, inputs={"source": mdp2.commands.target})
    )
    alive = builder.add_reward("alive", mdp2.Reward(is_alive, inputs={"joint_pos": robot.joint_pos}))
    # A use that reads another's state runs after it too.
    total = mdp2.Quantity(accumulate, inputs={"joint_pos": robot.joint_pos}, params={"gain": 1.0})
    total = builder.add_quantity("sum", total)
    total_copy = mdp2.Quantity(mdp2.mdp.value, inputs={"value": mdp2.term_state("quantities.sum", "total")})
    total_copy = builder.add_quantity("sum_copy", total_copy)
    schedule = builder.schedule()

    with pytest.raises(ValueError, match="'commands.target_copy' reads 'commands.target', so it must run after"):
        builder.move_before(target_copy, target)
    with pytest.raises(ValueError, match="'quantities.sum_copy' reads 'quantities.sum.total', so it must run after"):
        builder.move_before(total_copy, total)
    with pytest.raises(ValueError, match="a use stays in its phase"):
        builder.move_after(alive, target)
    with pytest.raises(ValueError, match="must list each of its entries once"):
        builder.set_order(mdp2.Phase.COMMANDS, [target_copy])

    assert builder.schedule() == schedule

    # Added again, the command runs after its reader.
    builder.remove(target)
    builder.add_command("target", mdp2.Command(uniform_command))

    with pytest.raises(ValueError, match="'commands.target_copy' reads 'commands.target', so it must run after"):
        builder.validate()


def test_schedule_edits_change_execution_order():
    """Pushing then doubling the velocity differs from doubling then pushing. Finalized MDPs keep their order."""
    builder = mdp2.MDPBuilder(PointMassScene(num_worlds=2).schema)
    push = builder.add_event("push_robot", push_robot)
    double_joint_vel = mdp2.Event(
        scale_joint_vel,
        outputs={"joint_vel": robot.joint_vel},
        params={"factor": 2.0},
        mode=mdp2.EventMode.INTERVAL,
        interval_range_s=(0.04, 0.04),
    )
    double = builder.add_event("double_joint_vel", double_joint_vel)

    for backend in ("torch", "warp"):
        builder.set_order(mdp2.Phase.INTERVAL_EVENTS, [push, double])
        push_first = builder.finalize(device=DEVICE, backend=backend)
        builder.move_before(double, push)
        double_first = builder.finalize(device=DEVICE, backend=backend)

        assert push_first.schedule == ("events.push_robot", "events.double_joint_vel")
        assert double_first.schedule == ("events.double_joint_vel", "events.push_robot")

        for mdp, expected in ((push_first, 2.0), (double_first, 1.0)):
            scene = PointMassScene(num_worlds=2, device=DEVICE)
            state, transition = mdp.state(scene), mdp.transition()
            env_reset(mdp, state, scene, transition.observations, torch.ones(2, dtype=torch.bool, device=DEVICE))

            # The events run on the second step.
            for _ in range(2):
                env_step(mdp, state, scene, torch.zeros(2, 1, device=DEVICE), transition)

            assert torch.equal(scene.data("robot", "joint_vel").torch, torch.full((2, 1), expected, device=DEVICE))


def test_step_matches_point_mass_dynamics():
    """Two steps give the analytic positions, velocities, deltas, and rewards of the point mass."""
    scene = PointMassScene(num_worlds=2, joint_names=("x", "y"), device=DEVICE)
    mdp, state = make_task(scene)
    transition = mdp.transition()

    assert mdp.schedule == (
        "actions.joint_effort",
        "terminations.out_of_bounds",
        "rewards.alive",
        "rewards.joint_pos_l2",
        "observations.policy.joint_pos",
        "observations.policy.joint_vel",
        "observations.policy.joint_pos_delta",
        "observations.policy.joint_vel_delta",
    )
    assert (mdp.action_dim, mdp.observation_dims["policy"], mdp.max_episode_length) == (2, 8, 50)

    actions = torch.tensor([[0.25, -0.25], [0.1, 0.0]], device=DEVICE)
    env_step(mdp, state, scene, actions, transition)
    env_step(mdp, state, scene, actions, transition)

    # Four substeps of semi-implicit Euler: v = 4 a dt, p = 10 a dt^2. The second step added 2 a dt and 7 a dt^2,
    # which the delta observations report only if their state advanced exactly once per step.
    effort, dt = 2.0 * actions, 0.01
    pos, vel = 10.0 * effort * dt**2, 4.0 * effort * dt
    expected = torch.cat([pos, vel, 7.0 * effort * dt**2, 2.0 * effort * dt], dim=-1)
    torch.testing.assert_close(transition.observations["policy"].torch, expected)
    torch.testing.assert_close(transition.rewards.torch, (1.0 - 10.0 * pos.square().sum(dim=-1)) * 0.02)
    assert not transition.terminated.torch.any() and not transition.truncated.torch.any()
    assert state.episode_length.torch.tolist() == [2, 2]


def test_step_ends_and_bootstraps_worlds():
    """In one step, world 0 continues, world 1 times out, and world 2 times out but also leaves the bounds."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=3, device=DEVICE)
        builder = make_builder(scene.schema, episode_length_s=0.2)
        mdp = builder.finalize(device=DEVICE, backend=backend, final_observations=True)
        state, transition = mdp.state(scene), mdp.transition()
        state.episode_length.torch[1:] = mdp.max_episode_length - 1

        env_step(mdp, state, scene, torch.tensor([[0.1], [0.1], [100.0]], device=DEVICE), transition)

        # A world that terminates is not truncated, but it still reached its time limit.
        assert transition.terminated.torch.tolist() == [False, False, True]
        assert transition.truncated.torch.tolist() == [False, True, False]
        assert state.arrays[mdp2.time_out].torch.tolist() == [False, True, True]
        assert state.episode_length.torch.tolist() == [1, 0, 0]

        observations = transition.observations["policy"].torch
        final = transition.final_observations["policy"].torch
        # Truncated worlds bootstrap from their sample before the reset, as world 0 continues with it.
        assert torch.equal(final[1], observations[0]) and observations[0].abs().sum() > 0.0
        assert final[2].isfinite().all() and final[0].abs().sum() == 0.0  # Only the ended worlds have one.
        assert observations[1:].abs().sum() == 0.0  # Ended worlds observe their new episode.


def test_reset_touches_only_selected_worlds():
    """A reset of no worlds changes nothing, and a reset of world 0 changes only world 0."""
    scene = PointMassScene(num_worlds=3, device=DEVICE)
    mdp, state = make_task(scene)
    observations = mdp.observations()
    env_reset(mdp, state, scene, observations, torch.ones(3, dtype=torch.bool, device=DEVICE))
    for _ in range(2):
        env_step(mdp, state, scene, torch.full((3, 1), 0.01, device=DEVICE), mdp.transition())
    mdp2.observe(mdp, state, observations, ProxyArray(wp.ones(3, dtype=wp.bool, device=DEVICE)))

    def snapshot():
        buffers = [state.episode_length, state.actions, observations["policy"], scene.data("robot", "joint_pos")]
        buffers += [state.arrays[mdp2.term_state(op.name, name)] for op in mdp.term_ops for name in op.state]
        return [buffer.torch.clone() for buffer in buffers]

    before = snapshot()

    env_reset(mdp, state, scene, observations, torch.zeros(3, dtype=torch.bool, device=DEVICE))

    for expected, actual in zip(before, snapshot()):
        assert torch.equal(actual, expected)

    env_reset(mdp, state, scene, observations, torch.tensor([True, False, False], device=DEVICE))

    for expected, actual in zip(before, snapshot()):
        assert expected[0].abs().sum() > 0.0 and actual[0].abs().sum() == 0.0
        assert torch.equal(actual[1:], expected[1:])


def test_state_resets_after_reset_events():
    """The delta observation restarts from the joint positions that the reset event offset."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=2, device=DEVICE)
        mdp, state = make_task(scene, backend=backend, random=True)
        observations = mdp.observations()

        env_reset(mdp, state, scene, observations, torch.ones(2, dtype=torch.bool, device=DEVICE))

        joint_pos, joint_pos_delta = observations["policy"].torch[:, 0], observations["policy"].torch[:, 2]
        assert (joint_pos != 0.0).all() and (joint_pos_delta == 0.0).all()


def test_mdp_fields_subsets_weights_and_diagnostics():
    """MDP field inputs, joint subsets, mutable reward weights, and per-term diagnostics."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=2, joint_names=("x", "y", "z"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)

        # The actions drive the joints in the order z, x, y.
        builder.add_action("effort_z", mdp2.DirectAction(robot.joint_effort_target, subset=robot.joints("z")))
        builder.add_action("effort_xy", mdp2.DirectAction(robot.joint_effort_target, subset=robot.joints("[xy]")))
        for name, observation in mdp_observations.items():
            builder.add_observation("policy", name, observation)
        builder.add_reward("alive", mdp2.Reward(is_alive, inputs={"joint_pos": robot.joint_pos}))
        builder.add_reward("joint_pos_l2", mdp2.Reward(joint_pos_l2, inputs={"joint_pos": robot.joint_pos}))
        limit = mdp2.Termination(joint_pos_out_of_manual_limit, inputs={"joint_pos": robot.joint_pos})
        limit.params["limit"] = 0.01
        builder.add_termination("out_of_bounds", limit)
        far = mdp2.Termination(
            joint_pos_out_of_manual_limit, inputs={"joint_pos": robot.joint_pos}, params={"limit": 5e-5}, time_out=True
        )
        builder.add_termination("far", far)

        mdp = builder.finalize(device=DEVICE, backend=backend, diagnostics=True)
        limit.params["limit"] = 1.0e6  # A finalized MDP keeps its params.
        state, transition = mdp.state(scene), mdp.transition()
        env_reset(mdp, state, scene, transition.observations, torch.ones(2, dtype=torch.bool, device=DEVICE))

        actions = torch.tensor([[0.1, 0.2, 0.3], [100.0, 0.0, 0.0]], device=DEVICE)
        mdp2.apply_actions(mdp, state, ProxyArray(wp.from_torch(actions)))
        scene.step()
        mdp2.evaluate(mdp, state, transition)
        mdp2.observe(mdp, state, transition.observations, transition.done)

        joint_pos = scene.data("robot", "joint_pos").torch
        assert torch.equal(scene.data("robot", "joint_effort_target").torch, actions[:, [1, 2, 0]])
        expected = torch.cat([actions, torch.ones(2, 1, device=DEVICE), joint_pos[:, [0, 2]]], dim=-1)
        torch.testing.assert_close(transition.observations["policy"].torch, expected)
        # A termination with time_out truncates instead, in the worlds that do not terminate.
        assert transition.terminated.torch.tolist() == [False, True]
        assert transition.truncated.torch.tolist() == [True, False]
        assert transition.done.torch.tolist() == [True, True]
        assert state.arrays[mdp2.time_out].torch.tolist() == [True, True]
        assert torch.equal(transition.termination_terms.torch[:, 0], transition.terminated.torch)
        torch.testing.assert_close(transition.reward_terms.torch.sum(dim=-1), transition.rewards.torch)

        # Weights are state, and may change while the MDP runs.
        state.reward_weights.torch[:, 1] = 0.0
        mdp2.evaluate(mdp, state, transition)
        mdp2.observe(mdp, state, transition.observations, transition.done)

        torch.testing.assert_close(transition.rewards.torch, torch.full((2,), mdp.step_dt, device=DEVICE))


def test_commands_and_interval_events_follow_their_timers():
    """Rewards see the command that governed the step, and observations see the resampled one."""
    scene = PointMassScene(num_worlds=8, device=DEVICE)
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_command("target", mdp2.Command(uniform_command, resampling_time_range=(0.02, 0.06)))
    builder.add_reward("target", mdp2.Reward(generated_commands, inputs={"command": mdp2.commands.target}))
    target = mdp2.Observation(generated_commands, inputs={"command": mdp2.commands.target})
    builder.add_observation("policy", "target", target)
    builder.add_event("push_robot", push_robot)
    mdp = builder.finalize(device=DEVICE)
    state, transition = mdp.state(scene), mdp.transition()
    env_reset(mdp, state, scene, transition.observations, torch.ones(8, dtype=torch.bool, device=DEVICE))

    resamples = torch.zeros(8, device=DEVICE)
    for _ in range(6):
        previous = transition.observations["policy"].torch[:, 0].clone()
        env_step(mdp, state, scene, torch.zeros(8, 1, device=DEVICE), transition)
        torch.testing.assert_close(transition.rewards.torch, previous * mdp.step_dt)
        resamples += transition.observations["policy"].torch[:, 0] != previous

    # Commands resample every one to three steps, and the push event fires every other step.
    assert (resamples >= 2).all() and (resamples < 6).any()
    assert torch.equal(scene.data("robot", "joint_vel").torch, torch.full((8, 1), 3.0, device=DEVICE))


def test_random_streams_are_independent_per_world_and_use():
    """Each world and each use of a random term draws from its own stream, once per step."""

    def noisy_observations(reset_world_0: bool, env: bool) -> torch.Tensor:
        scene = PointMassScene(num_worlds=2, joint_names=("x", "y"), device=DEVICE)
        mdp, state = make_task(scene, random=True)
        transition = mdp.transition()

        samples = []
        for step in range(3):
            if reset_world_0 and step == 1:
                env_reset(mdp, state, scene, transition.observations, torch.tensor([True, False], device=DEVICE))
            if env:
                env_step(mdp, state, scene, torch.zeros(2, 1, device=DEVICE), transition)
            else:
                scene.step()
                mdp2.evaluate(mdp, state, transition)
                mdp2.observe(mdp, state, transition.observations, transition.done)
            samples.append(transition.observations["noisy"].torch.clone())
        return torch.stack(samples)

    samples = noisy_observations(reset_world_0=False, env=True)

    assert (samples[..., :2] != samples[..., 2:4]).all()  # Two uses of one term.
    assert (samples[..., 4:].abs() <= 0.75).all() and (samples[1:, :, 4:] != samples[:-1, :, 4:]).any()
    assert (samples[1:, ..., :4] != samples[:-1, ..., :4]).all()  # Every step.

    # Resetting world 0, or resets and observations of no worlds, leave world 1's draws unchanged.
    assert torch.equal(noisy_observations(reset_world_0=True, env=True)[:, 1], samples[:, 1])
    assert torch.equal(noisy_observations(reset_world_0=False, env=False)[:, 1], samples[:, 1])


def test_episode_streams_follow_episodes_at_any_number_of_worlds():
    """With episode streams, episode k draws the same values in whichever world runs it, at 4 and at 100 worlds, and a
    world numbered from k reruns episode k. With world streams, only the episodes that run in the same world agree."""

    def episodes(
        backend: str, num_worlds: int, episode_streams: bool, first: int = 0, count: int = 12
    ) -> list[torch.Tensor]:
        """Run until ``count`` episodes from ``first`` on, numbered in the order they start, ended, and return the
        observations of each at every step but its last."""
        scene = PointMassScene(num_worlds, joint_names=("x", "y"), device=DEVICE)
        builder = make_builder(scene.schema, episode_length_s=0.2, random=True)
        mdp = builder.finalize(device=DEVICE, backend=backend, episode_streams=episode_streams)
        state, transition = mdp.state(scene, seed=7), mdp.transition()
        if first:
            state.next_episode_number.torch.fill_(first)
        env_reset(mdp, state, scene, transition.observations, torch.ones(num_worlds, dtype=torch.bool, device=DEVICE))

        numbers = torch.arange(first, first + num_worlds, device=DEVICE)  # The episode that each world runs
        rows: dict[int, list[torch.Tensor]] = {}

        def record(observations: dict, worlds: torch.Tensor) -> None:
            values = torch.cat([observations["policy"], observations["noisy"]], dim=1)
            for world in worlds.nonzero().flatten().tolist():
                rows.setdefault(int(numbers[world]), []).append(values[world])

        observations = {group: values.torch for group, values in transition.observations.items()}
        record(observations, numbers >= 0)
        wanted, ended = range(first, first + count), set()
        while not ended.issuperset(wanted):
            actions = torch.zeros(num_worlds, mdp.action_dim, device=DEVICE)
            env_step(mdp, state, scene, actions, transition)
            done = transition.done.torch.clone()
            ended.update(numbers[done].tolist())
            record(observations, ~done)
            # Episodes that start in the same step take their numbers in world order.
            numbers = torch.where(done, numbers.max() + torch.cumsum(done, dim=0), numbers)
            record(observations, done)
            if episode_streams:
                assert torch.equal(state.episode_number.torch, numbers.int())
        return [torch.stack(rows[k]) for k in wanted]

    for backend in ("torch", "warp"):
        few, many = episodes(backend, 4, True), episodes(backend, 100, True)
        for k in range(12):
            torch.testing.assert_close(many[k], few[k], msg=lambda message, k=k: f"Episode {k}: {message}")
        torch.testing.assert_close(episodes(backend, 1, True, first=5, count=1)[0], few[5])

    def same(a: torch.Tensor, b: torch.Tensor) -> bool:
        return a.shape == b.shape and torch.allclose(a, b)

    # The first 4 episodes run in worlds 0 to 3 in both runs; the 4 worlds run the later ones as their next episodes.
    few, many = episodes("torch", 4, False), episodes("torch", 100, False)
    assert all(same(few[k], many[k]) for k in range(4)) and not any(same(few[k], many[k]) for k in range(4, 12))


def test_fusion_cuts_kernels_where_threads_would_race():
    """A world statement reading elements that other threads write starts a new kernel."""
    code = Fusion("racing", 2, DEVICE)
    values = code.argument("values", wp.array2d(dtype=wp.float32), lambda call: call)
    code.elements((3,), f"{values}[world, element] = 1.0", writes=["values"])
    code.world(f"{values}[world, 0] = {values}[world, 1] + {values}[world, 2]", writes=["values"])
    launches = code.steps()

    array = wp.zeros((2, 3), dtype=wp.float32, device=DEVICE)
    for launch in launches:
        launch(array)

    assert len(launches) == 2 and array.numpy()[:, 0].tolist() == [2.0, 2.0]


def test_warp_matches_torch():
    """The Warp and Torch backends agree over episodes with resets, and draw bitwise the same random numbers."""
    runs = {}
    for backend, torch_hooks in (("torch", False), ("warp", False), ("warp", True)):
        scene = PointMassScene(num_worlds=64, joint_names=("x", "y", "z"), device=DEVICE)
        mdp, state = make_task(scene, backend=backend, episode_length_s=0.2, random=True, torch_hooks=torch_hooks)
        assert any(op.torch_hooks for op in mdp.term_ops) == torch_hooks
        transition = mdp.transition()
        env_reset(mdp, state, scene, transition.observations, torch.ones(64, dtype=torch.bool, device=DEVICE))

        generator = torch.Generator(device=DEVICE).manual_seed(0)
        history = []
        for _ in range(30):
            actions = torch.randn(64, 3, device=DEVICE, generator=generator) * 2.0
            actions[:32] *= 0.01  # These worlds stay in bounds until they time out.
            env_step(mdp, state, scene, actions, transition)

            buffers = (transition.rewards, transition.terminated, transition.truncated, state.episode_length)
            results = [buffer.torch.clone() for buffer in buffers]
            results += [transition.observations["policy"].torch.clone()]
            results += [transition.final_observations["policy"].torch.clone()]
            draws = [state.rng.torch.clone(), transition.observations["noisy"].torch.clone()]
            history.append((results, draws))
        runs[backend, torch_hooks] = history

    for mixed in (False, True):
        for (torch_results, torch_draws), (warp_results, warp_draws) in zip(runs["torch", False], runs["warp", mixed]):
            for expected, actual in zip(torch_results, warp_results):
                torch.testing.assert_close(actual, expected)
            for expected, actual in zip(torch_draws, warp_draws):
                assert torch.equal(actual, expected)

    # Both ways an episode ends happened.
    assert any(results[1].any() for results, _ in runs["torch", False])
    assert any(results[2].any() for results, _ in runs["torch", False])


def test_host_hooks_match_compiled_terms():
    """Hooks that run on the host see the same data and draw from the same streams as compiled terms, for their worlds
    only."""
    for backend in ("torch", "warp"):
        runs = []
        for host in (False, True):
            scene = PointMassScene(num_worlds=4, joint_names=("x", "y"), device=DEVICE)
            mdp, state = make_task(scene, backend=backend, random=True, host=host)
            transition = mdp.transition()

            mask = torch.tensor([True, True, False, True], device=DEVICE)
            env_reset(mdp, state, scene, transition.observations, mask)
            joint_pos = scene.data("robot", "joint_pos").torch.clone()
            env_step(mdp, state, scene, torch.full((4, mdp.action_dim), 0.1, device=DEVICE), transition)
            runs.append((joint_pos, transition.rewards.torch.clone()))

        (compiled_pos, compiled_rewards), (host_pos, host_rewards) = runs
        assert torch.equal(host_pos, compiled_pos) and (host_pos[2] == 0.0).all()
        torch.testing.assert_close(host_rewards, compiled_rewards)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_captured_mdp_replays_like_eager_calls():
    """Graph replay, with eager terms between the graphs, gives bitwise the same results as eager calls, also with
    Torch hooks inside the graphs of a Warp MDP."""
    for backend, torch_hooks in (("torch", False), ("warp", False), ("warp", True)):
        runs = []
        for capture in CAPTURES:
            scene = PointMassScene(num_worlds=64, joint_names=("x", "y", "z"), device=DEVICE)
            mdp, state = make_task(
                scene, backend=backend, episode_length_s=0.2, random=True, host=True, torch_hooks=torch_hooks
            )
            assert not mdp.is_fully_capturable
            transition = mdp.transition()
            actions = ProxyArray(wp.zeros((64, mdp.action_dim), dtype=wp.float32, device=DEVICE))
            captured = mdp2.CapturedMDP(mdp, state, transition, actions, transition.done) if capture else None
            env_reset(mdp, state, scene, transition.observations, torch.ones(64, dtype=torch.bool, device=DEVICE))

            generator = torch.Generator(device=DEVICE).manual_seed(0)
            history = []
            for _ in range(20):
                actions.torch.copy_(torch.randn(64, 3, device=DEVICE, generator=generator))
                if captured is None:
                    env_step(mdp, state, scene, actions.torch, transition)
                else:
                    captured.apply_actions()
                    scene.step()
                    captured.evaluate()
                    scene.reset(transition.done.torch)
                    captured.reset()
                    captured.observe()
                step = torch.cat([transition.rewards.torch[:, None], transition.observations["policy"].torch], 1)
                history.append(step)
            runs.append(torch.stack(history))

        num_segments = sum(segment.capturable for function in mdp.segments.values() for segment in function)
        assert captured.num_graphs == num_segments
        assert torch.equal(runs[1], runs[0])


def test_recorded_quantities_log_under_distinct_tags():
    """Recorded quantities log under their own tags, which a quantity of another name may not repeat."""
    builder = mdp2.MDPBuilder(PointMassScene(num_worlds=1).schema)
    builder.add_quantity("reached", mdp2.Quantity(reached, inputs={"joint_pos": robot.joint_pos}, record=True))
    builder.add_quantity(
        "success", mdp2.Quantity(reached, inputs={"joint_pos": robot.joint_pos}, record="Metrics/reached")
    )
    with pytest.raises(ValueError, match=r"Several recorded quantities log under \['Metrics/reached'\]"):
        builder.finalize(backend="warp")


def test_world_configs_report_errors():
    """Replicated builders report extra uses, uncovered worlds, and differing time limits."""
    schema = PointMassScene(num_worlds=4).schema
    builder = mdp2.MDPBuilder(schema)
    builder.replicate(make_builder(schema, episode_length_s=1.0), 2)
    builder.replicate(make_builder(schema, episode_length_s=2.0), 1)
    builder.add_reward("alive", mdp2.Reward(is_alive, inputs={"joint_pos": robot.joint_pos}))

    with pytest.raises(ValueError) as error:
        builder.validate()

    message = str(error.value)
    assert "Add term uses to the replicated builders" in message
    assert "The world configs cover 3 of 4 worlds" in message
    assert "The world configs must share one time limit" in message


def test_world_configs_match_single_config_runs():
    """Each world of a mixed MDP gives bitwise the results of its config's MDP run alone, with zero padding."""
    num_worlds, split = 6, 3
    for backend in ("torch", "warp"):
        schema = PointMassScene(num_worlds=num_worlds, joint_names=("x", "y")).schema
        configs = [
            make_builder(schema, episode_length_s=0.2, random=True),
            make_builder(schema, episode_length_s=0.2, joint_pos_weight=-1.0),
        ]
        mixed = mdp2.MDPBuilder(schema)
        mixed.replicate(configs[0], split)
        mixed.replicate(configs[1], num_worlds - split)

        runs = []
        for builder in (*configs, mixed):
            scene = PointMassScene(num_worlds=num_worlds, joint_names=("x", "y"), device=DEVICE)
            mdp = builder.finalize(device=DEVICE, backend=backend)
            state, transition = mdp.state(scene), mdp.transition()
            env_reset(
                mdp, state, scene, transition.observations, torch.ones(num_worlds, dtype=torch.bool, device=DEVICE)
            )

            generator = torch.Generator(device=DEVICE).manual_seed(0)
            history = []
            for _ in range(15):
                actions = torch.randn(num_worlds, 2, device=DEVICE, generator=generator) * 0.5
                env_step(mdp, state, scene, actions, transition)

                results = torch.stack(
                    [transition.rewards.torch, transition.terminated.torch, transition.truncated.torch], 1
                )
                observations = {group: values.torch.clone() for group, values in transition.observations.items()}
                history.append({"results": results, **observations})
            runs.append((mdp, history))

        (first, first_run), (second, second_run), (mixed_mdp, mixed_run) = runs
        ops = {op.name: op for ops in mixed_mdp.ops.values() for op in ops}
        assert ops["rewards.alive"].worlds is None  # A use both configs share runs once, in every world.
        assert ops["rewards.joint_pos_l2"].weights == (-10.0, -1.0)  # Each config keeps its own weight.
        assert ops["terminations.out_of_bounds[0]"].worlds == (0, 1, 2)  # Different uses run apart.

        observation_dims = [config.observation_dims["policy"] for config in mixed_mdp.world_configs]
        assert observation_dims == [first.observation_dims["policy"], second.observation_dims["policy"]]

        for run, worlds in ((first_run, slice(0, split)), (second_run, slice(split, None))):
            for alone, mixed_step in zip(run, mixed_run):
                for key, values in alone.items():
                    assert torch.equal(mixed_step[key][worlds, : values.shape[1]], values[worlds])

        width = second.observation_dims["policy"]
        for mixed_step in mixed_run:
            assert (mixed_step["policy"][split:, width:] == 0.0).all() and (mixed_step["noisy"][split:] == 0.0).all()


host_action_l2 = mdp2.Term(torch=lambda actions: actions.square().sum(dim=-1), capturable=False)


def test_world_configs_with_fewer_actions_read_their_own_actions():
    """The action terms of a world config, eager ones included, see its actions only: the last actions zero the
    columns that pad them for a wider config, so equal terms of both configs are one op."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=4, joint_names=("x", "y"), device=DEVICE)
        configs = []
        for subset in (None, robot.joints("x")):
            config = mdp2.MDPBuilder(scene.schema)
            config.add_action("joint_effort", mdp2.DirectAction(robot.joint_effort_target, subset=subset))
            actions = {"actions": mdp2.last_action}
            config.add_observation("policy", "last_action", mdp2.Observation(mdp2.mdp.last_action, inputs=actions))
            config.add_observation("policy", "action_l2", mdp2.Observation(mdp2.mdp.action_l2, inputs=actions))
            rate = mdp2.Observation(mdp2.mdp.action_rate_l2, inputs=actions)
            config.add_observation("policy", "narrow_rate" if subset else "action_rate_l2", rate)
            config.add_observation("policy", "eager_l2", mdp2.Observation(host_action_l2, inputs=actions))
            configs.append(config)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.replicate(configs[0], 2)
        builder.replicate(configs[1], 2)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()

        steps = [
            torch.tensor([[1.0, 2.0], [0.5, 0.0], [3.0, 7.0], [-1.0, 9.0]], device=DEVICE),
            torch.tensor([[0.0, 2.0], [0.5, 1.0], [1.0, -4.0], [2.0, 5.0]], device=DEVICE),
        ]
        for step_actions in steps:
            mdp2.apply_actions(mdp, state, ProxyArray(wp.from_torch(step_actions)))
            scene.step()
            mdp2.evaluate(mdp, state, transition)
            mdp2.observe(mdp, state, transition.observations, transition.done)

        # Observations of the same name share columns, as wide as the widest, in the order of the merged ops:
        # last_action (0-1), action_l2 (2), action_rate_l2 (3), narrow_rate (4), eager_l2 (5).
        policy = transition.observations["policy"].torch
        torch.testing.assert_close(policy[:2, :2], steps[1][:2])
        torch.testing.assert_close(policy[:2, 2], steps[1][:2].square().sum(-1))
        torch.testing.assert_close(policy[:2, 3], (steps[1][:2] - steps[0][:2]).square().sum(-1))
        # The second column of the actions pads the narrow config: its terms ignore it, and its columns stay zero.
        torch.testing.assert_close(policy[2:, 0], steps[1][2:, 0])
        assert (policy[2:, 1] == 0.0).all() and (policy[2:, 3] == 0.0).all() and (policy[:2, 4] == 0.0).all()
        torch.testing.assert_close(policy[2:, 2], steps[1][2:, 0].square())
        torch.testing.assert_close(policy[2:, 4], (steps[1][2:, 0] - steps[0][2:, 0]).square())
        # Eager terms too.
        torch.testing.assert_close(policy[:2, 5], steps[1][:2].square().sum(-1))
        torch.testing.assert_close(policy[2:, 5], steps[1][2:, 0].square())
        assert mdp.action_mask(state).tolist() == [[True, True]] * 2 + [[True, False]] * 2


def test_direct_actions_scale_offset_and_clip_by_element_name():
    """Each world config scales and offsets matching joints before clipping. Unmatched joints keep the defaults."""
    actions = torch.tensor([[3.0, -3.0, 0.4], [-0.2, 0.7, -5.0], [0.3, 4.0, 1.0], [-2.0, 0.1, 0.2]], device=DEVICE)
    offset = torch.tensor([0.1, -0.2, 0.3], device=DEVICE)
    expected = torch.empty(4, 3, device=DEVICE)
    for world, scale in ((slice(0, 2), 2.0), (slice(2, 4), 3.0)):
        world_actions = actions[world]
        expected[world, 0] = (world_actions[:, 0] * scale).clamp(-1.0, 1.0)  # x: named scale and clip
        expected[world, 2] = world_actions[:, 1] + 0.25  # z: fixed offset, independent of the initial state
        expected[world, 1] = (world_actions[:, 2] * 0.5 + offset[1]).clamp(-0.25, 0.25)  # y: uniform clip of the offset
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=4, joint_names=("x", "y", "z"), device=DEVICE)
        scene.data("robot", "joint_pos").torch[:] = offset
        configs = []
        for scale in (2.0, 3.0):
            config = mdp2.MDPBuilder(scene.schema)
            named = mdp2.DirectAction(
                robot.joint_effort_target,
                scale={"[xy]": scale},
                offset={"z": 0.25},
                clip={"x": (-1.0, 1.0)},
                subset=robot.joints("[xz]"),
            )
            config.add_action("named", named)
            uniform = mdp2.DirectAction(
                robot.joint_effort_target,
                scale=0.5,
                offset=robot.joint_pos,
                clip=(-0.25, 0.25),
                subset=robot.joints("y"),
            )
            config.add_action("uniform", uniform)
            configs.append(config)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.replicate(configs[0], 2)
        builder.replicate(configs[1], 2)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state = mdp.state(scene)

        mdp2.apply_actions(mdp, state, ProxyArray(wp.from_torch(actions)))

        torch.testing.assert_close(scene.data("robot", "joint_effort_target").torch, expected)


def test_signed_binary_command_opens_at_zero():
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=3, joint_names=("x", "y"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_action(
            "grip",
            mdp2.Action(
                mdp2.mdp.signed_binary_joint_position,
                inputs={"joint_ids": robot.joints("y")},
                outputs={"joint_pos_target": robot.joint_effort_target},
                params={"open_position": 0.04, "close_position": 0.0},
            ),
        )
        mdp = builder.finalize(device=DEVICE, backend=backend)
        actions = torch.tensor([[-1.0], [0.0], [1.0]], device=DEVICE)
        mdp2.apply_actions(mdp, mdp.state(scene), ProxyArray(wp.from_torch(actions)))
        expected = torch.tensor([[0.0, 0.0], [0.0, 0.04], [0.0, 0.04]], device=DEVICE)
        torch.testing.assert_close(scene.data("robot", "joint_effort_target").torch, expected)


def test_library_action_and_termination_terms():
    """The library's action and termination terms, which read MDP fields rather than the scene."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=2, joint_names=("x", "y"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_action("joint_effort", mdp2.DirectAction(robot.joint_effort_target))

        actions = {"actions": mdp2.last_action}
        builder.add_observation("policy", "last_action", mdp2.Observation(mdp2.mdp.last_action, inputs=actions))
        builder.add_observation("policy", "action_l2", mdp2.Observation(mdp2.mdp.action_l2, inputs=actions))
        builder.add_observation("policy", "action_rate_l2", mdp2.Observation(mdp2.mdp.action_rate_l2, inputs=actions))
        terminated = {"terminated": mdp2.terminated}
        builder.add_observation("policy", "is_alive", mdp2.Observation(mdp2.mdp.is_alive, inputs=terminated))
        builder.add_observation("policy", "is_terminated", mdp2.Observation(mdp2.mdp.is_terminated, inputs=terminated))
        before_time_out = mdp2.Observation(
            mdp2.mdp.is_terminated_before_time_out, inputs={**terminated, "time_out": mdp2.time_out}
        )
        builder.add_observation("policy", "is_terminated_before_time_out", before_time_out)

        out_of_bounds = mdp2.Termination(
            joint_pos_out_of_manual_limit, inputs={"joint_pos": robot.joint_pos}, params={"limit": 0.1}
        )
        builder.add_termination("out_of_bounds", out_of_bounds)
        builder.add_termination("time_out", mdp2.TimeLimit(episode_length_s=0.04))  # Two steps
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()

        steps = [
            torch.tensor([[1.0, 2.0], [500.0, 0.0]], device=DEVICE),
            torch.tensor([[0.0, 2.0], [500.0, 0.0]], device=DEVICE),
        ]
        before_time_out = []
        for step_actions in steps:
            mdp2.apply_actions(mdp, state, ProxyArray(wp.from_torch(step_actions)))
            scene.step()
            mdp2.evaluate(mdp, state, transition)
            mdp2.observe(mdp, state, transition.observations, transition.done)
            before_time_out.append(transition.observations["policy"].torch[:, 6].tolist())

        policy = transition.observations["policy"].torch
        torch.testing.assert_close(policy[:, :2], steps[1])
        torch.testing.assert_close(policy[:, 2], steps[1].square().sum(-1))
        torch.testing.assert_close(policy[:, 3], (steps[1] - steps[0]).square().sum(-1))
        assert policy[:, 4].tolist() == [1.0, 0.0] and policy[:, 5].tolist() == [0.0, 1.0]
        # World 1 terminates on its first step, before its time limit, and again on the step that reaches it.
        assert before_time_out == [[0.0, 1.0], [0.0, 0.0]]


def test_observation_noise_then_clip_then_scale():
    """An observation adds its noise, then clips, then scales, as in MDP1."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=1, joint_names=("x", "y"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        observation = mdp2.Observation(
            joint_vel,
            inputs={"joint_vel": robot.joint_vel},
            noise=mdp2.UniformNoise(0.25, 0.25),
            clip=(-1.5, 1.5),
            scale=0.5,
        )
        builder.add_observation("policy", "joint_vel", observation)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, observations = mdp.state(scene), mdp.observations()

        scene.data("robot", "joint_vel").torch.copy_(torch.tensor([[1.0, 2.0]], device=DEVICE))
        mdp2.observe(mdp, state, observations, ProxyArray(wp.ones(1, dtype=wp.bool, device=DEVICE)))

        assert observations["policy"].torch.tolist() == [[0.625, 0.75]]


def test_joint_pos_target_l2_wraps_the_error():
    """A joint a full revolution past its target, or just across -pi from a target near pi, is near its target."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=1, joint_names=("x", "y"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        inputs = {"joint_pos": robot.joint_pos, "joint_ids": robot.joints(".*")}
        builder.add_reward("near", mdp2.Reward(mdp2.mdp.joint_pos_target_l2, inputs=inputs, params={"target": 3.0}))
        builder.add_termination("time_out", mdp2.TimeLimit(episode_length_s=1.0))
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        scene.data("robot", "joint_pos").torch.copy_(torch.tensor([[3.1 + 2 * math.pi, -3.0]], device=DEVICE))
        mdp2.evaluate(mdp, state, transition)
        expected = (0.1**2 + (2 * math.pi - 6.0) ** 2) * mdp.step_dt
        assert transition.rewards.torch.item() == pytest.approx(expected, rel=1e-4), backend


def test_observation_history():
    """The group holds the last values oldest first, and a new episode starts with its first value repeated."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=2, device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_action("joint_effort", mdp2.DirectAction(robot.joint_effort_target))
        history = mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos}, history_length=3)
        builder.add_observation("policy", "joint_pos", history)
        builder.add_termination("time_out", mdp2.TimeLimit(episode_length_s=1.0))
        mdp = builder.finalize(device=DEVICE, backend=backend, final_observations=True)
        state, transition = mdp.state(scene), mdp.transition()

        assert mdp.observation_dims["policy"] == 3

        # World 1 resets to a nonzero position, as a reset event would place it.
        joint_positions = scene.data("robot", "joint_pos").torch
        joint_positions.fill_(0.5)
        reset = torch.tensor([False, True], device=DEVICE)
        scene.reset(reset)
        joint_positions[1] = 0.25
        mdp2.reset(mdp, state, ProxyArray(wp.from_torch(reset)))
        mdp2.observe(mdp, state, transition.observations, ProxyArray(wp.from_torch(reset)))

        # The new episode fills every slot with its first value.
        assert transition.observations["policy"].torch[1].tolist() == [0.25, 0.25, 0.25]

        positions = []
        for _ in range(2):
            env_step(mdp, state, scene, torch.ones(2, 1, device=DEVICE), transition)
            positions.append(joint_positions[:, 0].clone())

        # World 0 was never reset: observing advanced its history, which started at zero.
        expected = torch.stack([torch.tensor([0.5, 0.25], device=DEVICE), *positions], dim=1)
        torch.testing.assert_close(transition.observations["policy"].torch, expected)

        # World 0 times out: its final observation holds the history of the step, before the reset refills it.
        state.episode_length.torch[0] = mdp.max_episode_length - 1
        env_step(mdp, state, scene, torch.ones(2, 1, device=DEVICE), transition)

        final = transition.final_observations["policy"].torch[0]
        assert torch.equal(final[:2], expected[0, 1:]) and final[2] > final[1]
        assert transition.observations["policy"].torch[0].tolist() == [0.0] * 3


@wp.func
def count_samples_warp(world: int, command: wp.array(dtype=float), samples: wp.array(dtype=float)):
    samples[world] = samples[world] + 1.0
    command[world] = samples[world]


def count_samples_torch(mask, command, samples):
    samples.add_(mask.float())
    command.copy_(torch.where(mask, samples, command))


sample_count = mdp2.Term(torch=count_samples_torch, warp=count_samples_warp, state={"samples": mdp2.State()})
"""A command whose value counts its samples in its state."""


def test_command_resamples_keep_their_state():
    """A command resamples on episode resets and when its timer expires, and its state outlives episodes."""
    results = {}
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=4, device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_command("count", mdp2.Command(sample_count, resampling_time_range=(0.03, 0.03)))
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()

        mdp2.reset(mdp, state, ProxyArray(wp.ones(4, dtype=wp.bool, device=DEVICE)))
        for _ in range(4):
            mdp2.evaluate(mdp, state, transition)
        mdp2.reset(mdp, state, ProxyArray(wp.ones(4, dtype=wp.bool, device=DEVICE)))
        results[backend] = state.arrays[mdp2.commands.count].torch.clone()

    # The reset samples once, then the 0.03 s timer expires every second 0.02 s step, then the reset samples again.
    assert torch.equal(results["torch"], torch.full((4,), 4.0, device=DEVICE))
    assert torch.equal(results["warp"], results["torch"])


def drift_torch(mask, command, *, step):
    command.add_(step if mask is None else mask.float() * step)


def drift_warp(mask, command, *, step):
    # A hook that launches its own kernels, here through Torch.
    drift_torch(None if mask is None else wp.to_torch(mask), wp.to_torch(command), step=step)


drifting_count = mdp2.Term(
    torch=mdp2.Implementation(compute=count_samples_torch, update=drift_torch),
    warp=mdp2.Implementation(compute=count_samples_warp, update=drift_warp),
    state={"samples": mdp2.State()},
)
"""A command that counts its samples and drifts by ``step`` every step, only in the worlds where it runs."""


def test_command_updates_change_only_their_worlds():
    """Update hooks that write a field shared by world configs get the worlds where their op runs as ``mask``."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=4, device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        for step in (1.0, 2.0):
            config = mdp2.MDPBuilder(scene.schema)
            command = mdp2.Command(drifting_count, resampling_time_range=(10.0, 10.0), params={"step": step})
            config.add_command("count", command)
            builder.replicate(config, 2)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()

        mdp2.reset(mdp, state, ProxyArray(wp.ones(4, dtype=wp.bool, device=DEVICE)))
        for _ in range(3):
            mdp2.evaluate(mdp, state, transition)

        expected = torch.tensor([4.0, 4.0, 7.0, 7.0], device=DEVICE)
        assert torch.equal(state.arrays[mdp2.commands.count].torch, expected)


@wp.func
def count_steps_warp(world: int, steps: wp.array(dtype=float)):
    steps[world] = steps[world] + 1.0


def count_steps_torch(steps, mask):
    steps.add_(1.0 if mask is None else mask.float())


count_steps = mdp2.Term(
    torch=mdp2.Implementation(compute=lambda mask: None, update=count_steps_torch),
    warp=mdp2.Implementation(compute=lambda mask: None, update=count_steps_warp),
    state={"steps": mdp2.State(persistent=True)},
)
"""A reset event that counts the steps it observes."""


def test_reset_events_observe_every_step():
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=2, device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_event("count", mdp2.Event(count_steps))
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        for _ in range(3):
            mdp2.evaluate(mdp, state, transition)
        assert state.arrays[mdp2.term_state("events.count", "steps")].torch.tolist() == [3.0, 3.0]


def test_library_commands():
    """Commands stay in their ranges, agree across backends, and generated_commands observes them."""
    pose_range = ((0.4, 0.6), (-0.2, 0.2), (0.1, 0.3), (-0.5, 0.5), (-0.5, 0.5), (-math.pi, math.pi))
    velocity_range = {"lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-0.3, 0.3)}
    commands = {
        "base_velocity": mdp2.Command(
            mdp2.mdp.uniform_velocity_command, params={**velocity_range, "rel_standing_envs": 0.25}
        ),
        "object_pose": mdp2.Command(
            mdp2.mdp.uniform_pose_command, params={"pose_range": pose_range, "make_quat_unique": True}
        ),
    }

    results = {}
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=256, device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        for name, command in commands.items():
            builder.add_command(name, command)
            command_input = {"command": mdp2.FieldSelector("commands", name, scene=False)}
            builder.add_observation("policy", name, mdp2.Observation(mdp2.mdp.generated_commands, inputs=command_input))
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, observations = mdp.state(scene), mdp.observations()

        env_reset(mdp, state, scene, observations, torch.ones(256, dtype=torch.bool, device=DEVICE))
        results[backend] = observations["policy"].torch.clone()

    assert torch.equal(results["warp"][:, :3], results["torch"][:, :3])
    torch.testing.assert_close(results["warp"], results["torch"])

    velocity, pose = results["warp"][:, :3], results["warp"][:, 3:]
    standing = (velocity == 0.0).all(-1)
    assert 0.1 < standing.float().mean() < 0.4
    assert (
        (velocity[:, 0].abs() <= 1.0).all()
        and (velocity[:, 1].abs() <= 0.5).all()
        and (velocity[:, 2].abs() <= 0.3).all()
    )
    for axis, (low, high) in enumerate(pose_range[:3]):
        assert ((pose[:, axis] >= low) & (pose[:, axis] <= high)).all()
    torch.testing.assert_close(pose[:, 3:].norm(dim=-1), torch.ones(256, device=DEVICE))
    assert (pose[:, 6] >= 0.0).all()


@wp.func
def reached_warp(world: int, joint_pos: wp.array2d(dtype=float), reached: wp.array(dtype=float)) -> float:
    if joint_pos[world, 0] > 0.0:
        reached[world] = 1.0
    return reached[world]


def reached_torch(joint_pos, reached):
    reached.copy_(torch.where(joint_pos[:, 0] > 0.0, 1.0, reached))
    return reached


reached = mdp2.Term(torch=reached_torch, warp=reached_warp, state={"reached": mdp2.State()})
"""Whether the first joint position was ever positive this episode, sticky like MDP1's success flags.

Its compute writes its state, which a quantity may do; repeating it changes nothing, so observations may read it.
"""


def test_curriculum_reads_quantity_and_scales_noise_and_rewards():
    """A sticky quantity is shared by a reward, an observation, and a curriculum, which reads what the episodes that
    ended left, scales observation noise by its progress, and ramps a reward by its fraction, in an MDP that can be
    captured whole."""
    results = {}
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=4, joint_names=("x", "y"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_quantity("reached", mdp2.Quantity(reached, inputs={"joint_pos": robot.joint_pos}))
        builder.add_reward("reach", mdp2.Reward(mdp2.mdp.value, inputs={"value": mdp2.quantities.reached}))
        curriculum = mdp2.Event(
            mdp2.mdp.difficulty_scheduler,
            inputs={"succeeded": mdp2.quantities.reached},
            params={"max_difficulty": 4, "min_progress": 0.5},
        )
        builder.add_event("curriculum", curriculum)
        fraction = mdp2.term_state("events.curriculum", "fraction")
        ramp = mdp2.Quantity(mdp2.mdp.interpolate, inputs={"fraction": fraction}, params={"initial": 0.2, "final": 1.0})
        builder.add_quantity("ramp", ramp)
        penalty = mdp2.Reward(
            mdp2.mdp.value, inputs={"value": mdp2.quantities.reached}, weight=-1.0, scale=mdp2.quantities.ramp
        )
        builder.add_reward("penalty", penalty)
        noise = mdp2.UniformNoise(-1.0, 1.0, scale=mdp2.term_state("events.curriculum", "progress"))
        observation = mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos}, noise=noise)
        builder.add_observation("policy", "joint_pos", observation)
        observation = mdp2.Observation(mdp2.mdp.value, inputs={"value": mdp2.quantities.reached})
        builder.add_observation("policy", "reached", observation)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        all_worlds = torch.ones(4, dtype=torch.bool, device=DEVICE)
        joint_positions = scene.data("robot", "joint_pos").torch

        assert mdp.is_fully_capturable

        # No episode succeeded yet, so there is no progress and no noise, and the penalty is at its initial scale.
        env_reset(mdp, state, scene, transition.observations, all_worlds)
        assert torch.equal(transition.observations["policy"].torch[:, 0], joint_positions[:, 0])
        joint_positions[:, 0] = 0.5
        mdp2.evaluate(mdp, state, transition)
        expected = torch.full_like(transition.rewards.torch, 0.8 * mdp.step_dt)
        torch.testing.assert_close(transition.rewards.torch, expected)

        # Every world reaches, then resets: each difficulty rises to 1 of 4, which ramps the penalty, while the
        # progress holds until it reaches 0.5, so there is still no noise.
        env_reset(mdp, state, scene, transition.observations, all_worlds)
        assert state.arrays[fraction].torch.tolist() == [0.25] * 4
        assert torch.equal(transition.observations["policy"].torch[:, 0], joint_positions[:, 0])
        joint_positions[:, 0] = 0.5
        mdp2.evaluate(mdp, state, transition)
        expected = torch.full_like(transition.rewards.torch, 0.6 * mdp.step_dt)
        torch.testing.assert_close(transition.rewards.torch, expected)

        # A second success brings each difficulty to 2 of 4: the noise grows to half its range.
        env_reset(mdp, state, scene, transition.observations, all_worlds)
        assert state.arrays[mdp2.term_state("events.curriculum", "progress")].torch.tolist() == [0.5] * 4
        # The sticky state restarts after the curriculum read it, and the new episode's observation sees that.
        assert state.arrays[mdp2.term_state("quantities.reached", "reached")].torch.tolist() == [0.0] * 4
        assert transition.observations["policy"].torch[:, 2].tolist() == [0.0] * 4
        noise_values = transition.observations["policy"].torch[:, :2] - joint_positions
        assert (noise_values.abs() <= 0.5).all() and (noise_values != 0.0).any()
        results[backend] = noise_values

        # A resumed run continues from a checkpoint: the next failures demote each difficulty to 1 of 4 in both.
        resumed = mdp.state(scene)
        mdp2.startup(mdp, resumed)
        mdp2.restore(mdp, resumed, mdp2.checkpoint(mdp, state))
        for run in (state, resumed):
            env_reset(mdp, run, scene, transition.observations, all_worlds)
            assert run.arrays[fraction].torch.tolist() == [0.25] * 4, backend

    assert torch.equal(results["torch"], results["warp"])


@wp.func
def _joint_value(world: int, joint_pos: wp.array2d(dtype=float), index: int) -> float:
    return joint_pos[world, index]


joint_value = mdp2.Term(torch=lambda joint_pos, *, index: joint_pos[:, index], warp=_joint_value)


def test_a_zero_reward_scale_gates_out_a_term_even_where_its_value_is_not_finite():
    """A world whose scale is 0 gets nothing from the term, even a NaN, such as a penalty on the torques of a world
    whose solver failed; elsewhere the scale multiplies the reward, and a NaN still shows."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=4, joint_names=("x", "y"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        gate = mdp2.Quantity(joint_value, inputs={"joint_pos": robot.joint_pos}, params={"index": 1})
        builder.add_quantity("gate", gate)
        value = mdp2.Reward(
            joint_value, inputs={"joint_pos": robot.joint_pos}, params={"index": 0}, scale=mdp2.quantities.gate
        )
        builder.add_reward("value", value)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        joint_positions = scene.data("robot", "joint_pos").torch
        nan = float("nan")
        joint_positions.copy_(torch.tensor([[nan, 0.0], [nan, 1.0], [1.0, 0.0], [1.0, 2.0]], device=DEVICE))
        mdp2.evaluate(mdp, state, transition)
        expected = torch.tensor([0.0, nan, 0.0, 2.0 * mdp.step_dt], device=DEVICE)
        torch.testing.assert_close(transition.rewards.torch, expected, equal_nan=True, msg=backend)


def test_step_threshold_switches_each_world_at_its_first_reset_after_the_threshold():
    """The step counter survives resets, and the schedule switches a world only when it resets past the threshold.
    A checkpoint keeps both for a resumed run; with another number of worlds, it keeps only the steps."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=2, joint_names=("x",), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_observation(
            "policy", "joint_pos", mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos})
        )
        schedule = mdp2.Event(mdp2.mdp.step_threshold, inputs={"steps": mdp2.steps}, params={"num_steps": 2})
        builder.add_event("schedule", schedule)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        fraction = state.arrays[mdp2.term_state("events.schedule", "fraction")].torch
        first, second = (torch.tensor(mask, device=DEVICE) for mask in ([True, False], [False, True]))

        mdp2.evaluate(mdp, state, transition)
        mdp2.evaluate(mdp, state, transition)
        env_reset(mdp, state, scene, transition.observations, first)
        assert fraction.tolist() == [0.0, 0.0], backend
        mdp2.evaluate(mdp, state, transition)
        env_reset(mdp, state, scene, transition.observations, first)
        assert fraction.tolist() == [1.0, 0.0], backend
        env_reset(mdp, state, scene, transition.observations, second)
        assert fraction.tolist() == [1.0, 1.0], backend
        assert state.arrays[mdp2.steps].torch.tolist() == [3, 3], backend

        saved = mdp2.checkpoint(mdp, state)
        assert saved.keys() == {"mdp.steps", "events.schedule.fraction"}
        resumed = mdp.state(scene)
        mdp2.restore(mdp, resumed, saved)
        assert resumed.arrays[mdp2.steps].torch.tolist() == [3, 3], backend
        assert resumed.arrays[mdp2.term_state("events.schedule", "fraction")].torch.tolist() == [1.0, 1.0], backend
        # Another number of worlds keeps the steps, but not the per-world progress.
        saved = {name: value.repeat(2) for name, value in saved.items()}
        saved["events.schedule.fraction"].zero_()
        with pytest.warns(UserWarning, match="starts over"):
            mdp2.restore(mdp, resumed, saved)
        assert resumed.arrays[mdp2.term_state("events.schedule", "fraction")].torch.tolist() == [1.0, 1.0], backend


def test_noise_scaled_by_a_quantity_follows_the_new_episode():
    """A quantity that only scales observation noise is computed again for the observations of a new episode."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=4, joint_names=("x", "y"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_quantity("reached", mdp2.Quantity(reached, inputs={"joint_pos": robot.joint_pos}))
        noise = mdp2.UniformNoise(-1.0, 1.0, scale=mdp2.quantities.reached)
        observation = mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos}, noise=noise)
        builder.add_observation("policy", "joint_pos", observation)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        all_worlds = torch.ones(4, dtype=torch.bool, device=DEVICE)
        joint_positions = scene.data("robot", "joint_pos").torch

        # The episode reaches, so its observations are noisy; the new one has not reached yet, so they are not.
        joint_positions[:, 0] = 0.5
        mdp2.evaluate(mdp, state, transition)
        assert (transition.observations["policy"].torch != joint_positions).any()
        joint_positions[:, 0] = -0.5
        env_reset(mdp, state, scene, transition.observations, all_worlds)
        assert torch.equal(transition.observations["policy"].torch, joint_positions)


@wp.func
def hold_second_joint_warp(world: int, joint_pos: wp.array2d(dtype=float)):
    joint_pos[world, 1] = 1.0


def hold_second_joint_torch(mask, joint_pos):
    joint_pos[:, 1] = torch.where(mask, 1.0, joint_pos[:, 1])


hold_second_joint = mdp2.Term(
    torch=hold_second_joint_torch, warp=hold_second_joint_warp, state={"spare": mdp2.State(persistent=True)}
)
"""Reset event that sets the second joint position to one. Its hooks do not take its state."""


def test_action_offset_follows_a_quantity_through_resets():
    """An action offset by a quantity uses the value of the last step, and of the new episode after a reset, while
    a quantity that nothing reads between steps keeps what the episode that ended left."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=4, joint_names=("x", "y"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_action("effort", mdp2.DirectAction(robot.joint_effort_target, offset=mdp2.quantities.reference))
        builder.add_quantity("reference", mdp2.Quantity(joint_pos, inputs={"joint_pos": robot.joint_pos}))
        builder.add_quantity("reached", mdp2.Quantity(reached, inputs={"joint_pos": robot.joint_pos}))
        builder.add_event("hold", mdp2.Event(hold_second_joint, outputs={"joint_pos": robot.joint_pos}))
        builder.add_observation(
            "policy", "joint_pos", mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos})
        )
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        all_worlds = torch.ones(4, dtype=torch.bool, device=DEVICE)
        actions = ProxyArray(wp.zeros((4, 2), dtype=wp.float32, device=DEVICE))
        targets = scene.data("robot", "joint_effort_target").torch

        env_reset(mdp, state, scene, transition.observations, all_worlds)
        scene.data("robot", "joint_pos").torch[:, 0] = 0.5
        mdp2.evaluate(mdp, state, transition)
        mdp2.apply_actions(mdp, state, actions)
        assert targets.tolist() == [[0.5, 1.0]] * 4

        env_reset(mdp, state, scene, transition.observations, all_worlds)
        mdp2.apply_actions(mdp, state, actions)
        assert targets.tolist() == [[0.0, 1.0]] * 4
        assert state.arrays[mdp2.quantities.reached].torch.tolist() == [1.0] * 4


@wp.func
def accumulate_warp(world: int, joint_pos: wp.array2d(dtype=float), total: wp.array(dtype=float), gain: float) -> float:
    total[world] = total[world] + gain * joint_pos[world, 0]
    return total[world]


def accumulate_torch(joint_pos, total, *, gain):
    total.add_(gain * joint_pos[:, 0])
    return total


accumulate = mdp2.Term(torch=accumulate_torch, warp=accumulate_warp, state={"total": mdp2.State()})
"""Sum of ``gain`` times the first joint position over the episode."""


def test_world_configs_share_the_state_of_a_use_they_define_differently():
    """Two world configs give a quantity different params: it is two ops with one state, each in its own worlds,
    which a reward of both configs reads."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=4, device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        for gain in (1.0, 2.0):
            config = mdp2.MDPBuilder(scene.schema)
            quantity = mdp2.Quantity(accumulate, inputs={"joint_pos": robot.joint_pos}, params={"gain": gain})
            config.add_quantity("sum", quantity)
            total = mdp2.term_state("quantities.sum", "total")
            config.add_reward("sum", mdp2.Reward(mdp2.mdp.value, inputs={"value": total}))
            builder.replicate(config, 2)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        assert [op.name for op in mdp.ops[mdp2.Phase.QUANTITIES]] == ["quantities.sum[0]", "quantities.sum[1]"]

        scene.data("robot", "joint_pos").torch.fill_(1.0)
        for _ in range(2):
            mdp2.evaluate(mdp, state, transition)
        assert state.arrays[mdp2.term_state("quantities.sum", "total")].torch.tolist() == [2.0, 2.0, 4.0, 4.0]
        torch.testing.assert_close(
            transition.rewards.torch / mdp.step_dt, torch.tensor([2.0, 2.0, 4.0, 4.0], device=DEVICE)
        )


def add_reset_count_torch(mask, total, *, gain):
    total.add_(10.0 * gain * mask.float())


def torch_accumulate(initial: float) -> mdp2.Term:
    """:data:`accumulate` with Torch hooks only, its state starting at ``initial``, and a reset hook that adds
    ``10 * gain``."""
    hooks = mdp2.Implementation(compute=accumulate_torch, reset=add_reset_count_torch)
    return mdp2.Term(torch=hooks, state={"total": mdp2.State(initial=initial)})


def test_world_configs_keep_python_hooks_in_their_worlds():
    """Torch hooks of a use that world configs define differently, which a Warp MDP also runs over every world, act
    in their own worlds: the state starts at each config's initial value, compute and reset hooks change it in their
    worlds only, and an untimed command resamples in its worlds."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=4, device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        for gain in (1.0, 2.0):
            config = mdp2.MDPBuilder(scene.schema)
            quantity = mdp2.Quantity(
                torch_accumulate(gain), inputs={"joint_pos": robot.joint_pos}, params={"gain": gain}
            )
            config.add_quantity("sum", quantity)
            # Torch-only, so that a Warp MDP runs its hook over every world; the step only sets the configs apart.
            counting = mdp2.Term(
                torch=lambda mask, command, samples, step: count_samples_torch(mask, command, samples),
                state={"samples": mdp2.State()},
            )
            config.add_command("count", mdp2.Command(counting, params={"step": gain}))
            builder.replicate(config, 2)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        total = state.arrays[mdp2.term_state("quantities.sum", "total")].torch

        scene.data("robot", "joint_pos").torch.fill_(1.0)
        mdp2.evaluate(mdp, state, transition)
        assert total.tolist() == [2.0, 2.0, 4.0, 4.0]

        mdp2.reset(mdp, state, ProxyArray(wp.from_torch(torch.tensor([True, False, True, False], device=DEVICE))))
        assert total.tolist() == [12.0, 2.0, 24.0, 4.0]
        assert state.arrays[mdp2.commands.count].torch.tolist() == [1.0, 0.0, 1.0, 0.0]


def test_uses_that_read_each_other_are_reported_as_a_cycle():
    """A quantity that reads the state of an event that reads the quantity cannot be ordered: the only error, also
    in one world config of several."""
    counting = mdp2.Term(torch=lambda mask, value, count: None, state={"count": mdp2.State()})
    schema = PointMassScene(num_worlds=2).schema
    cyclic = make_builder(schema)
    count = mdp2.term_state("events.counting", "count")
    cyclic.add_quantity("mirror", mdp2.Quantity(mdp2.mdp.value, inputs={"value": count}))
    cyclic.add_event("counting", mdp2.Event(counting, inputs={"value": mdp2.quantities.mirror}))
    builder = mdp2.MDPBuilder(schema)
    builder.replicate(cyclic, 1)
    builder.replicate(make_builder(schema), 1)
    with pytest.raises(ValueError) as error:
        builder.validate()
    assert "in a cycle: quantities.mirror, events.counting" in str(error.value)
    assert "unknown field" not in str(error.value) and "time limit" not in str(error.value)


def test_reset_commits_before_events_that_ask_for_it():
    """The scene commits the writes of the earlier reset events before an event that asks for it, and before an event
    that takes the entity they wrote, which may read any of its data. Each commit takes the fields written since the
    last, and the caller's final commit only those written after it."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=2, device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_event("push", mdp2.Event(push_by_adding_velocity, outputs={"joint_vel": robot.joint_vel}))
        scale = mdp2.Event(scale_joint_vel, outputs={"joint_vel": robot.joint_vel}, params={"factor": 3.0}, commit=True)
        builder.add_event("scale", scale)
        seen = []
        record = mdp2.Term(
            torch=lambda mask, robot: seen.append(robot.data("robot", "joint_vel").torch.clone()), capturable=False
        )
        builder.add_event("record", mdp2.Event(record, inputs={"robot": robot}))
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state = mdp.state(scene)
        joint_velocities = scene.data("robot", "joint_vel").torch

        committed = []
        mask = ProxyArray(wp.from_torch(torch.ones(2, dtype=torch.bool, device=DEVICE)))
        commit = lambda writes: committed.append((writes, joint_velocities.clone()))  # noqa: E731
        mdp2.reset(mdp, state, mask, commit=commit)

        assert [writes for writes, _ in committed] == [{robot.joint_vel}, {robot.joint_vel}]
        assert (committed[0][1] == 1.0).all() and (committed[1][1] == 3.0).all()
        assert mdp.final_reset_writes == set() and mdp.reset_writes == {robot.joint_vel}
        assert (joint_velocities == 3.0).all() and (seen[0] == 3.0).all()


record_tip = mdp2.Term(torch=lambda mask, tip: None)
"""An event that reads the tip, a field derived from the joint positions."""


def test_reset_commits_before_events_that_read_derived_fields():
    """A commit is inferred before a reset event that reads a field derived from fields earlier events wrote, and
    nowhere else; an event can opt out."""
    scene = PointMassScene(num_worlds=1, device=DEVICE)
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_event("push", mdp2.Event(push_by_adding_velocity, outputs={"joint_vel": robot.joint_vel}))
    builder.add_event("read_tip_early", mdp2.Event(record_tip, inputs={"tip": robot.tip}))
    builder.add_event("offset", mdp2.Event(reset_joints_by_offset, outputs={"joint_pos": robot.joint_pos}))
    builder.add_event("read_tip", mdp2.Event(record_tip, inputs={"tip": robot.tip}))
    builder.add_event("read_tip_again", mdp2.Event(record_tip, inputs={"tip": robot.tip}))
    builder.add_event("offset_again", mdp2.Event(reset_joints_by_offset, outputs={"joint_pos": robot.joint_pos}))
    builder.add_event("opt_out", mdp2.Event(record_tip, inputs={"tip": robot.tip}, commit=False))
    mdp = builder.finalize(device=DEVICE, backend="torch")

    commits = [step.op.name for step in mdp.plan.reset if step.kind is mdp2.StepKind.COMMIT]
    assert commits == ["events.read_tip"]
    # The commit takes the velocities and positions; only the positions written after it remain for the final one.
    assert [step.writes for step in mdp.plan.reset if step.kind is mdp2.StepKind.COMMIT] == [
        {robot.joint_vel, robot.joint_pos}
    ]
    assert mdp.final_reset_writes == {robot.joint_pos}


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_reset_commits_run_between_graphs_where_the_scene_cannot_capture_them(backend):
    """A scene whose commit a CUDA graph cannot capture, as OvPhysX's, keeps the inferred commits out of the graphs."""
    scene = PointMassScene(num_worlds=1, device=DEVICE)
    builder = mdp2.MDPBuilder(dataclasses.replace(scene.schema, capturable_commit=False))
    builder.add_event("offset", mdp2.Event(reset_joints_by_offset, outputs={"joint_pos": robot.joint_pos}))
    builder.add_event("read_tip", mdp2.Event(record_tip, inputs={"tip": robot.tip}))
    mdp = builder.finalize(device=DEVICE, backend=backend)

    assert [step.capturable for step in mdp.plan.reset if step.kind is mdp2.StepKind.COMMIT] == [False]
    assert not all(launch.capturable for launch in mdp.launches.reset)


def test_entity_outputs_write_every_writable_field_of_the_entity():
    """An event that writes through an entity covers its writable fields: events that read one run after it, the
    scene commits them, and fused wp.func hooks cannot take an entity."""
    schema = PointMassScene(num_worlds=1).schema
    through_robot = mdp2.Event(mdp2.Term(torch=lambda mask, robot: None), outputs={"robot": robot})
    read_joints = mdp2.Event(mdp2.Term(torch=lambda mask, joint_pos: None), inputs={"joint_pos": robot.joint_pos})

    builder = mdp2.MDPBuilder(schema)
    reader = builder.add_event("read_joints", read_joints)
    writer = builder.add_event("through_robot", through_robot)
    with pytest.raises(ValueError, match="'events.read_joints' reads 'robot.joint_pos', so it must run after"):
        builder.validate()
    builder.move_after(reader, writer)
    mdp = builder.finalize(device=DEVICE, backend="torch")
    written = {"robot.joint_pos", "robot.joint_vel", "robot.joint_effort_target"}
    assert {str(selector) for selector in mdp.reset_writes} == written

    builder = mdp2.MDPBuilder(schema)
    builder.add_event("fused", mdp2.Event(push_by_adding_velocity, inputs={"robot": robot}))
    with pytest.raises(ValueError, match="wp.func hooks cannot take scene entities"):
        builder.validate(backend="warp")


@pytest.mark.parametrize("close_above", [True, False])
def test_action_terms_take_their_columns_after_direct_actions(close_above: bool):
    """An action term takes the next columns of the action and writes its outputs, here a binary command that closes
    on either side of its threshold."""
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=2, joint_names=("x", "y"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_action("x", mdp2.DirectAction(robot.joint_effort_target, subset=robot.joints("x"), scale=2.0))
        gripper = mdp2.Action(
            mdp2.mdp.binary_joint_position,
            inputs={"joint_ids": robot.joints("y")},
            outputs={"joint_pos_target": robot.joint_effort_target},
            params={"open_position": -1.0, "close_position": 1.0, "threshold": 0.5, "close_above": close_above},
        )
        builder.add_action("y", gripper)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state = mdp.state(scene)

        actions = torch.tensor([[0.5, 0.9], [-1.0, 0.2]], device=DEVICE)
        mdp2.apply_actions(mdp, state, ProxyArray(wp.from_torch(actions)))
        assert mdp.action_dim == 2
        gripper_targets = [1.0, -1.0] if close_above else [-1.0, 1.0]
        assert scene.data("robot", "joint_effort_target").torch.tolist() == [
            [1.0, gripper_targets[0]],
            [-2.0, gripper_targets[1]],
        ]
        torch.testing.assert_close(state.actions.torch, actions)


def image_scene(num_worlds: int) -> PointMassScene:
    """A point-mass scene with a ``camera`` entity whose ``rgb`` field is a 2x3 image with 3 channels."""
    scene = PointMassScene(num_worlds=num_worlds, device=DEVICE)
    names = {"height": ("0", "1"), "width": ("0", "1", "2"), "rgb_channels": ("0", "1", "2")}
    rgb = mdp2.FieldSchema(("height", "width", "rgb_channels"), wp.uint8)
    camera = mdp2.EntitySchema(names=names, fields={"rgb": rgb})
    scene.schema = dataclasses.replace(scene.schema, entities={**scene.schema.entities, "camera": camera})
    images = torch.arange(num_worlds * 18, device=DEVICE).reshape(num_worlds, 2, 3, 3).to(torch.uint8)
    scene._data["camera"] = {"rgb": ProxyArray(wp.from_torch(images, dtype=wp.uint8))}
    return scene


@wp.func
def _raw_rgb(world: int, row: int, column: int, channel: int, image: wp.array4d(dtype=wp.uint8)) -> wp.uint8:
    return image[world, row, column, channel]


raw_rgb = mdp2.Term(
    torch=lambda image: image, warp=_raw_rgb, shape=("worlds", "height", "width", "rgb_channels"), dtype=wp.uint8
)
"""A camera's ``uint8`` image as it is."""


def test_groups_that_are_not_concatenated_keep_each_term_shape_and_type():
    """A group that is not concatenated gives each term its own buffer, of the term's shape and element type, with
    its history first."""
    camera = mdp2.Entity("camera")
    for backend in ("torch", "warp"):
        scene = image_scene(num_worlds=2)
        task = mdp2.TaskCfg(
            observations={
                "policy": {"joint_pos": mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos})},
                "cameras": mdp2.ObservationGroup(
                    terms={
                        "rgb": mdp2.Observation(raw_rgb, inputs={"image": camera.rgb}),
                        "joint_pos": mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos}),
                        "history": mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos}, history_length=2),
                    },
                    concatenate=False,
                ),
            }
        )
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        scene.data("robot", "joint_pos").torch.copy_(torch.tensor([[1.0], [2.0]]))
        mdp2.evaluate(mdp, state, transition)
        mdp2.observe(mdp, state, transition.observations, transition.done)

        assert dict(mdp.observation_layouts) == {
            "policy": ((1,), wp.float32),
            "cameras/rgb": ((2, 3, 3), wp.uint8),
            "cameras/joint_pos": ((1,), wp.float32),
            "cameras/history": ((2, 1), wp.float32),  # Oldest first
        }
        assert transition.observations["cameras/history"].torch.shape == (2, 2)
        rgb = transition.observations["cameras/rgb"].torch
        assert rgb.dtype == torch.uint8
        assert torch.equal(rgb.view(2, 2, 3, 3), scene.data("camera", "rgb").torch)
        assert transition.observations["cameras/joint_pos"].torch.tolist() == [[1.0], [2.0]]

    # Other types need their own buffer, without processing.
    builder = mdp2.MDPBuilder(image_scene(num_worlds=1).schema)
    builder.add_observation("policy", "rgb", mdp2.Observation(raw_rgb, inputs={"image": camera.rgb}))
    scaled = mdp2.Observation(raw_rgb, inputs={"image": camera.rgb}, scale=2.0)
    builder.add_observation("cameras", "scaled", scaled, settings=mdp2.ObservationGroup(concatenate=False))
    with pytest.raises(ValueError) as error:
        builder.validate()
    for name in ("policy.rgb", "cameras.scaled"):
        assert f"observations.{name}: an observation of type uint8 must be in a group with concatenate=False" in str(
            error.value
        )


def test_shaped_groups_stack_channel_first_frames():
    """A concatenated group with a shape is laid out in it: a channel-first image with a history of two stacks its
    frames, oldest first, each normalized per channel, on both backends. The shape must hold the group's
    values, with each term sharing the shape after its first dimension, and only concatenated groups have one."""
    camera = mdp2.Entity("camera")
    mean, std = (0.25, 0.5, 0.75), (0.5, 1.0, 2.0)
    params = {"mean": mean, "std": std}
    mean_c, std_c = (torch.tensor(values, device=DEVICE)[:, None, None] for values in (mean, std))
    image = mdp2.Observation(mdp2.mdp.image_rgb, inputs={"image": camera.rgb}, params=params, history_length=2)
    for backend in ("torch", "warp"):
        scene = image_scene(num_worlds=2)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(mdp2.TaskCfg(observations={"image": mdp2.ObservationGroup({"rgb": image}, shape=(6, 2, 3))}))
        mdp = builder.finalize(device=DEVICE, backend=backend)
        assert mdp.observation_layouts["image"] == ((6, 2, 3), wp.float32)
        state, transition = mdp.state(scene), mdp.transition()
        frames = []
        for _ in range(2):
            rgb = scene.data("camera", "rgb").torch
            frame = rgb.permute(0, 3, 1, 2).float() / 255.0
            frames.append((frame - mean_c) / std_c)
            mdp2.evaluate(mdp, state, transition)
            mdp2.observe(mdp, state, transition.observations, transition.done)
            rgb.copy_(255 - rgb)
        observed = transition.observations["image"].torch.view(2, 6, 2, 3)
        torch.testing.assert_close(observed, torch.cat(frames, dim=1))

    joint = mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos})
    for shape, message in (((2,), "do not fit its shape"), ((1, 1), "must share the shape")):
        builder = mdp2.MDPBuilder(image_scene(num_worlds=1).schema)
        builder.add_observation("policy", "joint_pos", joint, settings=mdp2.ObservationGroup(shape=shape))
        with pytest.raises(ValueError, match=message):
            builder.validate()
    with pytest.raises(ValueError, match="only a concatenated group"):
        mdp2.MDPBuilder(image_scene(num_worlds=1).schema).add_observation(
            "p", "j", joint, settings=mdp2.ObservationGroup(concatenate=False, shape=(1,))
        )


def test_declarative_task_observation_layout():
    """An inherited policy keeps term order, group settings and per-instance overrides through composition and
    compilation, a group set to None is dropped, and a subclass without ``@configclass`` is rejected rather than
    ignored."""

    @configclass
    class Policy(mdp2.ObservationGroup):
        velocity = mdp2.Observation(joint_vel, inputs={"joint_vel": robot.joint_vel})
        unused = mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos})

    @configclass
    class ExtendedPolicy(Policy):
        unused = None
        position = mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos})
        concatenate = False

    class Forgotten(Policy):
        unused = None

    with pytest.raises(TypeError, match="add @configclass"):
        mdp2.TaskCfg(observations={"policy": Forgotten()}).to_task_cfg()

    @configclass
    class Observations:
        policy: ExtendedPolicy = ExtendedPolicy()
        critic: Policy | None = Policy()

    @configclass
    class Task(mdp2.TaskCfg):
        observations: Observations = Observations()

    task = Task()
    task.observations.policy.velocity.scale = 2.0
    task.observations.critic = None
    scene = PointMassScene(num_worlds=1, device=DEVICE)
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(mdp2.compose(task, mdp2.TaskCfg(terminations={"timeout": mdp2.TimeLimit(1.0)})))
    mdp = builder.finalize(device=DEVICE, backend="torch")
    state, observations = mdp.state(scene), mdp.observations()
    scene.data("robot", "joint_vel").torch.fill_(3.0)
    scene.data("robot", "joint_pos").torch.fill_(4.0)
    mdp2.observe(mdp, state, observations, ProxyArray(wp.ones(1, dtype=wp.bool, device=DEVICE)))
    assert list(observations) == ["policy/velocity", "policy/position"]
    assert observations["policy/velocity"].torch.flatten().tolist() == [6.0]
    assert observations["policy/position"].torch.flatten().tolist() == [4.0]


@pytest.mark.parametrize(
    ("use", "explicit"),
    [
        (
            mdp2.mdp.joint_pos_rel(robot, scale=2.0),
            mdp2.Observation(
                mdp2.mdp.joint_pos_rel,
                inputs={
                    "joint_pos": robot.joint_pos,
                    "default_joint_pos": robot.default_joint_pos,
                    "joint_ids": robot.joints(".*"),
                },
                scale=2.0,
            ),
        ),
        (
            mdp2.mdp.is_alive(weight=0.5),
            mdp2.Reward(mdp2.mdp.is_alive, inputs={"terminated": mdp2.terminated}, weight=0.5),
        ),
        (
            mdp2.mdp.joint_pos_target_l2(robot.joints("a"), 0.3, weight=-1.0),
            mdp2.Reward(
                mdp2.mdp.joint_pos_target_l2,
                inputs={"joint_pos": robot.joint_pos, "joint_ids": robot.joints("a")},
                params={"target": 0.3},
                weight=-1.0,
            ),
        ),
        (
            mdp2.mdp.reset_joints(robot.joints("a"), offset=((0.1, 0.1), (0.0, 0.0))),
            mdp2.Event(
                mdp2.mdp.reset_joints,
                inputs={
                    "default_joint_pos": robot.default_joint_pos,
                    "default_joint_vel": robot.default_joint_vel,
                    "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                    "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                    "joint_ids": robot.joints("a"),
                },
                outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
                params={"offset": ((0.1, 0.1), (0.0, 0.0)), "scale": ((1.0, 1.0), (1.0, 1.0))},
            ),
        ),
    ],
)
def test_typed_terms_bind_as_explicit_uses(use, explicit):
    """Calling a typed term gives the use that binds its inputs explicitly: an entity selects all of its joints, MDP
    fields bind by name, other arguments set the use or the term's params, and an event writes its outputs."""
    assert use == explicit


def test_typed_terms_reject_wrong_selections_and_arguments():
    """A typed term rejects a selection of another dimension, a second selection, and an argument it has no use for."""
    with pytest.raises(ValueError, match="expects joints"):
        mdp2.mdp.joint_vel_l1(robot.bodies(".*"))

    @mdp2.typed_term(torch=lambda root_link_pose_w, root_com_vel_w: root_link_pose_w[:, 2] - root_com_vel_w[:, 2])
    def lift(drone: mdp2.Entity, payload: mdp2.Entity) -> mdp2.Reward: ...

    with pytest.raises(TypeError, match="selects one entity"):
        lift(mdp2.Entity("drone"), mdp2.Entity("payload"))
    with pytest.raises(TypeError, match="unexpected keyword"):
        mdp2.mdp.joint_vel_l1(robot, noise=mdp2.UniformNoise(-1.0, 1.0))


def test_typed_term_signature_holds_the_defaults():
    """The defaults of a typed term's signature apply when its arguments are left out, and to explicit uses."""

    @mdp2.typed_term(torch=lambda joint_vel, threshold: (joint_vel.abs() > threshold).float().sum(-1))
    def fast(entity: mdp2.Entity, threshold: float = 1.0, *, weight: float = 2.0) -> mdp2.Reward: ...

    assert fast(robot) == mdp2.Reward(
        fast, inputs={"joint_vel": robot.joint_vel}, params={"threshold": 1.0}, weight=2.0
    )
    assert fast.params == {"threshold": 1.0}


def test_typed_term_rejects_a_subset_its_hook_ignores():
    """A subset needs a hook that takes the indices of its elements; otherwise the term reads every element."""

    @mdp2.typed_term(torch=lambda joint_vel: joint_vel.abs().sum(-1))
    def speed(joints: mdp2.Entity | mdp2.SubsetSelector) -> mdp2.Reward: ...

    assert speed(robot).inputs == {"joint_vel": robot.joint_vel}
    with pytest.raises(TypeError, match="reads every element"):
        speed(robot.joints("left"))


def test_compose_merges_tasks_in_order():
    """Composed tasks merge term by term in the order of the parts, a later part removes a use by setting it to None,
    a part fills the uses that another leaves MISSING, and two parts that define the same use conflict."""
    event = mdp2.Event(push_by_adding_velocity, outputs={"joint_vel": robot.joint_vel})
    observation = mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos})
    scene_part = mdp2.TaskCfg(events={"place": event}, observations={"policy": {"a": observation}})

    @configclass
    class EventsCfg:
        reset_arm = event
        hold = event
        settle: mdp2.Event = MISSING

    embodiment = mdp2.TaskCfg(events=EventsCfg(), observations={"policy": {"b": observation}})
    task_part = mdp2.TaskCfg(events={"hold": None, "settle": event, "reset_arm": MISSING})
    task = mdp2.compose(scene_part, embodiment, task_part)
    assert list(task.observations["policy"].terms) == ["a", "b"] and task.events["hold"] is None
    milestone = mdp2.Milestone(mdp2.quantities.a)
    assert mdp2.compose(mdp2.sequence(first=milestone)).subtasks["first"] is milestone

    with pytest.raises(ValueError, match=r"leaves \['events.settle'\] MISSING"):
        mdp2.MDPBuilder(PointMassScene(num_worlds=1).schema).add_task(embodiment)

    builder = mdp2.MDPBuilder(PointMassScene(num_worlds=1).schema)
    builder.add_task(task)
    events = [entry.path[1] for entry in builder.schedule() if entry.path[0] == "events"]
    assert events == ["place", "reset_arm", "settle"]

    with pytest.raises(ValueError, match="Tasks 0 and 1 both define 'observations.policy.a'"):
        mdp2.compose(scene_part, scene_part)


@wp.func
def joint_above_warp(world: int, joint_pos: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32)) -> float:
    return wp.where(joint_pos[world, joint_ids[0]] > 0.5, 1.0, 0.0)


joint_above = mdp2.Term(
    torch=lambda joint_pos, joint_ids: (joint_pos[:, joint_ids][:, 0] > 0.5).float(), warp=joint_above_warp
)


def above(*joints: str) -> dict[str, mdp2.Quantity]:
    """Quantities, one per joint, that are one where the joint is above 0.5."""
    return {
        joint: mdp2.Quantity(joint_above, inputs={"joint_pos": robot.joint_pos, "joint_ids": robot.joints(joint)})
        for joint in joints
    }


def run_progress(
    task: mdp2.TaskCfg, joint_values: list, backend: str, capture: bool, num_worlds: int = 1, joints: tuple = ()
):
    """Run a task whose joints, named after its quantities unless given, are set at every step, and return per step
    the fields of every task's progress by name, every other field of the MDP, such as term state, by selector, and
    the rewards, terminations, per-term rewards, and observations."""
    joint_names = joints or tuple(task.quantities)
    scene = PointMassScene(num_worlds=num_worlds, joint_names=joint_names, device=DEVICE)
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(task)
    mdp = builder.finalize(device=DEVICE, backend=backend, diagnostics=True)
    state, transition = mdp.state(scene), mdp.transition()
    actions = ProxyArray(wp.zeros((num_worlds, max(mdp.action_dim, 1)), dtype=wp.float32, device=DEVICE))
    no_worlds = ProxyArray(wp.zeros(num_worlds, dtype=wp.bool, device=DEVICE))  # The steps reset none
    captured = mdp2.CapturedMDP(mdp, state, transition, actions, no_worlds) if capture else None
    env_reset(mdp, state, scene, transition.observations, torch.ones(num_worlds, dtype=torch.bool, device=DEVICE))

    joints = scene.data("robot", "joint_pos").torch
    fields = [key for key in state.arrays if isinstance(key, mdp2.FieldSelector) and not key.scene]
    history = []
    for values in joint_values:
        joints.copy_(torch.tensor(values, device=DEVICE).expand_as(joints))
        if captured is None:
            mdp2.evaluate(mdp, state, transition)
            mdp2.observe(mdp, state, transition.observations, no_worlds)
        else:
            captured.evaluate()
            captured.observe()
        step = {key.field if key.entity == "progress" else str(key): state.arrays[key].torch.clone() for key in fields}
        step["rewards"] = transition.rewards.torch.clone()
        step["reward_terms"] = transition.reward_terms.torch.clone()
        step["terminated"] = transition.terminated.torch.clone()
        step |= {group: values.torch.clone() for group, values in transition.observations.items()}
        history.append(step)
    return mdp, state, history


def check_progress(task: mdp2.TaskCfg, joint_values: list, joints: tuple = ()) -> list[dict[str, torch.Tensor]]:
    """Run a task on both backends, eagerly and captured, check that the four runs agree bitwise, and return one."""
    runs = []
    for backend in ("torch", "warp"):
        for capture in CAPTURES:
            runs.append(run_progress(task, joint_values, backend, capture, joints=joints)[2])
    for run in runs[1:]:
        for expected, actual in zip(runs[0], run):
            for name, value in expected.items():
                assert torch.equal(value, actual[name]), name
    return runs[0]


def test_milestones_count_their_hold_from_the_step_after_the_previous_one():
    """Lift, then upright for 10 steps: the hold starts the step after the lift, and a break restarts it."""
    lift_and_hold = mdp2.compose(
        mdp2.TaskCfg(quantities=above("lifted", "upright")),
        mdp2.sequence(
            lifted=mdp2.Milestone(mdp2.quantities.lifted),
            upright=mdp2.Milestone(mdp2.quantities.upright, hold=10),
        ),
    )
    # Upright from the start; lifted from step 5 (episode steps count from 1).
    steps = [[0.0, 1.0]] * 4 + [[1.0, 1.0]] * 16
    history = check_progress(lift_and_hold, steps)
    done = [int(step["done"].item()) for step in history]
    assert done.index(1) == 14  # Step 15: 10 upright steps after the lift at step 5
    assert history[-1]["lifted.done_at"].item() == 5 and history[-1]["done_at"].item() == 15
    assert history[5]["upright.started_at"].item() == 5 and history[4]["stage"].item() == 1

    # Tipping over at step 10 restarts the count.
    steps = [[0.0, 1.0]] * 4 + [[1.0, 1.0]] * 5 + [[1.0, 0.0]] + [[1.0, 1.0]] * 12
    history = check_progress(lift_and_hold, steps)
    assert [int(step["done"].item()) for step in history].index(1) == 19


def test_sequence_rechecks_the_final_completion_of_its_subtasks():
    """Put in, then close: the second subtask starts the step after the first, even if already satisfied, and the
    task is done only while both still hold; reopening keeps the recorded completion of the first."""
    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("inside", "closed")),
        mdp2.sequence(
            put=mdp2.Milestone(mdp2.quantities.inside, hold=2, final=True),
            close=mdp2.Milestone(mdp2.quantities.closed, final=True),
        ),
    )
    # Closed from the start, inside from step 3: put is done at step 4, close at step 5, and so the task.
    history = check_progress(task, [[0.0, 1.0]] * 2 + [[1.0, 1.0]] * 4)
    final = history[-1]
    assert (final["put.done_at"].item(), final["close.done_at"].item(), final["done_at"].item()) == (4, 5, 5)

    # Taken out again at step 5: close is done, but the task is not, since put no longer holds.
    history = check_progress(task, [[0.0, 1.0]] * 2 + [[1.0, 1.0]] * 2 + [[0.0, 1.0]] * 3)
    final = history[-1]
    assert final["put.done_at"].item() == 4 and final["close.done"].item() and not final["done"].item()


def test_together_requires_some_subtasks_and_scores_the_best():
    """Two of three subtasks: done once two are, scored by the mean of the best two, each a weighted sequence."""

    def sort(joint: str) -> mdp2.TaskCfg:
        return mdp2.sequence(
            grasped=mdp2.Milestone(getattr(mdp2.quantities, joint), score=0.25),
            binned=mdp2.Milestone(getattr(mdp2.quantities, joint), score=0.75),
        )

    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("red", "blue", "green")),
        red=sort("red"),
        blue=sort("blue"),
        green=sort("green"),
        require=2,
    )
    history = check_progress(task, [[1.0, 0.0, 0.0]] * 2 + [[1.0, 1.0, 0.0]])
    assert history[0]["red.score"].item() == 0.25 and history[0]["score"].item() == 0.125
    assert history[1]["red.done"].item() and not history[1]["done"].item()
    assert history[2]["score"].item() == 0.625 and not history[2]["done"].item()


def test_tasks_of_a_sequence_run_their_uses_in_turn():
    """Rewards follow the subtask that ran when the step started, and observations of the same name share their
    columns, written by the subtask that runs, with a history that restarts with it. Terms read the progress."""

    def stage(joint: str, reward: float) -> mdp2.TaskCfg:
        position = mdp2.Observation(
            joint_pos_subset,
            inputs={"joint_pos": robot.joint_pos, "joint_ids": robot.joints(joint)},
            history_length=2,
        )
        return mdp2.TaskCfg(
            rewards={"alive": mdp2.Reward(is_alive, inputs={"joint_pos": robot.joint_pos}, weight=reward)},
            observations={"policy": {"position": position}},
            done=getattr(mdp2.quantities, joint),
        )

    stage_index = mdp2.Observation(mdp2.mdp.one_hot, inputs={"value": mdp2.progress.stage}, params={"size": 2})
    task = mdp2.compose(
        mdp2.TaskCfg(
            quantities=above("reach", "lift"),
            observations={"policy": {"stage": stage_index}},
            terminations={"success": mdp2.Termination(mdp2.mdp.is_true, inputs={"value": mdp2.progress.done})},
        ),
        mdp2.sequence(reach=stage("reach", 1.0), lift=stage("lift", 2.0)),
    )
    history = check_progress(task, [[0.0, 0.25], [1.0, 0.25], [1.0, 0.75]])
    assert [step["terminated"].item() for step in history] == [False, False, True]
    step_dt = 0.02
    rewards = [round(step["rewards"].item() / step_dt, 6) for step in history]
    assert rewards == [1.0, 1.0, 2.0]  # Reach until its step 2 is done, lift from step 3
    # The stage (columns 0-1), then the position of the subtask that runs, with its history (columns 2-3).
    policy = [step["policy"][0].tolist() for step in history]
    assert policy[0] == [1.0, 0.0, 0.0, 0.0]
    assert policy[1] == [0.0, 1.0, 0.25, 0.25]  # Lift's position, its history filled at its start
    assert policy[2] == [0.0, 0.0, 0.25, 0.75]  # The last subtask keeps running once the sequence is done

    mdp, state, _ = run_progress(task, [[0.0, 0.25]], "warp", capture=False)
    position = mdp.spec().observations["policy"][1]
    assert (position.name, position.columns, position.stride, position.history_length) == (
        "position",
        slice(2, 3),
        1,
        2,
    )
    assert dict(position.labels) == {
        "observations.policy.reach.position": ("reach",),
        "observations.policy.lift.position": ("lift",),
    }
    assert mdp.observation_mask(state, "policy").tolist() == [[True] * 4]
    assert "during reach" in mdp.describe()


def rearranged(buffer: torch.Tensor, widths: tuple[int, ...], length: int, settings: mdp2.ObservationGroup):
    """Return a group's buffer in the default layout, term by term and oldest first, in the layout of ``settings``."""
    terms = [term.view(len(buffer), length, -1) for term in buffer.split([width * length for width in widths], dim=1)]
    terms = [term.flip(1) for term in terms] if settings.history_newest_first else terms
    if settings.history_by_step:
        return torch.cat(terms, dim=2).flatten(1)
    return torch.cat([term.flatten(1) for term in terms], dim=1)


def decoded(mdp: mdp2.MDP, buffer: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return each observation's history, oldest first, read from a group's buffer by its columns in the spec."""
    histories = {}
    for columns in mdp.spec().observations["policy"]:
        start, stop = columns.columns.start, columns.columns.stop
        steps = [
            buffer[:, start + k * columns.stride : stop + k * columns.stride] for k in range(columns.history_length)
        ]
        histories[columns.name] = torch.stack(steps[::-1] if columns.newest_first else steps, dim=1)
    return histories


@pytest.mark.parametrize(
    "settings",
    [
        mdp2.ObservationGroup(history_newest_first=True),
        mdp2.ObservationGroup(history_by_step=True),
        mdp2.ObservationGroup(history_by_step=True, history_newest_first=True),
    ],
    ids=["newest_first", "by_step", "by_step_newest_first"],
)
def test_history_settings_rearrange_the_default_layout(settings):
    """Histories by step and newest first are those of the default layout, term by term and oldest first, rearranged:
    on both backends, in the observations and the final observations, in new episodes and in the shared slot of a
    sequence, and as the spec reads them. By step, the history is the first dimension of the group's shape, and the
    terms have the same history length."""
    by_step = settings.history_by_step
    for backend in ("torch", "warp"):
        runs = []
        for group in (mdp2.ObservationGroup(), dataclasses.replace(settings, shape=(3, 3) if by_step else None)):
            scene = PointMassScene(num_worlds=2, joint_names=("x", "y"), device=DEVICE)
            builder = mdp2.MDPBuilder(scene.schema)
            builder.add_action("joint_effort", mdp2.DirectAction(robot.joint_effort_target))
            for name, term in (("joint_pos", joint_pos), ("norm", joint_pos_l2)):
                observation = mdp2.Observation(term, inputs={"joint_pos": robot.joint_pos}, history_length=3)
                builder.add_observation("policy", name, observation, settings=group)
            builder.add_termination("time_out", mdp2.TimeLimit(episode_length_s=1.0))
            mdp = builder.finalize(device=DEVICE, backend=backend, final_observations=True)
            state, transition = mdp.state(scene), mdp.transition()
            env_reset(mdp, state, scene, transition.observations, torch.ones(2, dtype=torch.bool, device=DEVICE))
            steps = []
            for step in range(6):
                if step in (2, 3):  # The worlds time out in turn, and start new episodes
                    state.episode_length.torch[step - 2] = mdp.max_episode_length - 1
                env_step(mdp, state, scene, torch.tensor([[1.0, -0.5], [0.5, 2.0]], device=DEVICE), transition)
                steps.append([transition.observations["policy"].torch.clone()])
                steps[-1].append(transition.final_observations["policy"].torch.clone())
            runs.append((mdp, steps))
        (default, expected), (mdp, actual) = runs
        assert mdp.observation_layouts["policy"][0] == ((3, 3) if by_step else (9,))
        for buffers, defaults in zip(actual, expected):
            for buffer, buffer_default in zip(buffers, defaults):
                assert torch.equal(buffer, rearranged(buffer_default, (2, 1), 3, settings))
                for name, history in decoded(mdp, buffer).items():
                    assert torch.equal(history, decoded(default, buffer_default)[name]), name

    # Reach observes both joints and lift one, so that the slot's other column is zeroed in every step once lift runs.
    def sequence(group: mdp2.ObservationGroup) -> mdp2.TaskCfg:
        def stage(joint: str, *observed: str) -> mdp2.TaskCfg:
            inputs = {"joint_pos": robot.joint_pos, "joint_ids": robot.joints(*observed)}
            position = mdp2.Observation(joint_pos_subset, inputs=inputs, history_length=2)
            observations = {"policy": dataclasses.replace(group, terms={"position": position})}
            return mdp2.TaskCfg(observations=observations, done=getattr(mdp2.quantities, joint))

        inputs, params = {"value": mdp2.progress.stage}, {"size": 2}
        stage_index = mdp2.Observation(mdp2.mdp.one_hot, inputs=inputs, params=params, history_length=2)
        observations = {"policy": dataclasses.replace(group, terms={"stage": stage_index})}
        return mdp2.compose(
            mdp2.TaskCfg(quantities=above("reach", "lift"), observations=observations),
            mdp2.sequence(reach=stage("reach", "reach", "lift"), lift=stage("lift", "lift")),
        )

    joints = [[0.0, 0.25], [1.0, 0.25], [1.0, 0.75], [1.0, 0.5]]
    expected, actual = (
        check_progress(sequence(mdp2.ObservationGroup()), joints),
        check_progress(sequence(settings), joints),
    )
    for step, step_default in zip(actual, expected):
        assert torch.equal(step["policy"], rearranged(step_default["policy"], (2, 2), 2, settings))
    (default, default_state, _), (mdp, state, _) = (
        run_progress(sequence(group), joints, "warp", capture=False) for group in (mdp2.ObservationGroup(), settings)
    )
    mask = rearranged(default.observation_mask(default_state, "policy"), (2, 2), 2, settings)
    assert not mask.all() and torch.equal(mdp.observation_mask(state, "policy"), mask)

    if by_step:
        builder = mdp2.MDPBuilder(PointMassScene(num_worlds=1).schema)
        builder.add_observation(
            "policy", "a", mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos}), settings=settings
        )
        recent = mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos}, history_length=2)
        builder.add_observation("policy", "b", recent, settings=settings)
        with pytest.raises(ValueError, match="must have the same history length"):
            builder.validate()
        with pytest.raises(ValueError, match="only a concatenated group can hold its history by step"):
            builder.add_observation("own", "a", recent, settings=dataclasses.replace(settings, concatenate=False))


def test_tasks_restart_their_state_timers_and_commands_when_they_start():
    """A task of a sequence restarts its term state (to its initial value, or with its reset hook), its timers, and
    its commands when it starts, and its per-term rewards are zero once it stopped."""
    gain = {"joint_pos": robot.joint_pos}

    def stage(joint: str, hooked: bool) -> mdp2.TaskCfg:
        # Uses that the tasks define alike run as one, so the gains differ.
        rewards = {"fused": mdp2.Reward(accumulate, inputs=gain, params={"gain": 2.0 if hooked else 1.0})}
        commands = {}
        if hooked:
            rewards["hooked"] = mdp2.Reward(torch_accumulate(5.0), inputs=gain, params={"gain": 1.0})
            commands["count"] = mdp2.Command(sample_count, resampling_time_range=(0.04, 0.04))
        return mdp2.TaskCfg(rewards=rewards, commands=commands, done=getattr(mdp2.quantities, joint))

    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("a", "b")), mdp2.sequence(first=stage("a", False), second=stage("b", True))
    )
    # The first task is done at step 2, the second runs from step 3.
    history = check_progress(task, [[0.25, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    total = [step[str(mdp2.term_state("rewards.second.fused", "total"))].item() for step in history]
    hooked = [step[str(mdp2.term_state("rewards.second.hooked", "total"))].item() for step in history]
    samples = [step[str(mdp2.term_state("commands.second.count", "samples"))].item() for step in history]
    assert total[2:] == [2.0, 4.0, 6.0]  # Restarted at zero, then twice the first joint at every step
    assert hooked[1:] == [15.0, 16.0, 17.0, 18.0]  # Its initial 5, then its reset hook's 10, at its start
    assert samples == [0.0, 1.0, 1.0, 2.0, 2.0]  # Sampled at its start, then every two steps
    first = [step[str(mdp2.term_state("rewards.first.fused", "total"))].item() for step in history]
    assert first == [0.25, 1.25, 1.25, 1.25, 1.25]
    assert all(step["reward_terms"][0, 0].item() == 0.0 for step in history[2:])


def test_subtasks_read_their_own_fields_by_name():
    """Subtasks written as tasks of their own read their quantities, the state of their uses, and their progress by
    their names, which their prefix keeps apart."""

    def reach(joint: str, gain: float) -> mdp2.TaskCfg:
        inputs = {"joint_pos": robot.joint_pos, "joint_ids": robot.joints(joint)}
        started = mdp2.Observation(episode_length, inputs={"episode_length": mdp2.progress.started_at})
        total = {"command": mdp2.term_state("rewards.held", "total")}
        return mdp2.TaskCfg(
            quantities={
                "reached": mdp2.Quantity(joint_above, inputs=inputs),
                "held": mdp2.Quantity(generated_commands, inputs=total),
            },
            # The gains differ, so that the rewards are not one use of both subtasks.
            rewards={"held": mdp2.Reward(accumulate, inputs={"joint_pos": robot.joint_pos}, params={"gain": gain})},
            observations={"policy": {"started": started}},
            done=mdp2.quantities.reached,
        )

    task = mdp2.sequence(first=reach("a", 1.0), second=reach("b", 2.0))
    history = check_progress(task, [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], joints=("a", "b"))
    assert [step["first.done_at"].item() for step in history] == [-1, 2, 2]
    assert [step["second.done_at"].item() for step in history] == [-1, -1, 3]
    # The step at which the subtask that runs started: the second from step 2.
    assert [step["policy"][0, 0].item() for step in history] == [0.0, 2.0, 2.0]
    # Each subtask's quantity reads the state of its own reward, from the step before.
    assert [step["quantities.second.held"].item() for step in history] == [0.0, 0.0, 0.0]
    assert [step["quantities.first.held"].item() for step in history] == [0.0, 0.0, 1.0]


def test_split_runs_a_sequence_beside_a_plain_task():
    """A split gives a sequence and a plain task their own worlds, and the root's progress is each world's own."""
    sequence = mdp2.sequence(first=mdp2.Milestone(mdp2.quantities.a), second=mdp2.Milestone(mdp2.quantities.b))
    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("a", "b")),
        mdp2.split(staged=sequence, plain=mdp2.TaskCfg(done=mdp2.quantities.b), worlds={"staged": 3, "plain": 1}),
    )
    mdp, _, history = run_progress(task, [[1.0, 1.0], [1.0, 1.0]], "warp", capture=False, num_worlds=4)
    assert [config.worlds for config in mdp.world_configs] == [range(0, 3), range(3, 4)]
    assert history[0]["done"].tolist() == [False] * 3 + [True]
    assert history[1]["done"].tolist() == [True] * 4
    assert history[1]["staged.done"].tolist() == [True] * 3 + [False]


def test_splits_divide_the_same_worlds_and_may_be_steps_of_a_sequence():
    """Two subtasks that split divide the same worlds, each world running the subtask of its share of each, and a step
    of a sequence may split the worlds."""
    a, b = mdp2.Milestone(mdp2.quantities.a), mdp2.Milestone(mdp2.quantities.b)
    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("a", "b")),
        x=mdp2.split(p=a, r=b),
        y=mdp2.split(worlds={"s": 1, "t": 3}, s=a, t=b),
        z=mdp2.sequence(first=a, second=mdp2.split(p=a, r=b)),
    )
    mdp, _, history = run_progress(task, [[1.0, 0.0], [1.0, 0.0]], "warp", capture=False, num_worlds=4)
    assert [config.worlds for config in mdp.world_configs] == [range(0, 1), range(1, 2), range(2, 4)]
    assert history[0]["x.done"].tolist() == [True, True, False, False]
    assert history[0]["y.done"].tolist() == [True, False, False, False]
    # The sequence's second step runs from step 2: on "a" in the first two worlds, on "b" in the others.
    assert history[0]["z.done"].tolist() == [False] * 4
    assert history[1]["z.done"].tolist() == [True, True, False, False]


def test_task_trees_report_errors():
    """A sequence task without a completion, a task with subtasks and a done, a choice that cannot draw, and a tracked
    task that does not run together with others are errors."""
    schema = PointMassScene(num_worlds=2, joint_names=("a",)).schema
    quantities = mdp2.TaskCfg(quantities=above("a"))
    milestone = mdp2.Milestone(mdp2.quantities.a)
    tracked = mdp2.Milestone(mdp2.quantities.a, tracked=True)
    cases = [
        (mdp2.sequence(first=milestone, second=mdp2.TaskCfg()), "needs a completion"),
        (mdp2.TaskCfg(done=mdp2.quantities.a, subtasks={"first": milestone}), "cannot have a done"),
        (mdp2.choice(weights={"first": 0.0, "second": 0.0}, first=milestone, second=milestone), "weight above 0"),
        (mdp2.sequence(first=milestone, second=tracked), "can be tracked"),
        (mdp2.choice(first=milestone, second=tracked), "can be tracked"),
        (mdp2.split(first=milestone, second=tracked), "can be tracked"),
        (tracked, "can be tracked"),
    ]
    for task, message in cases:
        with pytest.raises(ValueError, match=message):
            builder = mdp2.MDPBuilder(schema)
            builder.add_task(mdp2.compose(quantities, task))
            builder.validate()


@wp.func
def scaled_sum_warp(world: int, joint_pos: wp.array2d(dtype=float), gain: float) -> float:
    total = float(0.0)
    for j in range(joint_pos.shape[1]):
        total += joint_pos[world, j]
    return gain * total


scaled_sum = mdp2.Term(torch=lambda joint_pos, *, gain: gain * joint_pos.sum(-1), warp=scaled_sum_warp)


@wp.func
def outside_warp(world: int, joint_pos: wp.array2d(dtype=float), bounds: wp.vec2f) -> bool:
    return joint_pos[world, 0] < bounds[0] or joint_pos[world, 0] > bounds[1]


def outside_torch(joint_pos, *, bounds):
    low, high = bounds
    return (joint_pos[:, 0] < low) | (joint_pos[:, 0] > high)


outside = mdp2.Term(torch=outside_torch, warp=outside_warp)


def test_terms_read_tunables_that_other_terms_declare_by_default():
    """A tunable param of a term's defaults is a field that earlier uses can read, as one that a use declares is."""
    gained = dataclasses.replace(scaled_sum, params={"gain": mdp2.Tunable(2.0)})
    task = mdp2.TaskCfg(
        quantities={
            "gain": mdp2.Quantity(generated_commands, inputs={"command": mdp2.tunable("rewards.scaled", "gain")})
        },
        rewards={"scaled": mdp2.Reward(gained, inputs={"joint_pos": robot.joint_pos})},
    )
    scene = PointMassScene(num_worlds=2, device=DEVICE)
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(task)
    mdp = builder.finalize(device=DEVICE, backend="torch")
    state = mdp.state(scene)
    mdp2.evaluate(mdp, state, mdp.transition())
    assert (state.arrays[mdp2.quantities.gain].torch == 2.0).all()


def test_tunable_values_change_at_resets_or_steps_while_graphs_replay():
    """Tunable params and weights hold one value per world, which terms read as their world's value and observations
    as a field. A tuning waits for each world's next reset, or applies at the next step, also between graph replays,
    and every world counts the tunings it applied. A value that a term writes is not undone by a reset that applies
    another."""
    task = mdp2.TaskCfg(
        observations={
            "policy": {
                "gain": mdp2.Observation(generated_commands, inputs={"command": mdp2.tunable("rewards.scaled", "gain")})
            }
        },
        rewards={
            "scaled": mdp2.Reward(
                scaled_sum,
                inputs={"joint_pos": robot.joint_pos},
                params={"gain": mdp2.Tunable(1.0)},
                weight=mdp2.Tunable(1.0),
            )
        },
        terminations={
            "outside": mdp2.Termination(
                outside, inputs={"joint_pos": robot.joint_pos}, params={"bounds": mdp2.Tunable((-10.0, 10.0))}
            )
        },
    )
    num_worlds = 5  # Not the number of joints, so that a wrong broadcast cannot go unseen
    bounds = mdp2.tunable("terminations.outside", "bounds")

    def run(backend: str, capture: bool) -> list[dict[str, torch.Tensor]]:
        scene = PointMassScene(num_worlds=num_worlds, joint_names=("a", "b", "c"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        mask = ProxyArray(wp.zeros(num_worlds, dtype=wp.bool, device=DEVICE))
        actions = ProxyArray(wp.zeros((num_worlds, 1), dtype=wp.float32, device=DEVICE))
        captured = mdp2.CapturedMDP(mdp, state, transition, actions, mask) if capture else None
        env_reset(mdp, state, scene, transition.observations, torch.ones(num_worlds, dtype=torch.bool, device=DEVICE))
        scene.data("robot", "joint_pos").torch.fill_(0.5)

        tunings = {
            1: [("rewards.scaled.gain", 2.0, [1, 3], "reset")],
            3: [("rewards.scaled.weight", torch.arange(1.0, 6.0, device=DEVICE), None, "step")],
            4: [("terminations.outside.bounds", (-1.0, 0.25), [4], "step")],
        }
        resets = {2: [1]}
        history = []
        for step in range(1, 6):
            if captured is None:
                mdp2.evaluate(mdp, state, transition)
            else:
                captured.evaluate()
            mask.torch.zero_()
            mask.torch[resets.get(step, [])] = True
            if captured is None:
                mdp2.reset(mdp, state, mask)
                mdp2.observe(mdp, state, transition.observations, mask)
            else:
                captured.reset()
                captured.observe()
            history.append(
                {
                    "rewards": transition.rewards.torch.clone(),
                    "terminated": transition.terminated.torch.clone(),
                    "policy": transition.observations["policy"].torch.clone(),
                    "revision": state.revision.torch.clone(),
                    "bounds": state.arrays[bounds].torch.clone(),
                }
            )
            for path, value, worlds, at in tunings.get(step, []):
                mdp2.tune(mdp, state, path, value, worlds, at)
            if step == 1:
                # As an event or a curriculum would: world 1 also has a tuned gain waiting for its reset.
                state.arrays[bounds].torch[1] = torch.tensor([-2.0, 2.0], device=DEVICE)
        return history

    runs = [run(backend, capture) for backend in ("torch", "warp") for capture in CAPTURES]
    for other in runs[1:]:
        for expected, actual in zip(runs[0], other):
            for name in expected:
                assert torch.equal(expected[name], actual[name]), name

    history = runs[0]
    step_dt = 0.02
    rewards = [(step["rewards"] / (step_dt * 1.5)).tolist() for step in history]
    assert rewards[1] == pytest.approx([1.0] * 5)  # Tuned for the next reset: no change yet
    # World 1 reset after step 2 and took the gain of 2; world 3 still waits for its reset.
    assert rewards[2] == pytest.approx([1.0, 2.0, 1.0, 1.0, 1.0])
    assert history[2]["policy"][:, 0].tolist() == [1.0, 2.0, 1.0, 1.0, 1.0]
    assert history[2]["bounds"][1].tolist() == [-2.0, 2.0]
    assert rewards[3] == pytest.approx([1.0, 4.0, 3.0, 4.0, 5.0])  # Weights of 1 to 5 from the next step
    assert history[4]["terminated"].tolist() == [False] * 4 + [True]  # World 4's tighter bounds
    assert history[4]["revision"].tolist() == [1, 2, 1, 1, 2]

    builder = mdp2.MDPBuilder(PointMassScene(num_worlds=2).schema)
    builder.add_task(dataclasses.replace(task, observations={}))
    mdp = builder.finalize(device=DEVICE)
    with pytest.raises(KeyError, match="not tunable: declare it with mdp2.Tunable"):
        mdp2.tune(mdp, mdp.state(PointMassScene(num_worlds=2, device=DEVICE)), "rewards.scaled.std", 1.0)


def test_uses_with_when_run_where_their_field_held_at_the_start_of_the_step():
    """A use with ``when`` follows its field as it was at the start of the step, as rewards follow the task that
    governed the action: it outputs zero while off, and its state and history restart where it turns on. A reset
    prepares it, and a new episode starts with the field's value at the reset. A tunable ``when`` is a switch."""
    inputs = {"joint_pos": robot.joint_pos}
    position = mdp2.Observation(joint_pos, inputs=inputs, history_length=2, when=mdp2.quantities.a)
    task = mdp2.TaskCfg(
        quantities=above("a"),
        observations={"policy": {"position": position}},
        rewards={"gated": mdp2.Reward(accumulate, inputs=inputs, params={"gain": 1.0}, when=mdp2.quantities.a)},
        terminations={
            "switched": mdp2.Termination(
                mdp2.mdp.is_positive, inputs={"value": mdp2.quantities.a}, when=mdp2.Tunable(True)
            )
        },
    )
    flags = [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]  # Joint "a" at each step; joint "b" is 0.25 throughout

    def run(backend: str, capture: bool) -> list[dict[str, torch.Tensor]]:
        scene = PointMassScene(num_worlds=1, joint_names=("b", "a"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task)
        mdp = builder.finalize(device=DEVICE, backend=backend, diagnostics=True)
        state, transition = mdp.state(scene), mdp.transition()
        mask = ProxyArray(wp.ones(1, dtype=wp.bool, device=DEVICE))
        actions = ProxyArray(wp.zeros((1, 1), dtype=wp.float32, device=DEVICE))
        captured = mdp2.CapturedMDP(mdp, state, transition, actions, mask) if capture else None
        env_reset(mdp, state, scene, transition.observations, mask.torch)
        joints = scene.data("robot", "joint_pos").torch
        history = []
        for step, flag in enumerate(flags, start=1):
            joints.copy_(torch.tensor([[0.25, flag]], device=DEVICE))
            if step == 6:
                # A new episode, whose reset sees the joint "a" up.
                mask.torch.fill_(True)
                mdp2.reset(mdp, state, mask) if captured is None else captured.reset()
                mdp2.observe(mdp, state, transition.observations, mask) if captured is None else captured.observe()
                mdp2.tune(mdp, state, "terminations.switched.when", False, at="step")
            mask.torch.fill_(False)  # The step itself starts no episode.
            if captured is None:
                mdp2.evaluate(mdp, state, transition)
                mdp2.observe(mdp, state, transition.observations, mask)
            else:
                captured.evaluate()
                captured.observe()
            total = state.arrays[mdp2.term_state("rewards.gated", "total")].torch
            history.append(
                {
                    "reward": transition.reward_terms.torch[0, 0].clone(),
                    "total": total.clone(),
                    "terminated": transition.terminated.torch.clone(),
                    "policy": transition.observations["policy"].torch.clone(),
                }
            )
        return history

    runs = [run(backend, capture) for backend in ("torch", "warp") for capture in CAPTURES]
    for other in runs[1:]:
        for expected, actual in zip(runs[0], other):
            for name in expected:
                assert torch.equal(expected[name], actual[name]), name

    history = runs[0]
    # Off at the start, on from the step after "a" rose, off from the step after it fell, and restarted when back on.
    assert [round(step["reward"].item() / 0.02, 6) for step in history[:5]] == [0.0, 0.0, 0.25, 0.5, 0.0]
    assert [step["total"].item() for step in history[:5]] == [0.0, 0.0, 0.25, 0.5, 0.5]
    # The observation is zero while off, and its history restarts where it turns on: [b, a] per step of history.
    policy = [step["policy"][0].tolist() for step in history]
    assert policy[0] == [0.0] * 4 and policy[1] == [0.25, 1.0, 0.25, 1.0] and policy[3] == [0.0] * 4
    assert policy[2] == [0.25, 1.0, 0.25, 1.0]
    # The reset saw "a" rise: the new episode's first step runs, with the state the reset restarted.
    assert history[5]["total"].item() == 0.25
    # The termination ran while its switch was on, and stops from the step boundary after it was tuned off.
    assert [step["terminated"].item() for step in history] == [False, True, True, False, False, True, False]

    gate = mdp2.quantities.a
    reset_event = mdp2.Event(push_by_adding_velocity, outputs={"joint_vel": robot.joint_vel}, when=gate)
    errors = {
        "quantities.b": mdp2.TaskCfg(quantities={"b": dataclasses.replace(above("a")["a"], when=gate)}),
        "events.push": mdp2.TaskCfg(events={"push": reset_event}),
        "commands.c": mdp2.TaskCfg(commands={"c": mdp2.Command(uniform_command, when=mdp2.commands.c)}),
    }
    for name, part in errors.items():
        builder = mdp2.MDPBuilder(PointMassScene(num_worlds=1, joint_names=("a",)).schema)
        builder.add_task(mdp2.compose(mdp2.TaskCfg(quantities=above("a")), part))
        with pytest.raises(ValueError, match=f"{name}: (only rewards|when 'commands.c' is written by the use)"):
            builder.validate()


def test_tasks_that_repeat_count_each_time_they_are_done():
    """A task that repeats counts its completions, waits until its completion no longer holds, and then restarts: its
    uses restart, as when a task of a sequence starts, and its ``done`` stays true from the first time."""
    held = mdp2.Reward(accumulate, inputs={"joint_pos": robot.joint_pos}, params={"gain": 1.0})
    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("a")),
        drops=mdp2.TaskCfg(rewards={"held": held}, done=mdp2.quantities.a, repeat=True),
    )
    # Joint "a" rises at steps 2, 5, and 8; joint "b", which the reward sums, is 0.25 throughout.
    steps = [[0.25, a] for a in (0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0)]
    history = check_progress(task, steps, joints=("b", "a"))
    assert [step["drops.count"].item() for step in history] == [0, 1, 1, 1, 2, 2, 2, 3]
    assert history[-1]["drops.done_at"].item() == 2 and history[-1]["done_at"].item() == 2
    assert all(step["done"].item() for step in history[1:])
    # The reward's state restarts at the end of the steps where "a" fell after a completion.
    total = [step[str(mdp2.term_state("rewards.drops.held", "total"))].item() for step in history]
    assert total == [0.25, 0.5, 0.75, 0.0, 0.25, 0.0, 0.25, 0.5]

    # A sequence that repeats restarts its subtasks: each up-then-down cycle counts once.
    cycle = dataclasses.replace(
        mdp2.sequence(up=mdp2.Milestone(mdp2.quantities.a), down=mdp2.Milestone(mdp2.quantities.b)), repeat=True
    )
    task = mdp2.compose(mdp2.TaskCfg(quantities=above("a", "b")), cycle)
    history = check_progress(task, [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert [step["count"].item() for step in history] == [0, 1, 1, 1, 2]
    assert [step["up.done"].item() for step in history] == [True, True, False, True, True]
    assert [step["stage"].item() for step in history] == [1, 2, 0, 1, 2]


def test_tracked_tasks_keep_their_progress_out_of_their_parent():
    """A tracked subtask, such as the drops of an object, counts its completions, but its parent is done and scored
    by the other subtasks alone."""
    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("placed", "dropped")),
        place=mdp2.Milestone(mdp2.quantities.placed),
        drops=mdp2.Milestone(mdp2.quantities.dropped, repeat=True, tracked=True),
    )
    # Dropped at steps 2 and 4, placed at step 5.
    history = check_progress(task, [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert [step["drops.count"].item() for step in history] == [0, 1, 1, 2, 2]
    assert history[-1]["drops.done_at"].item() == 2
    assert [step["score"].item() for step in history] == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert [step["done"].item() for step in history] == [False] * 4 + [True]

    # Done without any drop.
    assert check_progress(task, [[1.0, 0.0]])[0]["done"].item()

    # Arena's dropped object: lifted for 2 steps, then dropped for 2 steps, counted each time, beside the task.
    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("placed", "lifted", "dropped")),
        place=mdp2.Milestone(mdp2.quantities.placed),
        drops=mdp2.sequence(
            lifted=mdp2.Milestone(mdp2.quantities.lifted, hold=2),
            dropped=mdp2.Milestone(mdp2.quantities.dropped, hold=2),
            repeat=True,
            tracked=True,
        ),
    )
    cycle = [[0.0, 1.0, 0.0]] * 2 + [[0.0, 0.0, 1.0]] * 3 + [[0.0, 0.0, 0.0]]
    history = check_progress(task, cycle * 2)
    assert [step["drops.count"].item() for step in history] == [0] * 3 + [1] * 6 + [2] * 3
    assert not any(step["done"].item() or step["score"].item() for step in history)

    # The flags of a sequence cannot silently swallow subtasks of their names.
    with pytest.raises(TypeError, match="cannot name its subtasks"):
        mdp2.sequence(repeat=mdp2.Milestone(mdp2.quantities.lifted))

    # A task whose only completion is tracked has none of its own.
    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("dropped")),
        drops=mdp2.Milestone(mdp2.quantities.dropped, repeat=True, tracked=True),
    )
    history = check_progress(task, [[1.0], [0.0], [1.0]])
    assert [step["drops.count"].item() for step in history] == [1, 1, 2]
    assert not any(step["done"].item() for step in history)


def test_tasks_of_a_sequence_take_their_own_actions():
    """Each task of a sequence writes its actions while it runs. Actions of one name share their columns, so a policy
    keeps its outputs across tasks, and the last actions zero the columns of a task that does not run."""

    def stage(joint: str, actions: dict[str, mdp2.DirectAction]) -> mdp2.TaskCfg:
        return mdp2.TaskCfg(actions=actions, done=getattr(mdp2.quantities, joint))

    effort = mdp2.DirectAction(robot.joint_effort_target, subset=robot.joints("a"))
    grip = mdp2.DirectAction(robot.joint_effort_target, subset=robot.joints("b"))
    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("a", "b")),
        mdp2.sequence(
            reach=stage("a", {"effort": effort}),
            lift=stage("b", {"effort": dataclasses.replace(effort, scale=3.0), "grip": grip}),
        ),
    )

    def run(backend: str, capture: bool) -> list[dict[str, torch.Tensor]]:
        scene = PointMassScene(num_worlds=1, joint_names=("a", "b"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        actions = ProxyArray(wp.from_torch(torch.tensor([[0.5, 0.25]], device=DEVICE)))
        captured = mdp2.CapturedMDP(mdp, state, transition, actions, transition.done) if capture else None
        env_reset(mdp, state, scene, transition.observations, torch.ones(1, dtype=torch.bool, device=DEVICE))
        spec = mdp.spec().actions
        assert [(columns.name, columns.columns) for columns in spec] == [("effort", slice(0, 1)), ("grip", slice(1, 2))]
        assert dict(spec[0].labels) == {"actions.reach.effort": ("a",), "actions.lift.effort": ("a",)}
        assert dict(spec[1].labels) == {"actions.lift.grip": ("b",)}
        history = []
        for joints in ([0.0, 0.0], [1.0, 0.0], [1.0, 0.0]):
            mdp2.apply_actions(mdp, state, actions) if captured is None else captured.apply_actions()
            scene.data("robot", "joint_pos").torch.copy_(torch.tensor([joints], device=DEVICE))
            mdp2.evaluate(mdp, state, transition) if captured is None else captured.evaluate()
            target = scene.data("robot", "joint_effort_target").torch
            history.append({"target": target.clone(), "last": state.actions.torch.clone()})
            history[-1]["mask"] = mdp.action_mask(state).clone()
        return history

    runs = [run(backend, capture) for backend in ("torch", "warp") for capture in CAPTURES]
    for other in runs[1:]:
        for expected, actual in zip(runs[0], other):
            for name in expected:
                assert torch.equal(expected[name], actual[name]), name
    history = runs[0]
    # Reach writes the effort until it is done at step 2; lift scales it by 3 and grips from step 3.
    assert [step["target"][0].tolist() for step in history] == [[0.5, 0.0], [0.5, 0.0], [1.5, 0.25]]
    assert [step["last"][0].tolist() for step in history] == [[0.5, 0.0], [0.5, 0.0], [0.5, 0.25]]
    # The mask is of the next step: lift runs from step 3.
    assert [step["mask"][0].tolist() for step in history] == [[True, False], [True, True], [True, True]]


@wp.func
def count_applications_warp(
    world: int, action: wp.array2d(dtype=float), target: wp.array2d(dtype=float), calls: wp.array(dtype=float)
):
    calls[world] = calls[world] + 1.0
    target[world, 0] = action[world, 0] * calls[world]


def count_applications_torch(action, target, calls, mask):
    assert mask is None  # The action applies in every world
    calls.add_(1.0)
    target[:, 0] = action[:, 0] * calls


count_applications = mdp2.Term(
    torch=count_applications_torch,
    warp=count_applications_warp,
    shape=("worlds", 1),
    state={"calls": mdp2.State(persistent=True)},
)
"""Write the action's column times the number of times the action applied."""


def test_actions_apply_once_per_control_step_or_before_every_physics_step():
    """An action at the control rate applies once per control step, before the physics steps, and one at the physics
    rate before each of them. The actions are stored once."""
    task = mdp2.TaskCfg(
        actions={
            "plan": mdp2.Action(
                count_applications, outputs={"target": robot.joint_effort_target}, rate=mdp2.ActionRate.CONTROL
            ),
            "track": mdp2.DirectAction(robot.joint_effort_target, subset=robot.joints("b"), scale=2.0),
        }
    )
    for backend in ("torch", "warp"):
        for capture in CAPTURES:
            scene = PointMassScene(num_worlds=2, joint_names=("a", "b"), device=DEVICE)
            builder = mdp2.MDPBuilder(scene.schema)
            builder.add_task(task)
            mdp = builder.finalize(device=DEVICE, backend=backend)
            state, transition = mdp.state(scene), mdp.transition()
            actions = ProxyArray(wp.from_torch(torch.tensor([[1.0, 0.5], [2.0, 0.25]], device=DEVICE)))
            captured = mdp2.CapturedMDP(mdp, state, transition, actions, transition.done) if capture else None
            target = scene.data("robot", "joint_effort_target").torch
            tracked = 0
            for _ in range(3):
                mdp2.process_actions(mdp, state, actions) if captured is None else captured.process_actions()
                for _ in range(scene.decimation):
                    target[:, 1] = 0.0  # Cleared after every physics step, so that each must apply it again
                    mdp2.apply_actions(mdp, state, actions) if captured is None else captured.apply_actions()
                    tracked += target[:, 1].tolist() == [1.0, 0.5]
            calls = state.arrays[mdp2.term_state("actions.plan", "calls")].torch
            assert calls.tolist() == [3.0, 3.0] and tracked == 3 * scene.decimation, (backend, capture)
            assert target[:, 0].tolist() == [3.0, 6.0] and torch.equal(state.actions.torch, actions.torch)


def test_action_terms_read_quantities():
    """An action term reads the quantities of its task, here with Torch hooks only, which a Warp MDP also runs."""
    follow = mdp2.Term(
        torch=lambda action, offset, target, mask: target.copy_(action + offset), shape=("worlds", "joints")
    )
    task = mdp2.TaskCfg(
        quantities={"position": mdp2.Quantity(joint_pos, inputs={"joint_pos": robot.joint_pos})},
        actions={
            "follow": mdp2.Action(
                follow, inputs={"offset": mdp2.quantities.position}, outputs={"target": robot.joint_effort_target}
            )
        },
    )
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=2, joint_names=("a", "b"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        scene.data("robot", "joint_pos").torch.fill_(1.0)
        mdp2.evaluate(mdp, state, transition)
        mdp2.apply_actions(mdp, state, ProxyArray(wp.full((2, 2), 0.5, dtype=wp.float32, device=DEVICE)))
        assert scene.data("robot", "joint_effort_target").torch.tolist() == [[1.5, 1.5]] * 2, backend


def set_joint_to_four(mask, joint_pos):
    joint_pos[:, 0] = torch.where(mask, torch.full_like(joint_pos[:, 0], 4.0), joint_pos[:, 0])


def copy_goal(action, goal, target, mask):
    target[:, 0] = goal if mask is None else torch.where(mask, goal, target[:, 0])


def test_quantities_that_only_actions_read_are_computed_again_after_a_reset():
    """A quantity that only an action term reads is computed again in the worlds that reset, so that the first
    action of an episode reads the scene that the reset events wrote, as an observation would."""
    position = mdp2.Term(torch=lambda joint_pos: joint_pos[:, 0].clone())
    goal = mdp2.Quantity(position, inputs={"joint_pos": robot.joint_pos})
    act = mdp2.Action(
        mdp2.Term(torch=copy_goal, shape=("worlds", 1)),
        inputs={"goal": mdp2.quantities.goal},
        outputs={"target": robot.joint_effort_target},
    )
    task = mdp2.TaskCfg(
        quantities={"goal": goal},
        actions={"act": act},
        events={"set": mdp2.Event(mdp2.Term(torch=set_joint_to_four), outputs={"joint_pos": robot.joint_pos})},
    )
    for backend in ("torch", "warp"):
        scene = PointMassScene(num_worlds=2, joint_names=("a",), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task)
        mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp.state(scene), mdp.transition()
        env_reset(mdp, state, scene, transition.observations, torch.ones(2, dtype=torch.bool, device=DEVICE))
        mdp2.apply_actions(mdp, state, ProxyArray(wp.from_torch(torch.zeros(2, mdp.action_dim, device=DEVICE))))
        assert scene.data("robot", "joint_effort_target").torch[:, 0].tolist() == [4.0, 4.0], backend


def test_python_action_hooks_write_only_where_their_action_applies():
    """A Python action hook gets the worlds where its action applies as ``mask``: the task of a choice that no world
    drew writes nowhere. A hook without ``mask``, which would write in every world, is refused."""

    def write(value: float):
        def compute(action, target, mask):
            fill = torch.full_like(target[:, 0], value)
            target[:, 0] = fill if mask is None else torch.where(mask, fill, target[:, 0])

        return compute

    def build(left, right, backend: str):
        def branch(compute) -> mdp2.TaskCfg:
            term = mdp2.Term(torch=compute, shape=("worlds", 1))
            act = mdp2.Action(term, outputs={"target": robot.joint_effort_target})
            return mdp2.TaskCfg(actions={"act": act}, done=mdp2.quantities.a)

        task = mdp2.compose(
            mdp2.TaskCfg(quantities=above("a")),
            pick=mdp2.choice(weights={"left": 1.0, "right": 0.0}, left=branch(left), right=branch(right)),
        )
        scene = PointMassScene(num_worlds=4, joint_names=("a",), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task)
        return scene, builder.finalize(device=DEVICE, backend=backend)

    for backend in ("torch", "warp"):
        scene, mdp = build(write(1.0), write(2.0), backend)
        state, transition = mdp.state(scene), mdp.transition()
        env_reset(mdp, state, scene, transition.observations, torch.ones(4, dtype=torch.bool, device=DEVICE))
        mdp2.apply_actions(mdp, state, ProxyArray(wp.from_torch(torch.zeros(4, mdp.action_dim, device=DEVICE))))
        assert scene.data("robot", "joint_effort_target").torch[:, 0].tolist() == [1.0] * 4, backend

    with pytest.raises(ValueError, match="unexpected keyword argument 'mask'"):
        build(write(1.0), lambda action, target: target.fill_(2.0), "torch")


def test_action_terms_fill_their_cache_at_startup_and_cannot_be_random():
    """An action term's init hook runs at startup, such as to allocate the buffers that its hooks launch into, so that
    no allocation happens in a CUDA graph. Action terms cannot draw random numbers."""

    def init(ctx, *, value):
        ctx.cache["value"] = torch.full((ctx.num_worlds,), value, device=DEVICE)

    def compute(action, target, cache, mask):
        target[:, 0] = cache["value"]

    term = mdp2.Term(torch=compute, shape=("worlds", 1), init=init)
    act = mdp2.Action(term, outputs={"target": robot.joint_effort_target}, params={"value": 3.0})
    scene = PointMassScene(num_worlds=2, joint_names=("a",), device=DEVICE)
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(mdp2.TaskCfg(actions={"act": act}))
    mdp = builder.finalize(device=DEVICE, backend="warp")
    state = mdp.state(scene)
    mdp2.startup(mdp, state)
    mdp2.apply_actions(mdp, state, ProxyArray(wp.from_torch(torch.zeros(2, mdp.action_dim, device=DEVICE))))
    assert scene.data("robot", "joint_effort_target").torch[:, 0].tolist() == [3.0, 3.0]

    random = mdp2.Action(dataclasses.replace(term, random=True), outputs={"target": robot.joint_effort_target})
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(mdp2.TaskCfg(actions={"act": dataclasses.replace(random, params={"value": 3.0})}))
    with pytest.raises(ValueError, match="action terms cannot be random"):
        builder.finalize(device=DEVICE, backend="warp")


def test_differential_ik_matches_mdp1():
    """Compare the native MDP2 action against both MDP1 controllers in the root frame."""
    from isaaclab_experimental.mdp2 import mdp
    from isaaclab_newton.controllers import NewtonDifferentialIKController, NewtonDifferentialIKControllerCfg

    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.utils import math as math_utils

    worlds, joints = 2, 8
    physics_dt = 0.01
    generator = torch.Generator(device=DEVICE).manual_seed(81)

    def sample(*shape):
        return torch.randn(*shape, generator=generator, device=DEVICE)

    selected = [0, 1, 3, 4, 5, 6, 7]
    root_pos, root_rot = sample(worlds, 3), math_utils.normalize(sample(worlds, 4))
    tool_pos, tool_rot = 0.2 * sample(worlds, 3), math_utils.normalize(sample(worlds, 4))
    offset_pos = torch.tensor([0.08, -0.04, 0.13], device=DEVICE).expand(worlds, -1)
    offset_rot = math_utils.normalize(torch.tensor([0.0, 0.2, -0.1, 1.0], device=DEVICE)).expand(worlds, -1)
    inverse_offset_rot = math_utils.quat_inv(offset_rot)
    tool_pos_w, tool_rot_w = math_utils.combine_frame_transforms(root_pos, root_rot, tool_pos, tool_rot)
    body_pos_w, body_rot_w = math_utils.combine_frame_transforms(
        tool_pos_w, tool_rot_w, -math_utils.quat_apply(inverse_offset_rot, offset_pos), inverse_offset_rot
    )

    # Start with a well-conditioned tool Jacobian and express it at the simulated body's origin in world axes.
    jacobian = torch.eye(6, len(selected), device=DEVICE) + 0.12 * sample(worlds, 6, len(selected))
    rotation = math_utils.matrix_from_quat(root_rot)
    angular_w = rotation @ jacobian[:, 3:]
    arm_w = (tool_pos_w - body_pos_w).unsqueeze(-1)
    linear_w = rotation @ jacobian[:, :3] - torch.linalg.cross(angular_w, arm_w, dim=1)
    jacobian_w = sample(worlds, 1, 6, joints)
    jacobian_w[:, 0, :, selected] = torch.cat((linear_w, angular_w), dim=1)
    root_pose = torch.cat((root_pos, root_rot), dim=-1)
    body_pose = torch.stack((root_pose, torch.cat((body_pos_w, body_rot_w), dim=-1)), dim=1)
    q = 0.2 * sample(worlds, joints)
    q[:, 0] = q.new_tensor([0.94, 0.59])
    default_q = 0.35 - q
    limits = torch.tensor([-1.0, 1.0], device=DEVICE).expand(worlds, joints, 2).clone()
    limits[1, 0, 1] = 0.65
    limits[:, selected[-1]] = torch.tensor([-torch.inf, torch.inf], device=DEVICE)
    target = torch.full_like(q, 42.0)
    fields = {
        "root_link_pose_w": (root_pose, mdp2.FieldSchema(dtype=wp.transformf)),
        "body_link_pose_w": (body_pose, mdp2.FieldSchema(("bodies",), wp.transformf)),
        "joint_pos": (q, mdp2.FieldSchema(("joints",))),
        "soft_joint_pos_limits": (limits, mdp2.FieldSchema(("joints",), wp.vec2f)),
        "joint_pos_target": (target, mdp2.FieldSchema(("joints",), writable=True)),
    }

    arrays = {name: ProxyArray(wp.from_torch(value, dtype=spec.dtype)) for name, (value, spec) in fields.items()}
    articulation = SimpleNamespace(
        is_fixed_base=True,
        num_base_dofs=0,
        data=SimpleNamespace(
            body_link_jacobian_w=ProxyArray(wp.from_torch(jacobian_w)),
            default_joint_pos=ProxyArray(wp.from_torch(default_q)),
        ),
    )
    scene = SimpleNamespace(
        schema=mdp2.SceneSchema(
            worlds,
            2 * physics_dt,
            {
                "robot": mdp2.EntitySchema(
                    {
                        "joints": tuple(f"joint_{i}" if i in selected else "other" for i in range(joints)),
                        "bodies": ("base", "hand"),
                    },
                    {name: spec for name, (_, spec) in fields.items()},
                )
            },
        ),
        sim=SimpleNamespace(get_physics_dt=lambda: physics_dt),
        data=lambda _entity, field: arrays[field],
        entity=lambda _name: articulation,
    )
    body_offset = (*offset_pos[0].tolist(), *offset_rot[0].tolist())

    def apply(controller, actions, relative, joint_ids=robot.joints("joint_.*"), **kwargs):
        action = mdp2.Action(
            mdp.differential_ik,
            inputs={
                "robot": robot,
                "joint_ids": joint_ids,
                "body_ids": robot.bodies("hand"),
                "joint_pos": robot.joint_pos,
                "root_link_pose_w": robot.root_link_pose_w,
                "body_link_pose_w": robot.body_link_pose_w,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "episode_length": mdp2.episode_length,
            },
            outputs={"joint_pos_target": robot.joint_pos_target},
            params={
                "controller": controller,
                "action_dim": actions.shape[1],
                "use_relative_mode": relative,
                "body_offset": body_offset,
                "clip_to_soft_joint_limits": True,
                **kwargs,
            },
        )
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(mdp2.TaskCfg(actions={"arm": action}))
        built = builder.finalize(device=DEVICE, backend="warp" if relative else "torch")
        state = built.state(scene)
        mdp2.startup(built, state)
        mdp2.apply_actions(built, state, ProxyArray(wp.from_torch(actions)))

    position_axes = (1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    orientation_weight = (0.8, 0.65, 0.9)
    for method, gains, newton_params in (
        ("dls", {"lambda_val": 0.15}, {"ik_method": "damped_least_squares", "damping": 0.15}),
        ("pinv", {"k_val": 0.7}, {"ik_method": "pseudo_inverse"}),
        (
            "svd",
            {"k_val": 0.8, "min_singular_value": 0.65},
            {"ik_method": "truncated_svd", "truncated_svd_threshold": 0.65},
        ),
        ("trans", {"k_val": 0.6}, {"ik_method": "transpose"}),
        (
            "adaptive_dls",
            {"lambda_min": 0.1, "lambda_max": 0.35, "sigma_thresh": 1.2},
            {
                "ik_method": "adaptive_damping",
                "adaptive_damping_min": 0.1,
                "adaptive_damping_max": 0.35,
                "adaptive_damping_threshold": 1.2,
            },
        ),
    ):
        for command_type, relative in (("pose", True), ("pose", False), ("position", True)):
            avoidance = method == "dls" and command_type == "pose" and relative
            legacy = DifferentialIKControllerCfg(
                command_type=command_type,
                use_relative_mode=relative,
                ik_method=method,
                ik_params=gains,
                orientation_weight=orientation_weight,
                joint_limit_avoidance_gain=0.4 if avoidance else 0.0,
            )
            reference = DifferentialIKController(legacy, worlds, DEVICE)
            width = reference.action_dim
            actions = 0.4 * sample(worlds, width)
            if width == 7:
                actions[0, 3:] = -2.0 * math_utils.normalize(tool_rot[0] + 0.15 * sample(4))
                actions[1, 3:] = 0.0  # The absolute command falls back to the current orientation.
            elif width == 6:
                actions[1, 3:] = 0.0
            scale = (0.5, 0.8, 1.3) + (0.75,) * (width - 3)
            offset = (0.15, -0.12, 0.08) + (0.0,) * (width - 3)
            clip = {"pos_.*": (-0.17, 0.19)}
            command = actions * actions.new_tensor(scale) + actions.new_tensor(offset)
            command[:, :3].clamp_(*clip["pos_.*"])
            if width == 6:
                clip["rot_.*"] = (-0.22, 0.25)
                command[:, 3:].clamp_(*clip["rot_.*"])

            controller = NewtonDifferentialIKControllerCfg(
                bandwidth=gains.get("k_val", 1.0) / physics_dt,
                axis_weight=(1.0, 1.0, 1.0, *orientation_weight) if command_type == "pose" else None,
                use_joint_limit_avoidance=avoidance,
                joint_limit_avoidance_gain=0.4 / physics_dt if avoidance else 0.0,
                joint_limit_avoidance_margin=0.3,
                null_space_axes=position_axes if avoidance else None,
                null_space_damping=0.0 if avoidance else None,
                **({"damping": None} | newton_params),
            )
            if avoidance:
                reference.set_joint_pos_limits(limits[:, selected, 0], limits[:, selected, 1])
            reference.set_command(command, tool_pos, tool_rot)
            expected = q.new_full(q.shape, 42.0)
            expected[:, selected] = reference.compute(tool_pos, tool_rot, jacobian, q[:, selected]).clamp(
                limits[:, selected, 0], limits[:, selected, 1]
            )
            apply(controller, actions, relative, scale=scale, offset=offset, clip=clip)
            # Warp's Jacobi SVD and Torch's solver round differently in float32.
            torch.testing.assert_close(
                target, expected, atol=2e-5, rtol=2e-5, msg=lambda msg: f"{method=} {command_type=} {relative=}\n{msg}"
            )

    posture = NewtonDifferentialIKControllerCfg(
        bandwidth=1.0 / physics_dt,
        damping=0.15,
        axis_weight=position_axes,
        use_null_space_posture_control=True,
        null_space_stiffness=20.0,
        null_space_damping=0.0,
    )
    actions = q.new_zeros(worlds, 3)
    apply(posture, actions, True)
    newton = NewtonDifferentialIKController(posture, worlds, len(selected), DEVICE)
    tool_pose = torch.cat((tool_pos, tool_rot), dim=-1)
    expected = newton.compute(
        tool_pose,
        tool_pose,
        jacobian,
        q[:, selected],
        physics_dt,
        null_space_joint_pos_target=default_q[:, selected],
    ).clamp(limits[:, selected, 0], limits[:, selected, 1])
    torch.testing.assert_close(target[:, selected], expected, atol=2e-5, rtol=2e-5)

    with pytest.raises(ValueError, match="fixed controller gains for bandwidth, null_space_stiffness"):
        apply(dataclasses.replace(posture, bandwidth=None, null_space_stiffness=None), actions, True)
    for action_dim, relative in ((6, False), (7, True), (4, False)):
        with pytest.raises(ValueError, match="Set action_dim=3 for position"):
            apply(posture, q.new_zeros(worlds, action_dim), relative)
    scene.schema.entities["other"] = scene.schema.entities["robot"]
    with pytest.raises(ValueError, match="selectors of the same entity"):
        apply(posture, actions, True, joint_ids=mdp2.Entity("other").joints("joint_.*"))


def test_choice_draws_one_subtask_per_episode_and_world():
    """A choice draws one subtask per world at each reset, by its weights: only that subtask's uses run, the task is
    done once it is, and its ``stage`` is the drawn subtask."""

    def skill(joint: str, reward: float) -> mdp2.TaskCfg:
        alive = mdp2.Reward(is_alive, inputs={"joint_pos": robot.joint_pos}, weight=reward)
        return mdp2.TaskCfg(rewards={"alive": alive}, done=getattr(mdp2.quantities, joint))

    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("a", "b")),
        skills=mdp2.choice(weights={"left": 3.0, "right": 1.0}, left=skill("a", 1.0), right=skill("b", 2.0)),
    )
    runs = []
    for backend in ("torch", "warp"):
        for capture in CAPTURES:
            runs.append(run_progress(task, [[1.0, 0.0]], backend, capture, num_worlds=256)[2][0])
    for run in runs[1:]:
        for name, value in runs[0].items():
            assert torch.equal(value, run[name]), name

    step = runs[0]
    left = step["skills.stage"] == 0
    assert 0.65 < left.float().mean().item() < 0.85
    # The next reset draws again.
    mdp, state, _ = run_progress(task, [[1.0, 0.0]], "warp", False, num_worlds=256)
    mdp2.reset(mdp, state, ProxyArray(wp.ones(256, dtype=wp.bool, device=DEVICE)))
    again = state.arrays[mdp2.progress.skills.stage].torch == 0
    assert not torch.equal(again, left) and 0.65 < again.float().mean().item() < 0.85
    assert torch.equal(step["skills.left.active"], left) and torch.equal(step["skills.right.active"], ~left)
    assert torch.equal(step["done"], left)  # Joint "a" is up, "b" is down
    torch.testing.assert_close(step["rewards"] / 0.02, torch.where(left, 1.0, 2.0))


def test_parts_renamed_to_other_entities_run_together_in_columns_of_their_own():
    """One part, renamed to act on two robots, runs twice as subtasks together: each copy's actions and observations
    get columns of their own, named with the subtask's name."""
    arm = mdp2.TaskCfg(
        actions={"effort": mdp2.DirectAction(robot.joint_effort_target, subset=robot.joints("a", "b"))},
        observations={"policy": {"position": mdp2.Observation(joint_pos, inputs={"joint_pos": robot.joint_pos})}},
    )
    task = mdp2.compose(left=mdp2.rename(arm, robot="left"), right=mdp2.rename(arm, robot="right"))
    scene = PointMassScene(num_worlds=2, joint_names=("a", "b"), device=DEVICE, entities=("left", "right"))
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(task)
    mdp = builder.finalize(device=DEVICE, backend="warp")
    spec = mdp.spec()
    assert [(columns.name, columns.columns) for columns in spec.actions] == [
        ("left.effort", slice(0, 2)),
        ("right.effort", slice(2, 4)),
    ]
    assert [columns.name for columns in spec.observations["policy"]] == ["left.position", "right.position"]

    state = mdp.state(scene)
    actions = torch.tensor([[1.0, 2.0, 3.0, 4.0]] * 2, device=DEVICE)
    mdp2.apply_actions(mdp, state, ProxyArray(wp.from_torch(actions)))
    assert scene.data("left", "joint_effort_target").torch.tolist() == [[1.0, 2.0]] * 2
    assert scene.data("right", "joint_effort_target").torch.tolist() == [[3.0, 4.0]] * 2


@wp.func
def count_successes_warp(world: int, done: wp.array(dtype=wp.bool), total: wp.array(dtype=float)):
    if done[world]:
        total[world] = total[world] + 1.0


count_successes = mdp2.Term(
    torch=lambda mask, done, total: total.add_((mask & done).float()),
    warp=count_successes_warp,
    state={"total": mdp2.State(persistent=True)},
)
"""Count the episodes that ended done, such as a curriculum over milestones."""


def test_start_events_write_the_scene_when_their_task_starts():
    """A start event writes the scene when its task starts: at the reset for the first task of a sequence, at the step
    the next one starts for the others, whose worlds the scene then commits, and at every reset for a task that always
    runs, so that a part can run alone. Reset events see the progress of the episode that ended."""
    push = mdp2.Event(push_by_adding_velocity, outputs={"joint_vel": robot.joint_vel}, mode=mdp2.EventMode.START)
    velocity = mdp2.Observation(joint_vel, inputs={"joint_vel": robot.joint_vel})
    task = mdp2.compose(
        mdp2.TaskCfg(
            quantities=above("a", "b"),
            observations={"policy": {"velocity": velocity}},
            events={"successes": mdp2.Event(count_successes, inputs={"done": mdp2.progress.done})},
        ),
        mdp2.sequence(
            first=mdp2.TaskCfg(events={"push": push}, done=mdp2.quantities.a),
            second=mdp2.TaskCfg(events={"push": push}, done=mdp2.quantities.b),
        ),
    )
    history = check_progress(task, [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    # Pushed at the reset by the first task, then when the second starts, after step 2.
    assert [step["policy"][0].tolist() for step in history] == [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [2.0, 2.0]]

    scene = PointMassScene(num_worlds=2, joint_names=("a", "b"), device=DEVICE)
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(task)
    mdp = builder.finalize(device=DEVICE, backend="warp")
    assert mdp.step_writes == {robot.joint_vel} and robot.joint_vel in mdp.reset_writes
    state, transition = mdp.state(scene), mdp.transition()
    everywhere = torch.ones(2, dtype=torch.bool, device=DEVICE)
    env_reset(mdp, state, scene, transition.observations, everywhere)
    scene.data("robot", "joint_pos").torch.copy_(torch.tensor([[1.0, 1.0], [0.0, 0.0]], device=DEVICE))
    for _ in range(2):  # The first world finishes both tasks
        mdp2.evaluate(mdp, state, transition)
    env_reset(mdp, state, scene, transition.observations, everywhere)
    assert state.arrays[mdp2.term_state("events.successes", "total")].torch.tolist() == [1.0, 0.0]

    alone = mdp2.TaskCfg(events={"push": push}, observations={"policy": {"velocity": velocity}})
    history = check_progress(mdp2.compose(mdp2.TaskCfg(quantities=above("a")), alone), [[0.0], [1.0]])
    assert [step["policy"][0].tolist() for step in history] == [[1.0], [1.0]]  # Pushed at the reset only

    # Alone, a start event also runs after the progress restarts: it sees none of the episode that ended.
    count = mdp2.Event(count_successes, inputs={"done": mdp2.progress.done}, mode=mdp2.EventMode.START)
    counted = mdp2.TaskCfg(quantities=above("a"), events={"count": count}, done=mdp2.quantities.a)
    mdp, state, _ = run_progress(counted, [[1.0]], "warp", False)
    mdp2.reset(mdp, state, ProxyArray(wp.ones(1, dtype=wp.bool, device=DEVICE)))
    assert state.arrays[mdp2.term_state("events.count", "total")].torch.tolist() == [0.0]


fill_level = mdp2.Term(
    torch=lambda mask, level: None,
    init=lambda ctx, value: ctx.state["level"].fill_(value),
    state={"level": mdp2.State(persistent=True)},
)
"""Keep a level, such as a difficulty, that its init hook fills with ``value``."""


def test_migrate_runs_init_hooks_only_for_new_uses_and_params():
    """Migrating to an MDP keeps the state of the uses it had with the same params, also those that their world
    configs give different params, and runs the init hooks of the others."""

    def task(hard: float) -> mdp2.TaskCfg:
        def level(value: float) -> mdp2.TaskCfg:
            return mdp2.TaskCfg(events={"level": mdp2.Event(fill_level, params={"value": value})})

        return mdp2.split(easy=level(1.0), hard=level(hard))

    scene = PointMassScene(num_worlds=2, joint_names=("a",), device=DEVICE)
    mdps = []
    for hard in (2.0, 2.0, 3.0):
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task(hard))
        mdp = builder.finalize(device=DEVICE, backend="torch")
        mdps.append((mdp, mdp.state(scene)))
    level = mdp2.term_state("events.level", "level")
    mdps[0][1].arrays[level].torch.fill_(5.0)  # Changed while running, as by a curriculum
    mdp2.migrate(*mdps[0], *mdps[1])
    assert mdps[1][1].arrays[level].torch.tolist() == [5.0, 5.0]
    mdp2.migrate(*mdps[1], *mdps[2])
    assert mdps[2][1].arrays[level].torch.tolist() == [3.0, 3.0]  # The changed params ran the init hook


def test_variations_draw_record_and_replay_values():
    """Variations draw a value per world at every reset, write it to the scene, and hold it in a recorded quantity:
    uniformly within a tunable range, from a weighted choice, or replayed in the order of the resets."""
    joints = robot.joints
    task = mdp2.compose(
        mdp2.mdp.variation("open", robot.joint_pos, joints("a"), mdp2.mdp.Uniform(0.25, 0.75)),
        mdp2.mdp.variation(
            "pick", robot.joint_pos, joints("b"), mdp2.mdp.Choice((0.1, 0.2, 0.3), weights=(1.0, 0.0, 1.0))
        ),
        mdp2.mdp.variation("replay", robot.joint_pos, joints("c"), mdp2.mdp.Replay((1.0, 2.0, 3.0))),
    )

    def run(backend: str, capture: bool) -> list[torch.Tensor]:
        scene = PointMassScene(num_worlds=4, joint_names=("a", "b", "c"), device=DEVICE)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task)
        mdp_ = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp_.state(scene), mdp_.transition()
        mask = ProxyArray(wp.ones(4, dtype=wp.bool, device=DEVICE))
        actions = ProxyArray(wp.zeros((4, 1), dtype=wp.float32, device=DEVICE))
        captured = mdp2.CapturedMDP(mdp_, state, transition, actions, mask) if capture else None
        mdp2.startup(mdp_, state)
        history = []
        for resets in ([0, 1, 2, 3], [1, 3], [0, 1, 2, 3]):
            mask.torch.zero_()
            mask.torch[resets] = True
            mdp2.reset(mdp_, state, mask) if captured is None else captured.reset()
            mdp2.evaluate(mdp_, state, transition) if captured is None else captured.evaluate()
            values = [state.arrays[getattr(mdp2.quantities, name)].torch for name in ("open", "pick", "replay")]
            history.append(torch.stack([scene.data("robot", "joint_pos").torch, torch.stack(values, 1)]).clone())
            mdp2.tune(mdp_, state, "events.open.low", 1.0)
            mdp2.tune(mdp_, state, "events.open.high", 1.0)
        # Replay counts the rows taken modulo the table, so that the count stays exact in float32.
        assert state.arrays[mdp2.term_state("events.replay", "taken")].torch.item() == 10 % 3
        assert [op.name for op in mdp_.ops[mdp2.Phase.QUANTITIES] if op.record] == [
            "quantities.open",
            "quantities.pick",
            "quantities.replay",
            "quantities.replay_row",
        ]
        return history

    runs = [run(backend, capture) for backend in ("torch", "warp") for capture in CAPTURES]
    for other in runs[1:]:
        for expected, actual in zip(runs[0], other):
            assert torch.equal(expected, actual)
    first, second, third = runs[0]
    joint_pos, recorded = first
    assert torch.equal(joint_pos, recorded)  # The quantities hold the drawn values
    assert ((joint_pos[:, 0] >= 0.25) & (joint_pos[:, 0] < 0.75)).all()
    assert ((joint_pos[:, 1] - 0.1).abs() < 1e-6).logical_or((joint_pos[:, 1] - 0.3).abs() < 1e-6).all()
    assert joint_pos[:, 2].tolist() == [1.0, 2.0, 3.0, 1.0]
    # Worlds 1 and 3 reset again: they replay the next rows, and take the tuned range of the next reset.
    assert second[0][:, 2].tolist() == [1.0, 2.0, 3.0, 3.0]
    assert (
        second[0][[1, 3], 0].tolist() == [1.0, 1.0] and second[0][[0, 2], 0].tolist() == joint_pos[[0, 2], 0].tolist()
    )
    assert third[0][:, 2].tolist() == [1.0, 2.0, 3.0, 1.0]


class ContactScene:
    """A scene with an ``object`` whose contact sensor is filtered by a destination: its normal forces, and its root
    velocity."""

    def __init__(self, num_worlds: int):
        fields = {
            "normal_force_matrix_w": mdp2.FieldSchema(("bodies", "filters"), wp.vec3f),
            "root_com_vel_w": mdp2.FieldSchema((), wp.spatial_vectorf),
        }
        names = {"bodies": ("cube",), "filters": ("0",)}
        entities = {"object": mdp2.EntitySchema(names=names, fields=fields)}
        self.schema = mdp2.SceneSchema(num_worlds=num_worlds, step_dt=0.02, entities=entities)
        self.forces = ProxyArray(wp.zeros((num_worlds, 1, 1), dtype=wp.vec3f, device=DEVICE))
        self.velocity = ProxyArray(wp.zeros(num_worlds, dtype=wp.spatial_vectorf, device=DEVICE))

    def data(self, entity: str, field: str) -> ProxyArray:
        return self.forces if field == "normal_force_matrix_w" else self.velocity

    def entity(self, name: str) -> "ContactScene":
        return self

    def commit(self, mask: wp.array, fields: Collection[mdp2.FieldSelector]) -> None:
        """Nothing to commit."""


def test_resting_on_needs_an_upward_contact_force_and_a_still_object():
    """An object rests on its destination where the destination pushes it up, within the cone, hard enough, and the
    object is still."""
    obj = mdp2.Entity("object")
    rest = mdp2.Quantity(
        mdp2.mdp.resting_on,
        inputs={
            "normal_force_matrix_w": obj.normal_force_matrix_w,
            "body_ids": obj.bodies("cube"),
            "root_com_vel_w": obj.root_com_vel_w,
        },
        params={"filter_index": 0, "min_force": 0.1, "min_cos": math.cos(math.pi / 4), "max_speed": 0.003},
    )
    # Resting; too light; pushed sideways; moving.
    forces = [[0.0, 0.0, 1.0], [0.0, 0.0, 0.05], [1.0, 0.0, 0.5], [0.0, 0.0, 1.0]]
    speeds = [0.0, 0.0, 0.0, 0.01]
    for backend in ("torch", "warp"):
        scene = ContactScene(num_worlds=4)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(mdp2.TaskCfg(quantities={"rest": rest}))
        mdp_ = builder.finalize(device=DEVICE, backend=backend)
        state, transition = mdp_.state(scene), mdp_.transition()
        scene.forces.torch.copy_(torch.tensor(forces, device=DEVICE).view(4, 1, 1, 3))
        scene.velocity.torch[:, 0] = torch.tensor(speeds, device=DEVICE)
        mdp2.evaluate(mdp_, state, transition)
        assert state.arrays[mdp2.quantities.rest].torch.tolist() == [1.0, 0.0, 0.0, 0.0], backend


def test_uses_that_tasks_of_a_sequence_define_alike_run_as_one():
    """Uses that tasks of a sequence define alike are one op that runs while any of them runs: its state and
    observation history carry on from one task to the next. A use of all the tasks is one of the sequence itself.
    Uses that differ stay apart and restart."""
    inputs = {"joint_pos": robot.joint_pos}
    position = mdp2.Observation(joint_pos, inputs=inputs, history_length=2)

    def stage(joint: str, shared: float, weight: float) -> mdp2.TaskCfg:
        rewards = {
            "shared": mdp2.Reward(accumulate, inputs=inputs, params={"gain": 1.0}, weight=shared),
            "own": mdp2.Reward(accumulate, inputs=inputs, params={"gain": 1.0}, weight=weight),
        }
        # Reads the state of its own shared reward, which may be the one that it shares with another task.
        total = mdp2.Quantity(generated_commands, inputs={"command": mdp2.term_state("rewards.shared", "total")})
        return mdp2.TaskCfg(
            rewards=rewards,
            quantities={"total": total},
            observations={"policy": {"position": position}},
            done=getattr(mdp2.quantities, joint),
        )

    task = mdp2.compose(
        mdp2.TaskCfg(quantities=above("a", "b")),
        mdp2.sequence(first=stage("a", 1.0, 1.0), second=stage("b", 1.0, 2.0), third=stage("a", 3.0, 3.0)),
    )
    # The first task is done at step 2, the second at step 3, so the third runs from step 4.
    history = check_progress(task, [[0.25, 0.0], [1.0, 0.0], [0.5, 1.0], [0.75, 0.0]])
    mdp_, _, _ = run_progress(task, [[0.0, 0.0]], "warp", capture=False)
    ops = {op.name: op for op in mdp_.ops[mdp2.Phase.REWARDS]}
    assert list(ops) == [
        "rewards.first.shared",
        "rewards.first.own",
        "rewards.second.own",
        "rewards.third.shared",
        "rewards.third.own",
    ]
    assert ops["rewards.first.shared"].stages == ("first", "second")
    # The position is one observation of all three tasks: one of the sequence, the root here.
    position_op = mdp_.ops[mdp2.Phase.OBSERVATIONS][0]
    assert len(mdp_.ops[mdp2.Phase.OBSERVATIONS]) == 1 and position_op.stage is None and not position_op.stages

    def total(use: str) -> list[float]:
        return [step[str(mdp2.term_state(use, "total"))].item() for step in history]

    assert total("rewards.first.shared") == [0.25, 1.25, 1.75, 1.75]  # Carries on into the second task, not the third
    # The second task's quantity reads the shared state, from the step before.
    assert [step["quantities.second.total"].item() for step in history] == [0.0, 0.25, 1.25, 1.75]
    assert total("rewards.second.own") == [0.0, 0.0, 0.5, 0.5]  # Restarted when the second task started
    # The history of joint "a" carries on through all the tasks: [a, b] for the step before, then this step.
    assert [step["policy"][0].tolist() for step in history[2:]] == [[1.0, 0.0, 0.5, 1.0], [0.5, 1.0, 0.75, 0.0]]


def external_mdp(backend: str, **uses) -> tuple:
    """Return a point-mass MDP of two worlds with the given uses, its scene, state, transition, and external workers."""
    scene = PointMassScene(2)
    uses.setdefault("actions", {"joint_effort": mdp2.DirectAction(robot.joint_effort_target, scale=2.0)})
    task = mdp2.TaskCfg(terminations={"time_out": mdp2.TimeLimit(episode_length_s=10.0)}, **uses)
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(task)
    mdp = builder.finalize(device="cpu", backend=backend)
    state = mdp.state(scene)
    mdp2.startup(mdp, state)
    transition = mdp.transition()
    idle = []
    workers = mdp2.external_workers(mdp, state, idle=lambda: idle.append(1))
    env_reset(mdp, state, scene, transition.observations, torch.ones(2, dtype=torch.bool))
    return mdp, scene, state, transition, workers, idle


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_external_observation_waits_for_the_result_of_its_step(backend):
    """A waiting observation is computed off the step, from the action, the state its step reached, and the episode
    length, which tells a model such as a world model the worlds that start an episode. Its start, compute and close
    run in its worker, so that the close cannot run while a compute does."""
    threads = {}

    def frames(action, joint_pos, episode_length):
        threads["compute"] = threading.current_thread()
        return torch.stack([2.0 * joint_pos, action + episode_length[:, None]], dim=1)

    term = mdp2.ExternalTerm(
        compute=frames,
        start=lambda: threads.update(start=threading.current_thread()),
        close=lambda: threads.update(close=threading.current_thread()),
    )
    term = dataclasses.replace(term, shape=("worlds", 2, "joints"))
    inputs = {"action": mdp2.last_action, "joint_pos": robot.joint_pos, "episode_length": mdp2.episode_length}
    observations = {"policy": {"model": mdp2.Observation(term, inputs=inputs)}}
    mdp, scene, state, transition, workers, _ = external_mdp(backend, observations=observations)
    try:
        for step in range(1, 4):
            actions = torch.ones(2, 1)
            for worker in workers:
                worker.sync(actions)
            env_step(mdp, state, scene, actions, transition)
            joint_pos = scene.data("robot", "joint_pos").torch
            expected = torch.cat([2.0 * joint_pos, torch.full((2, 1), 1.0 + step)], dim=1)
            assert joint_pos.abs().min() > 0 and torch.equal(transition.observations["policy"].torch, expected)
    finally:
        for worker in workers:
            worker.shutdown()
    assert not workers[0]._thread.is_alive()
    assert threads == dict.fromkeys(("compute", "start", "close"), workers[0]._thread)


def test_external_observation_holds_and_drops_results_of_ended_episodes():
    """A holding observation keeps stepping with its last result, and a world that reset drops the result of a request
    from its last episode."""
    release = threading.Event()

    def compute(joint_pos):
        release.wait()
        return joint_pos + 1.0

    term = mdp2.ExternalTerm(compute=compute, shape=("worlds", "joints"), on_missing=mdp2.OnMissing.HOLD)
    observations = {"policy": {"model": mdp2.Observation(term, inputs={"joint_pos": robot.joint_pos})}}
    mdp, scene, state, transition, workers, _ = external_mdp("torch", observations=observations)
    (worker,) = workers
    actions = torch.ones(2, 1)
    try:
        for _ in range(2):  # The worker is busy with the request of the first step: the steps go on with zeros
            worker.sync(actions)
            env_step(mdp, state, scene, actions, transition)
            assert (transition.observations["policy"].torch == 0.0).all()
        requested = 1.0  # The request copied the state before the first step
        env_reset(mdp, state, scene, transition.observations, torch.tensor([True, False]))
        release.set()
        deadline = time.monotonic() + 10.0
        while not transition.observations["policy"].torch.any() and time.monotonic() < deadline:
            worker.sync(actions)  # Takes the first result once the worker has it
            env_step(mdp, state, scene, actions, transition)
        assert transition.observations["policy"].torch.flatten().tolist() == [0.0, requested]
    finally:
        release.set()
        worker.shutdown()


def test_external_action_gives_the_columns_of_the_actions_it_names():
    """An external action polled in the stepping thread waits where the step starts, while the caller's idle work runs,
    and its result replaces the columns of the action it names, which that action scales as it does a policy's. Its
    compute gets copies of its inputs, and a wait past its timeout raises."""
    frames = iter([None, None, torch.full((2, 1), 3.0)])

    def poll(joint_pos):
        joint_pos.fill_(7.0)  # Its copy
        return next(frames, None)

    device = mdp2.ExternalTerm(compute=poll, shape=("worlds", 0), executor=mdp2.Executor.INLINE, timeout=0.05)
    teleop = mdp2.Action(device, inputs={"joint_pos": robot.joint_pos}, outputs={"effort": mdp2.actions.joint_effort})
    effort = mdp2.DirectAction(robot.joint_effort_target, scale=2.0)
    mdp, scene, state, transition, (worker,), idle = external_mdp(
        "torch", actions={"joint_effort": effort, "teleop": teleop}
    )
    actions = torch.zeros(2, mdp.action_dim)
    worker.sync(actions)
    assert len(idle) == 2  # The frames without a result
    assert (scene.data("robot", "joint_pos").torch != 7.0).all()
    env_step(mdp, state, scene, actions, transition)
    assert (state.actions.torch == 3.0).all()
    assert (scene.data("robot", "joint_effort_target").torch == 6.0).all()
    with pytest.raises(TimeoutError, match="waited more than"):
        worker.sync(actions)

    # A result of the right size but another shape, such as a channels-last image, raises instead of being reshaped.
    flipped = mdp2.ExternalTerm(compute=lambda: torch.zeros(1, 2), shape=("worlds", 0), executor=mdp2.Executor.INLINE)
    flipped = mdp2.Action(flipped, outputs={"effort": mdp2.actions.joint_effort})
    _, _, _, _, (worker,), _ = external_mdp("torch", actions={"joint_effort": effort, "teleop": flipped})
    with pytest.raises(ValueError, match=r"returned shape \(1, 2\), expected \(2, 1\)"):
        worker.sync(actions)

    # The task says which actions an external action gives: one that does not is rejected with the task, and so is
    # a second one that gives the same action.
    other = mdp2.Action(device, outputs={"effort": mdp2.actions.joint_effort})
    for outputs, match in (
        ({"effort": robot.joint_effort_target}, "actions.teleop: an external action"),
        ({"effort": mdp2.actions.typo}, "actions.teleop: .*gives the columns"),
        ({"effort": mdp2.actions.joint_effort}, "already gives the columns of action 'joint_effort'"),
    ):
        builder = mdp2.MDPBuilder(PointMassScene(2).schema)
        teleop = mdp2.Action(device, outputs=outputs)
        builder.add_task(mdp2.TaskCfg(actions={"joint_effort": effort, "other": other, "teleop": teleop}))
        with pytest.raises(ValueError, match=match):
            builder.finalize(device="cpu", backend="torch")


def test_external_action_holds_the_callers_columns_until_it_has_a_result():
    """A holding external action leaves the action as the caller gave it in the worlds without a result of their
    episode: before its first result, and after a reset."""
    results = iter([None, torch.full((2, 1), 3.0)])
    term = mdp2.ExternalTerm(
        compute=lambda: next(results, None),
        shape=("worlds", 0),
        on_missing=mdp2.OnMissing.HOLD,
        executor=mdp2.Executor.INLINE,
    )
    teleop = mdp2.Action(term, outputs={"effort": mdp2.actions.joint_effort})
    effort = mdp2.DirectAction(robot.joint_effort_target, scale=2.0)
    mdp, scene, state, transition, (worker,), _ = external_mdp(
        "torch", actions={"joint_effort": effort, "teleop": teleop}
    )
    given = []
    for step in range(3):
        if step == 2:
            env_reset(mdp, state, scene, transition.observations, torch.tensor([True, False]))
        actions = torch.ones(2, 1)
        worker.sync(actions)
        given.append(actions.flatten().tolist())
    assert given == [[1.0, 1.0], [3.0, 3.0], [1.0, 3.0]]


def test_external_term_waits_only_where_it_runs_and_for_its_own_request():
    """A waiting term that runs in no world does not wait, so that a device without a frame does not block the steps
    before its turn; and a wait that follows one that timed out returns the result of its own request."""
    release = threading.Event()

    def compute(joint_pos):
        if not release.is_set():
            release.wait()
        return joint_pos.clone()

    term = mdp2.ExternalTerm(compute=compute, shape=("worlds", "joints"), timeout=0.05)
    gated = mdp2.Observation(term, inputs={"joint_pos": robot.joint_pos}, when=mdp2.Tunable(False))
    mdp, scene, state, transition, (worker,), _ = external_mdp("torch", observations={"policy": {"model": gated}})
    actions = torch.ones(2, 1)
    try:
        env_step(mdp, state, scene, actions, transition)  # Off in every world: it would time out
        assert worker._thread is None
        with pytest.raises(TimeoutError):
            worker.wait()
        stale = scene.data("robot", "joint_pos").torch.clone()
        scene.data("robot", "joint_pos").torch.add_(1.0)
        release.set()  # The first request now returns, with the state it was asked with
        worker.wait()
        assert torch.equal(worker.value, stale + 1.0)
    finally:
        release.set()
        worker.shutdown()
