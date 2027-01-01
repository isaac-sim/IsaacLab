# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for resetting MDP2 tasks to stored reset states, on an analytic scene."""

import functools
import pickle
from collections.abc import Collection
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.envs.reset import BetaSamplingScoreCfg, ResetStateSamplerCfg
from isaaclab.utils.warp import ProxyArray

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

robot, target, scene_entity = mdp2.Entity("robot"), mdp2.Entity("object"), mdp2.Entity("scene")
outputs = {"joint_pos": robot.joint_pos, "object_pose_w": target.root_link_pose_w}


class Scene:
    """A robot with one joint, an object pose, and environment origins one meter apart along x."""

    def __init__(self, num_worlds: int):
        joints = mdp2.FieldSchema(("joints",), writable=True)
        self.schema = mdp2.SceneSchema(
            num_worlds=num_worlds,
            step_dt=0.02,
            entities={
                "robot": mdp2.EntitySchema(names={"joints": ("x",)}, fields={"joint_pos": joints}),
                "object": mdp2.EntitySchema(
                    names={}, fields={"root_link_pose_w": mdp2.FieldSchema((), wp.transformf, writable=True)}
                ),
                "scene": mdp2.EntitySchema(names={}, fields={"env_origins": mdp2.FieldSchema((), wp.vec3f)}),
            },
        )
        origins = np.zeros((num_worlds, 3), dtype=np.float32)
        origins[:, 0] = np.arange(num_worlds)
        identity = np.tile(np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32), (num_worlds, 1))
        self._data = {
            ("robot", "joint_pos"): ProxyArray(wp.zeros((num_worlds, 1), dtype=wp.float32, device=DEVICE)),
            ("object", "root_link_pose_w"): ProxyArray(wp.array(identity, dtype=wp.transformf, device=DEVICE)),
            ("scene", "env_origins"): ProxyArray(wp.array(origins, dtype=wp.vec3f, device=DEVICE)),
        }

    def data(self, entity: str, field: str) -> ProxyArray:
        return self._data[entity, field]

    def entity(self, name: str):
        return self

    def commit(self, mask: wp.array, fields: Collection[mdp2.FieldSelector]) -> None:
        """Nothing to commit: the fields are the simulation state."""

    def reset(self, mask: wp.array) -> None:
        """Nothing to reset: the scene keeps no state beyond its fields."""


@wp.func
def _draw(world: int, joint_pos: wp.array2d(dtype=float), object_pose_w: wp.array(dtype=wp.transformf), rng: wp.int32):
    joint_pos[world, 0] = wp.randf(wp.rand_init(rng, 0), -1.0, 1.0)
    position = wp.vec3(wp.randf(wp.rand_init(rng, 1), -1.0, 1.0), 0.0, 0.0)
    object_pose_w[world] = wp.transformf(position, wp.quat_identity())


# Generator tasks compile with Warp only.
draw = mdp2.Term(warp=_draw, random=True)


@wp.func
def _outside(world: int, joint_pos: wp.array2d(dtype=float)) -> bool:
    return wp.abs(joint_pos[world, 0]) > 0.5


outside = mdp2.Term(warp=_outside)


@wp.func
def _positive(world: int, joint_pos: wp.array2d(dtype=float)) -> float:
    return wp.where(joint_pos[world, 0] > 0.0, 1.0, 0.0)


positive = mdp2.Term(torch=lambda joint_pos: (joint_pos[:, 0] > 0.0).float(), warp=_positive)


@wp.func
def _always(world: int, joint_pos: wp.array2d(dtype=float)) -> bool:
    return True


always = mdp2.Term(torch=lambda joint_pos: torch.ones_like(joint_pos[:, 0], dtype=torch.bool), warp=_always)

RESET_STATE_GENERATOR = mdp2.TaskCfg(
    events={"draw": mdp2.Event(draw, outputs=outputs)},
    terminations={"outside": mdp2.Termination(outside, inputs={"joint_pos": robot.joint_pos})},
)


ENDED = {"terminated": mdp2.terminated, "time_out": mdp2.time_out}
CREDITED = {"succeeded": mdp2.quantities.success, **ENDED}


def build(
    scene: Scene, backend: str = "warp", worlds: int | None = None, ends: bool = True, **params
) -> tuple[mdp2.MDP, mdp2.MDPState]:
    """Build a task whose only reset event resets to stored states, credited by whether the joint ended positive,
    in the first ``worlds`` worlds if given. With ``ends``, every step times out, so that each step ends the
    episodes."""
    inputs = params.pop("inputs", CREDITED)
    resets = mdp2.TaskCfg(
        events={"reset": mdp2.Event(mdp.reset_to_states, inputs=inputs, outputs=outputs, params=params)}
    )
    if worlds is not None:
        resets = mdp2.split(worlds={"a": worlds, "b": scene.schema.num_worlds - worlds}, a=resets, b=mdp2.TaskCfg())
    task = mdp2.compose(
        mdp2.TaskCfg(
            quantities={"success": mdp2.Quantity(positive, inputs={"joint_pos": robot.joint_pos})},
            terminations={"end": mdp2.Termination(always, inputs={"joint_pos": robot.joint_pos}, time_out=True)}
            if ends
            else {},
        ),
        resets,
    )
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(task)
    task_mdp = builder.finalize(device=DEVICE, backend=backend)
    state = task_mdp.state(scene, seed=3)
    mdp2.startup(task_mdp, state)
    return task_mdp, state


def reset(task_mdp, state, mask) -> None:
    mdp2.reset(task_mdp, state, ProxyArray.from_torch(torch.tensor(mask, device=DEVICE)))


def joint_pos(scene: Scene) -> torch.Tensor:
    return scene.data("robot", "joint_pos").torch[:, 0]


def test_generator_gives_each_world_valid_states():
    scene = Scene(num_worlds=8)
    task_mdp, state = build(scene, source=mdp.FromTask(RESET_STATE_GENERATOR, num_states=4))
    reset_states = mdp.get_reset_states(state)

    stored = reset_states.states["joint_pos"][..., 0].cpu()
    assert stored.shape == (8, 4) and (stored.abs() <= 0.5).all()

    reset(task_mdp, state, [True] * 8)
    slots = reset_states.started_from.cpu()
    assert torch.equal(joint_pos(scene).cpu(), stored[torch.arange(8), slots])  # each world draws its own states


class SteppedScene(Scene):
    """A scene whose physics moves the joint by 0.1 in each of two physics steps of a control step, after the actions
    apply."""

    physics_steps = 2

    def simulate(self, before_physics=None) -> None:
        for _ in range(self.physics_steps):
            if before_physics is not None:
                before_physics()
            self.data("robot", "joint_pos").torch.add_(0.1)


def test_generators_that_step_reject_states_that_end_at_any_step():
    """With steps, the harvested states are those after the steps, and a termination at any step rejects one: the
    joint starts in [-1, 1], moves by 0.2 per step, and must stay within 0.5."""
    scene = SteppedScene(num_worlds=64)
    task_mdp, state = build(scene, source=mdp.FromTask(RESET_STATE_GENERATOR, num_states=32, steps=3))
    stored = mdp.get_reset_states(state).states["joint_pos"].cpu()
    # Started within [-0.5, -0.1], so that every step stayed within 0.5; a check of the last step only would also keep
    # those that started below -0.5.
    assert stored.min() >= 0.1 - 1e-5 and stored.max() <= 0.5 + 1e-5


@wp.func
def _draw_object(world: int, object_pose_w: wp.array(dtype=wp.transformf), rng: wp.int32):
    position = wp.vec3(wp.randf(wp.rand_init(rng, 0), -1.0, 1.0), 0.0, 0.0)
    object_pose_w[world] = wp.transformf(position, wp.quat_identity())


def test_states_are_generated_in_the_scene_that_the_startup_events_set_up():
    """The generator runs after the task's startup events and their commit, such as randomized materials: it keeps
    the joint position that a startup event set."""
    generator = mdp2.TaskCfg(
        events={
            "draw": mdp2.Event(
                mdp2.Term(warp=_draw_object, random=True), outputs={"object_pose_w": target.root_link_pose_w}
            )
        },
    )
    scene = Scene(num_worlds=8)
    commits = []
    scene.commit = lambda mask, fields: commits.append(set(fields))
    set_up = mdp2.Event(
        mdp2.Term(torch=lambda mask, joint_pos: joint_pos.fill_(0.25)),
        mode=mdp2.EventMode.STARTUP,
        outputs={"joint_pos": robot.joint_pos},
    )
    source = mdp.FromTask(generator, num_states=4)
    resets = mdp2.TaskCfg(
        events={
            "set_up": set_up,
            "reset": mdp2.Event(mdp.reset_to_states, inputs=ENDED, outputs=outputs, params={"source": source}),
        }
    )
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(resets)
    task_mdp = builder.finalize(device=DEVICE, backend="warp")
    state = task_mdp.state(scene, seed=3)
    mdp2.startup(task_mdp, state, functools.partial(scene.commit, None))

    assert commits[0] == {robot.joint_pos}  # The task's startup commit, before the generator's rolls
    stored = mdp.get_reset_states(state).states["joint_pos"]
    torch.testing.assert_close(stored.cpu(), torch.full((8, 4, 1), 0.25))


def test_shared_states_restore_poses_relative_to_each_world_origin():
    scene = Scene(num_worlds=4)
    poses = torch.tensor([[0.1, 0.2, 0.3, 0, 0, 0, 1], [-0.1, 0.0, 0.5, 0, 0, 0, 1]], device=DEVICE)
    states = {"joint_pos": torch.tensor([[0.25], [-0.25]], device=DEVICE), "object_pose_w": poses}
    task_mdp, state = build(
        scene,
        source=mdp.FromTensors(states),
        shared=True,
        inputs={**CREDITED, "env_origins": scene_entity.env_origins},
    )
    reset(task_mdp, state, [True] * 4)

    slot = mdp.get_reset_states(state).started_from
    origins = scene.data("scene", "env_origins").torch
    torch.testing.assert_close(scene.data("object", "root_link_pose_w").torch[:, :3], poses[slot, :3] + origins)
    torch.testing.assert_close(scene.data("robot", "joint_pos").torch, states["joint_pos"][slot])


def test_strata_draw_each_category_equally_often():
    """Shared states sorted into strata by an output, as MDP1's AlphaNIST reset sorts them by object: the strata are
    drawn equally often however many states each holds, and each one's states evenly."""
    scene = Scene(num_worlds=4096)
    states = {
        "joint_pos": torch.tensor([[0.0], [0.0], [0.0], [1.0]], device=DEVICE),
        "object_pose_w": torch.tensor([[0, 0, 0, 0, 0, 0, 1]] * 4, dtype=torch.float32, device=DEVICE),
    }
    task_mdp, state = build(
        scene,
        source=mdp.FromTensors(states),
        shared=True,
        strata={"joint_pos": 2},
        inputs={**CREDITED, "env_origins": scene_entity.env_origins},
    )
    reset_states = mdp.get_reset_states(state)
    torch.testing.assert_close(reset_states.stratum_probabilities.cpu(), torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(reset_states.probabilities.cpu(), torch.tensor([1 / 6, 1 / 6, 1 / 6, 1 / 2]))
    reset(task_mdp, state, [True] * 4096)
    drawn = torch.bincount(reset_states.started_from, minlength=4).float() / 4096
    torch.testing.assert_close(drawn.cpu(), torch.tensor([1 / 6, 1 / 6, 1 / 6, 1 / 2]), atol=0.03, rtol=0.0)


@wp.func
def _draw_category(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    object_pose_w: wp.array(dtype=wp.transformf),
    rng: wp.int32,
    first: int,
    count: int,
):
    """Draw a category in ``[first, first + count)`` as the joint position, and a position along x."""
    category = first + wp.min(int(wp.randf(wp.rand_init(rng, 0)) * float(count)), count - 1)
    joint_pos[world, 0] = float(category)
    position = wp.vec3(wp.randf(wp.rand_init(rng, 1), -1.0, 1.0), 0.0, 0.0)
    object_pose_w[world] = wp.transformf(position, wp.quat_identity())


draw_category = mdp2.Term(warp=_draw_category, random=True)


@wp.func
def _rare(world: int, joint_pos: wp.array2d(dtype=float), object_pose_w: wp.array(dtype=wp.transformf)) -> bool:
    """Reject category 3, except where the object lies far along x."""
    return joint_pos[world, 0] == 3.0 and wp.transform_get_translation(object_pose_w[world])[0] < 0.9


rare = mdp2.Term(warp=_rare)


def category_generator(first: int = 0, count: int = 4) -> mdp2.TaskCfg:
    return mdp2.TaskCfg(
        events={"draw": mdp2.Event(draw_category, outputs=outputs, params={"first": first, "count": count})},
        terminations={
            "rare": mdp2.Termination(
                rare, inputs={"joint_pos": robot.joint_pos, "object_pose_w": target.root_link_pose_w}
            )
        },
    )


def build_shared(scene: Scene, source, **params):
    return build(
        scene, source=source, shared=True, inputs={**CREDITED, "env_origins": scene_entity.env_origins}, **params
    )


def test_stratified_generation_shares_the_states_evenly_over_the_strata():
    """As MDP1's AlphaNIST reset collects them: each stratum gets an even share of distinct states however rarely the
    generator proposes valid ones in it, and the rest go to the sparsest strata."""
    scene = Scene(num_worlds=64)
    source = mdp.FromTask(category_generator(), num_states=22, strata={"joint_pos": 4})
    task_mdp, state = build_shared(scene, source)
    stored = mdp.get_reset_states(state).states
    categories = stored["joint_pos"][:, 0].long()
    assert categories.tolist() == sorted(categories.tolist())
    counts = torch.bincount(categories, minlength=4)
    assert counts.sum() == 22 and counts.min() >= 5 and counts.max() <= 6
    assert len(torch.unique(torch.cat([stored["joint_pos"], stored["object_pose_w"]], dim=1), dim=0)) == 22

    # A budget of proposals per stratum leaves the rare one short, and the others fill its share.
    source = mdp.FromTask(category_generator(), num_states=22, strata={"joint_pos": 4}, max_attempts_per_stratum=16)
    task_mdp, state = build_shared(Scene(num_worlds=64), source)
    counts = torch.bincount(mdp.get_reset_states(state).states["joint_pos"][:, 0].long(), minlength=4)
    assert counts.sum() == 22 and counts[3] < 5 and counts[:3].min() >= 6


def test_stratified_generation_fails_for_a_stratum_without_valid_states():
    source = mdp.FromTask(category_generator(0, 3), num_states=8, strata={"joint_pos": 4}, max_rolls=20)
    with pytest.raises(RuntimeError, match="1 of 4 strata empty"):
        build_shared(Scene(num_worlds=16), source)


def test_sources_concatenate_and_strata_balance_across_them():
    """Two generators, such as two reset strategies, each harvest their states; the states balance over all."""
    scene = Scene(num_worlds=32)
    source = mdp.FromSources(
        [
            mdp.FromTask(category_generator(), num_states=8, strata={"joint_pos": 4}),
            mdp.FromTask(category_generator(0, 3), num_states=6),
        ]
    )
    task_mdp, state = build_shared(scene, source, strata={"joint_pos": 4})
    reset_states = mdp.get_reset_states(state)
    categories = reset_states.states["joint_pos"][:, 0].long()
    assert categories[:8].tolist() == [0, 0, 1, 1, 2, 2, 3, 3] and categories[8:].max() < 3
    torch.testing.assert_close(reset_states.stratum_probabilities.cpu(), torch.full((4,), 0.25))


def test_grouped_states_come_from_and_credit_the_worlds_of_each_group():
    """As MDP1's lift reset per object: the worlds of a group draw from one set of states, generated in their worlds,
    and share its success statistics."""
    scene = Scene(num_worlds=8)
    sampler = ResetStateSamplerCfg(history_length=8, scores=[BetaSamplingScoreCfg(target=1.0)])
    task_mdp, state = build(
        scene,
        source=mdp.FromTask(RESET_STATE_GENERATOR, num_states=4),
        groups=lambda ctx: torch.arange(ctx.num_worlds) % 2,
        sampler=sampler,
        inputs={**CREDITED, "env_origins": scene_entity.env_origins},
    )
    reset_states = mdp.get_reset_states(state)
    stored = reset_states.states["joint_pos"][..., 0]
    assert stored.shape == (2, 4) and (stored.abs() <= 0.5).all()

    transition = task_mdp.transition()
    for _ in range(4):
        reset(task_mdp, state, [True] * 8)
        mdp2.evaluate(task_mdp, state, transition)
    group, slots = torch.arange(8, device=DEVICE) % 2, reset_states.started_from
    torch.testing.assert_close(joint_pos(scene), stored[group, slots])
    origins = scene.data("scene", "env_origins").torch
    poses = scene.data("object", "root_link_pose_w").torch[:, :3] - origins
    torch.testing.assert_close(poses, reset_states.states["object_pose_w"][group, slots, :3])
    # Each group's four worlds credit its reset_states: three ended episodes each.
    assert reset_states.episode_counts.shape == (2, 4) and reset_states.episode_counts.sum(dim=1).tolist() == [12, 12]


def test_outcomes_are_credited_to_the_state_each_episode_started_from():
    scene = Scene(num_worlds=16)
    states = {
        "joint_pos": torch.tensor([[0.5], [-0.5]], device=DEVICE),
        "object_pose_w": torch.tensor([[0, 0, 0, 0, 0, 0, 1]] * 2, dtype=torch.float32, device=DEVICE),
    }
    sampler = ResetStateSamplerCfg(history_length=8, scores=[BetaSamplingScoreCfg(target=1.0)])
    inputs = {**CREDITED, "env_origins": scene_entity.env_origins}
    task_mdp, state = build(scene, source=mdp.FromTensors(states), shared=True, sampler=sampler, inputs=inputs)
    transition = task_mdp.transition()
    for _ in range(6):
        reset(task_mdp, state, [True] * 16)
        mdp2.evaluate(task_mdp, state, transition)  # success: the restored joint position is positive

    reset_states = mdp.get_reset_states(state)
    np.testing.assert_allclose(reset_states.success_rate.cpu().numpy(), [1.0, 0.0])
    assert reset_states.episode_counts.sum() == 5 * 16  # the first reset has no episode to credit

    # Only ended episodes are credited: the last step's, but not the new one reset again before a step.
    for _ in range(2):
        reset(task_mdp, state, [True] * 16)
        assert reset_states.episode_counts.sum() == 6 * 16

    # Nor episodes that stepped without ending, reset by hand.
    task_mdp, state = build(
        scene, source=mdp.FromTensors(states), shared=True, sampler=sampler, inputs=inputs, ends=False
    )
    for _ in range(2):
        reset(task_mdp, state, [True] * 16)
        mdp2.evaluate(task_mdp, state, task_mdp.transition())
    assert mdp.get_reset_states(state).episode_counts.sum() == 0


def test_recorded_visited_states_restore_when_pinned():
    scene = Scene(num_worlds=2)
    sampler = ResetStateSamplerCfg(history_length=4, scores=[BetaSamplingScoreCfg(target=0.5)])
    record = mdp.RecordVisited(num_states=2, probability=1.0)
    inputs = {**CREDITED, "record_if": mdp2.quantities.success}
    source = mdp.FromTask(RESET_STATE_GENERATOR, num_states=2)
    task_mdp, state = build(scene, source=source, sampler=sampler, record=record, inputs=inputs)
    reset_states, transition = mdp.get_reset_states(state), task_mdp.transition()
    filled = reset_states.states["joint_pos"][:, :2].clone()
    assert torch.equal(reset_states.states["joint_pos"][:, 2:], filled)  # recorded slots start as copies

    # Only world 1 visits a successful state, which is recorded into its first recorded slot with a fresh prior.
    joint_pos(scene).copy_(torch.tensor([-0.3, 0.7], device=DEVICE))
    mdp2.evaluate(task_mdp, state, transition)
    stored = reset_states.states["joint_pos"][..., 0]
    assert torch.equal(stored[0], filled[0, :, 0].repeat(2)) and stored[1, 2] == 0.7
    assert reset_states.episode_counts[1, 2] == 0 and reset_states.success_rate[1, 2] == 0.5

    # Pinning resets world 1 to the recorded state; world 0 draws from its own states.
    reset_states.pin(torch.tensor([-1, 2]))
    joint_pos(scene).fill_(9.0)
    reset(task_mdp, state, [True, True])
    assert joint_pos(scene)[1] == 0.7 and joint_pos(scene)[0] in filled[0]
    assert reset_states.started_from.tolist()[1] == 2

    # Recording over the slot the episode started from drops that episode's credit.
    joint_pos(scene).copy_(torch.tensor([0.1, 0.2], device=DEVICE))
    mdp2.evaluate(task_mdp, state, transition)  # world 1 records into slot 3
    mdp2.evaluate(task_mdp, state, transition)  # then over slot 2
    reset_states.unpin()
    reset(task_mdp, state, [False, True])
    assert reset_states.episode_counts[1, 2] == 0 and (reset_states.states["joint_pos"][1, 2:, 0] == 0.2).all()


def test_default_resets_keep_the_earlier_events_and_are_not_credited():
    scene = Scene(num_worlds=4)
    task_mdp, state = build(
        scene, source=mdp.FromTask(RESET_STATE_GENERATOR, num_states=8), default_reset_probability=1.0
    )
    reset_states = mdp.get_reset_states(state)
    joint_pos(scene).fill_(9.0)
    for _ in range(2):
        reset(task_mdp, state, [True] * 4)
    assert (
        (joint_pos(scene) == 9.0).all()
        and (reset_states.started_from == -1).all()
        and reset_states.episode_counts.sum() == 0
    )

    reset_states.pin(torch.tensor([5, -1, -1, -1]))  # a pin overrides the default reset
    reset(task_mdp, state, [True] * 4)
    assert joint_pos(scene)[0] == reset_states.states["joint_pos"][0, 5, 0] and (joint_pos(scene)[1:] == 9.0).all()

    reset_states.pin(torch.tensor([99, -1, -1, -1]))  # a slot out of range leaves the reset unchanged
    joint_pos(scene).fill_(9.0)
    reset(task_mdp, state, [True] * 4)
    assert (joint_pos(scene) == 9.0).all() and reset_states.started_from[0] == -1


def test_saved_states_load_in_later_runs_with_the_same_worlds(tmp_path):
    scene = Scene(num_worlds=4)
    _, state = build(scene, source=mdp.FromTask(RESET_STATE_GENERATOR, num_states=3))
    path = tmp_path / "reset_states.pt"
    mdp.get_reset_states(state).save(path)

    _, loaded = build(Scene(num_worlds=4), source=mdp.FromFile(path))
    for name, value in mdp.get_reset_states(state).states.items():
        assert torch.equal(mdp.get_reset_states(loaded).states[name], value)
    with pytest.raises(ValueError, match="holds reset states of 4 worlds"):
        build(Scene(num_worlds=2), source=mdp.FromFile(path))

    # Groups keep the labels they were numbered from, such as the object each world spawned.
    inputs = {"succeeded": mdp2.quantities.success, "env_origins": scene_entity.env_origins}

    def grouped(source, labels):
        return build(Scene(num_worlds=4), source=source, groups=lambda ctx: torch.tensor(labels), inputs=inputs)

    _, state = grouped(mdp.FromTask(RESET_STATE_GENERATOR, num_states=3), [5, 5, 7, 7])
    mdp.get_reset_states(state).save(path)
    grouped(mdp.FromFile(path), [5, 5, 7, 7])
    with pytest.raises(ValueError, match="other groups"):
        grouped(mdp.FromFile(path), [5, 5, 8, 8])

    # States saved per world have no labels, which no labeled groups match.
    _, state = build(Scene(num_worlds=4), source=mdp.FromTask(RESET_STATE_GENERATOR, num_states=3))
    mdp.get_reset_states(state).save(path)
    with pytest.raises(ValueError, match="other groups"):
        grouped(mdp.FromFile(path), [5, 6, 7, 8])


def test_saved_states_reject_unsafe_objects(tmp_path, monkeypatch):
    # A pickled object in a reset states file is rejected, even when the environment allows full unpickling.
    path = tmp_path / "reset_states.pt"
    torch.save({"states": {}, "groups": None, "labels": functools.partial(print)}, path)
    monkeypatch.delenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", raising=False)
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    ctx = SimpleNamespace(rng=SimpleNamespace(device="cpu"), cache={})
    with pytest.raises(pickle.UnpicklingError):
        mdp.FromFile(path)(ctx, None)


@wp.func
def _sample_goal(world: int, command: wp.array(dtype=float), rng: wp.int32):
    command[world] = wp.randf(wp.rand_init(rng, 0), 1.0, 2.0)


def _sample_goal_torch(mask, command, rng):
    command.copy_(torch.where(mask, mdp2.uniform(rng, 1.0, 2.0), command))


sample_goal = mdp2.Term(torch=_sample_goal_torch, warp=_sample_goal, random=True)


def test_backends_and_graph_replay_restore_and_record_the_same_states():
    runs = []
    for backend, capture in (("torch", False), ("warp", False), ("warp", True)):
        if capture and not DEVICE.startswith("cuda"):
            continue
        scene = Scene(num_worlds=32)
        task_mdp, state = build(
            scene,
            backend,
            source=mdp.FromTask(RESET_STATE_GENERATOR, num_states=8),
            sampler=ResetStateSamplerCfg(history_length=4, scores=[BetaSamplingScoreCfg(target=0.5)]),
            default_reset_probability=0.25,
            record=mdp.RecordVisited(num_states=4, probability=0.5),
            inputs=CREDITED,
        )
        reset_states = mdp.get_reset_states(state)
        mask = ProxyArray(wp.zeros(32, dtype=wp.bool, device=DEVICE))
        transition = task_mdp.transition()
        actions = ProxyArray(wp.zeros((32, 0), dtype=wp.float32, device=DEVICE))
        captured = mdp2.CapturedMDP(task_mdp, state, transition, actions, mask) if capture else None
        generator = torch.Generator(device=DEVICE).manual_seed(0)
        history = []
        for step in range(12):
            mask.torch.copy_(torch.rand(32, device=DEVICE, generator=generator) < 0.5)
            joint_pos(scene).add_(0.01)  # the worlds move, so that records differ from the generated states
            if step == 6:
                reset_states.pin(torch.arange(32, device=DEVICE) % 12 - 4)
            else:
                reset_states.unpin()
            if captured is None:
                mdp2.reset(task_mdp, state, mask)
                mdp2.evaluate(task_mdp, state, transition)
            else:
                captured.reset()
                captured.evaluate()
            history.append(torch.cat([joint_pos(scene), reset_states.states["joint_pos"].flatten()]))
        runs.append(torch.stack(history))
    assert not torch.equal(runs[0][-1, 32:], runs[0][0, 32:])  # the worlds recorded states
    for run in runs[1:]:
        assert torch.equal(run, runs[0])


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"source": mdp.FromTensors({"joint_pos": torch.zeros(2, 1, 1)})}, "but the event writes"),
        *[
            (
                {"source": mdp.FromTensors({"joint_pos": value, "object_pose_w": torch.zeros(2, 1, 7)})},
                "joint_pos must be finite",
            )
            for value in (
                torch.full((2, 1, 1), torch.nan),
                torch.zeros(2, 1, 1, dtype=torch.float64),
                torch.zeros(2, 1, 2),
            )
        ],
        ({"source": mdp.FromTask(RESET_STATE_GENERATOR, num_states=2), "shared": True}, "need the env_origins input"),
        (
            {
                "source": mdp.FromTask(RESET_STATE_GENERATOR, num_states=2),
                "sampler": ResetStateSamplerCfg(scores=[]),
                "inputs": {"succeeded": mdp2.quantities.success},
            },
            "the terminated and time_out inputs",
        ),
        (
            {
                "source": mdp.FromTask(RESET_STATE_GENERATOR, num_states=2),
                "sampler": ResetStateSamplerCfg(scores=[BetaSamplingScoreCfg(target=0.5)]),
                "inputs": ENDED,
            },
            "needs the succeeded input",
        ),
        (
            {"source": mdp.FromTask(RESET_STATE_GENERATOR, num_states=2), "strata": {"joint_pos": 2}},
            "strata name outputs of shared reset states",
        ),
        (
            {
                "source": mdp.FromTensors(
                    {"joint_pos": torch.tensor([[0.5]]), "object_pose_w": torch.tensor([[0.0] * 6 + [1.0]])}
                ),
                "shared": True,
                "strata": {"joint_pos": 2},
                "inputs": {**CREDITED, "env_origins": scene_entity.env_origins},
            },
            r"must hold one category in \[0, 2\)",
        ),
    ],
    ids=[
        "fill_misses_an_output",
        "nonfinite_joint",
        "wrong_joint_dtype",
        "wrong_joint_shape",
        "shared_poses_without_origins",
        "crediting_without_ended_episodes",
        "scores_without_outcomes",
        "strata_of_states_per_world",
        "strata_of_fractional_values",
    ],
)
def test_invalid_reset_states_are_rejected_at_startup(params, message):
    with pytest.raises(ValueError, match=message):
        build(Scene(num_worlds=2), **params)


def test_recording_runs_only_in_the_worlds_of_its_use():
    for backend in ("torch", "warp"):
        scene = Scene(num_worlds=4)
        record = mdp.RecordVisited(num_states=2, probability=1.0)
        source = mdp.FromTask(RESET_STATE_GENERATOR, num_states=2)
        task_mdp, state = build(scene, backend, source=source, record=record, worlds=2)
        reset_states = mdp.get_reset_states(state, next(use for use in state.caches if use.endswith("events.reset")))
        before = reset_states.states["joint_pos"].clone()
        joint_pos(scene).fill_(0.3)
        mdp2.evaluate(task_mdp, state, task_mdp.transition())
        after = reset_states.states["joint_pos"]
        assert (after[:2, 2, 0] == 0.3).all() and torch.equal(after[2:], before[2:]), backend


@wp.func
def _follow_joint(world: int, command: wp.array(dtype=float), joint_pos: wp.array2d(dtype=float)):
    command[world] = joint_pos[world, 0]


follow_joint = mdp2.Term(
    torch=lambda mask, command, joint_pos: command.copy_(torch.where(mask, joint_pos[:, 0], command)),
    warp=_follow_joint,
)
"""A command that takes the joint position when it resamples."""


@wp.func
def _object_at_joint(world: int, joint_pos: wp.array2d(dtype=float), object_pose_w: wp.array(dtype=wp.transformf)):
    object_pose_w[world] = wp.transformf(wp.vec3(joint_pos[world, 0], 0.0, 0.0), wp.quat_identity())


def _object_at_joint_torch(mask, joint_pos, object_pose_w):
    object_pose_w[:, 0] = torch.where(mask, joint_pos[:, 0], object_pose_w[:, 0])


object_at_joint = mdp2.Term(torch=_object_at_joint_torch, warp=_object_at_joint)
"""A reset event that moves the object to the joint position along x."""


def build_restoring_a_command(scene: Scene, backend: str, **params) -> tuple[mdp2.MDP, mdp2.MDPState, mdp2.TaskCfg]:
    """Build a task that restores the joint position and the goal, then moves the object to the joint position, and
    whose ``follow`` command takes the joint position when it resamples."""
    restore = mdp2.Event(
        mdp.reset_to_states,
        inputs=params.pop("inputs", {}),
        outputs={"joint_pos": robot.joint_pos, "goal": mdp2.commands.goal},
        params=params,
    )
    task = mdp2.TaskCfg(
        commands={
            "goal": mdp2.Command(sample_goal),
            "follow": mdp2.Command(follow_joint, inputs={"joint_pos": robot.joint_pos}),
        },
        events={
            "reset": restore,
            "object": mdp2.Event(
                object_at_joint,
                inputs={"joint_pos": robot.joint_pos},
                outputs={"object_pose_w": target.root_link_pose_w},
            ),
        },
    )
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(task)
    task_mdp = builder.finalize(device=DEVICE, backend=backend)
    state = task_mdp.state(scene, seed=3)
    mdp2.startup(task_mdp, state)
    return task_mdp, state, task


def test_restored_commands_stand_over_the_resample_and_the_scene_restores_in_order():
    """The scene restores before the later reset events and the commands that read it; the restored command stands."""
    states = {"joint_pos": torch.tensor([[0.25]], device=DEVICE), "goal": torch.tensor([0.5], device=DEVICE)}
    for backend, capture in (("torch", False), ("warp", False), ("warp", True)):
        if capture and not DEVICE.startswith("cuda"):
            continue
        scene = Scene(num_worlds=3)
        task_mdp, state, _ = build_restoring_a_command(scene, backend, source=mdp.FromTensors(states), shared=True)
        joint_pos(scene).fill_(9.0)  # the end of the previous episode
        mask = [True, False, True]
        if capture:
            masks = ProxyArray(wp.array(mask, dtype=wp.bool, device=DEVICE))
            actions = ProxyArray(wp.zeros((3, 0), dtype=wp.float32, device=DEVICE))
            mdp2.CapturedMDP(task_mdp, state, task_mdp.transition(), actions, masks).reset()
        else:
            reset(task_mdp, state, mask)
        assert joint_pos(scene).tolist() == [0.25, 9.0, 0.25], backend
        assert scene.data("object", "root_link_pose_w").torch[:, 0].tolist() == [0.25, 0.0, 0.25], backend
        assert state.arrays[mdp2.commands.follow].torch.tolist() == [0.25, 0.0, 0.25], backend
        assert state.arrays[mdp2.commands.goal].torch.tolist() == [0.5, 0.0, 0.5], backend


def test_reset_states_carry_over_to_an_updated_task():
    """A task updated on the same scene keeps the reset states, which restore the commands of the new state."""
    for backend in ("torch", "warp"):
        scene = Scene(num_worlds=2)
        record = mdp.RecordVisited(num_states=1, probability=1.0)
        task_mdp, state, task = build_restoring_a_command(
            scene,
            backend,
            source=mdp.FromTask(_GOAL_GENERATOR, num_states=2),
            record=record,
            inputs=ENDED,
        )
        reset_states = mdp.get_reset_states(state)
        # The worlds record a visited state with its goal into their recorded slot.
        joint_pos(scene).fill_(0.375)
        state.arrays[mdp2.commands.goal].torch.fill_(1.75)
        mdp2.evaluate(task_mdp, state, task_mdp.transition())

        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task)
        updated = builder.finalize(device=DEVICE, backend=backend)
        updated_state = updated.state(scene, seed=3)
        mdp2.migrate(task_mdp, state, updated, updated_state)
        assert mdp.get_reset_states(updated_state) is reset_states, backend

        # Episodes go on and record, then the worlds reset to the recorded slot.
        mdp2.evaluate(updated, updated_state, updated.transition())
        reset_states.pin(torch.tensor([2, 2]))
        joint_pos(scene).fill_(9.0)
        reset(updated, updated_state, [True, True])
        assert joint_pos(scene).tolist() == [0.375, 0.375], backend
        assert updated_state.arrays[mdp2.commands.goal].torch.tolist() == [1.75, 1.75], backend


def _bank(value: float) -> mdp.FromTensors:
    """Two reset states of one joint position, as a new tensor each time, so that equal banks are not the same object
    and their comparison is not of single values."""
    return mdp.FromTensors({"value": torch.tensor([[value], [value]], device=DEVICE)})


def test_split_reset_states_of_one_use_stay_with_their_outputs_in_an_updated_task():
    """Branches of a split that share a reset event's name and equal tensor states, as separate tensors, but reset
    different assets build and keep their own reset states when the task is updated."""
    for backend in ("torch", "warp"):
        scene = Scene(num_worlds=2)
        scene.schema.entities["other"] = scene.schema.entities["robot"]
        scene._data["other", "joint_pos"] = ProxyArray(wp.zeros((2, 1), dtype=wp.float32, device=DEVICE))

        def resets(entity: mdp2.Entity) -> mdp2.TaskCfg:
            params = {"source": _bank(0.5), "shared": True}
            event = mdp2.Event(mdp.reset_to_states, outputs={"value": entity.joint_pos}, params=params)
            return mdp2.TaskCfg(events={"reset": event})

        task = mdp2.split(a=resets(robot), b=resets(mdp2.Entity("other")))
        mdps = []
        for extra in ({}, {"unrelated": mdp2.Quantity(positive, inputs={"joint_pos": robot.joint_pos})}):
            builder = mdp2.MDPBuilder(scene.schema)
            builder.add_task(mdp2.compose(mdp2.TaskCfg(quantities=extra), task))
            mdps.append(builder.finalize(device=DEVICE, backend=backend))
        state = mdps[0].state(scene, seed=3)
        mdp2.startup(mdps[0], state)
        updated_state = mdps[1].state(scene, seed=3)
        mdp2.migrate(mdps[0], state, mdps[1], updated_state)

        reset(mdps[1], updated_state, [True, True])
        assert joint_pos(scene).tolist() == [0.5, 0.0], backend
        assert scene.data("other", "joint_pos").torch[:, 0].tolist() == [0.0, 0.5], backend


_GOAL_GENERATOR = mdp2.TaskCfg(
    commands={"goal": mdp2.Command(sample_goal)},
    events={"draw": mdp2.Event(draw, outputs=outputs)},
    terminations=RESET_STATE_GENERATOR.terminations,
)


@wp.func
def _never(world: int, joint_pos: wp.array2d(dtype=float)) -> float:
    return 0.0


never = mdp2.Term(torch=lambda joint_pos: torch.zeros_like(joint_pos[:, 0]), warp=_never)


def test_stored_goals_restore_in_subtasks_and_when_their_task_starts():
    """A subtask's event stores the goals that the generator samples, under the subtask's goal, and restores them over
    the resample, at resets and, as a start event, when the subtask starts mid-episode."""

    def restore(mode: mdp2.EventMode) -> mdp2.Event:
        return mdp2.Event(
            mdp.reset_to_states,
            outputs={"joint_pos": robot.joint_pos, "goal": mdp2.commands.goal},
            params={"source": mdp.FromTask(_GOAL_GENERATOR, num_states=3)},
            mode=mode,
        )

    commands = {"goal": mdp2.Command(sample_goal)}
    picks = mdp2.compose(pick=mdp2.TaskCfg(commands=commands, events={"reset": restore(mdp2.EventMode.RESET)}))
    # The second task starts when the joint is positive, and restores its goal as it starts.
    second = mdp2.TaskCfg(
        commands=commands, events={"reset": restore(mdp2.EventMode.START)}, done=mdp2.quantities.never
    )
    quantities = {
        "positive": mdp2.Quantity(positive, inputs={"joint_pos": robot.joint_pos}),
        "never": mdp2.Quantity(never, inputs={"joint_pos": robot.joint_pos}),
    }
    sequence = mdp2.compose(
        mdp2.TaskCfg(quantities=quantities),
        mdp2.sequence(first=mdp2.TaskCfg(done=mdp2.quantities.positive), second=second),
    )
    for backend in ("torch", "warp"):
        for task, path in ((picks, "pick"), (sequence, "second")):
            scene = Scene(num_worlds=4)
            builder = mdp2.MDPBuilder(scene.schema)
            builder.add_task(task)
            task_mdp = builder.finalize(device=DEVICE, backend=backend)
            state = task_mdp.state(scene, seed=3)
            mdp2.startup(task_mdp, state)
            reset_states = mdp.get_reset_states(state, f"events.{path}.reset")
            assert len(reset_states.states["goal"].unique()) == 12, (backend, path)  # sampled in every roll
            reset(task_mdp, state, [True] * 4)
            if path == "second":
                joint_pos(scene).fill_(0.75)
                mdp2.evaluate(task_mdp, state, task_mdp.transition())
            assert (reset_states.started_from >= 0).all(), (backend, path)
            restored = reset_states.states["goal"][torch.arange(4), reset_states.started_from]
            goal = mdp2.FieldSelector("commands", f"{path}.goal", scene=False)
            assert torch.equal(state.arrays[goal].torch, restored), (backend, path)


@pytest.mark.parametrize("succeeded", [mdp2.progress.done, mdp2.quantities.success], ids=["progress", "quantity"])
def test_episodes_that_restore_a_goal_are_credited_with_their_progress(succeeded):
    """Credit the ended episode before resetting its progress and restoring the next goal."""
    states = {
        "joint_pos": torch.tensor([[0.5], [-0.5]], device=DEVICE),
        "goal": torch.tensor([1.0, 0.0], device=DEVICE),
    }
    sampler = ResetStateSamplerCfg(history_length=8, scores=[BetaSamplingScoreCfg(target=1.0)])
    event = mdp2.Event(
        mdp.reset_to_states,
        inputs={"succeeded": succeeded, **ENDED},
        outputs={"joint_pos": robot.joint_pos, "goal": mdp2.commands.goal},
        params={"source": mdp.FromTensors(states), "shared": True, "sampler": sampler},
    )
    task = mdp2.TaskCfg(
        commands={"goal": mdp2.Command(sample_goal)},
        quantities={"success": mdp2.Quantity(mdp.value, inputs={"value": mdp2.commands.goal})},
        terminations={"end": mdp2.Termination(always, inputs={"joint_pos": robot.joint_pos}, time_out=True)},
        events={"reset": event},
        done=mdp2.quantities.success,
    )
    for backend in ("torch", "warp"):
        scene = Scene(num_worlds=16)
        builder = mdp2.MDPBuilder(scene.schema)
        builder.add_task(task)
        task_mdp = builder.finalize(device=DEVICE, backend=backend)
        state, transition = task_mdp.state(scene, seed=3), task_mdp.transition()
        mdp2.startup(task_mdp, state)
        for _ in range(6):
            reset(task_mdp, state, [True] * 16)
            mdp2.evaluate(task_mdp, state, transition)
        success_rate = mdp.get_reset_states(state).success_rate.cpu().numpy()
        np.testing.assert_allclose(success_rate, [1.0, 0.0], err_msg=backend)


def _zero_joint(mask: torch.Tensor, value: torch.Tensor, **params) -> None:
    value.masked_fill_(mask[:, None], 0.0)


def test_a_reset_event_replaced_by_reset_to_states_under_its_name_builds_its_states():
    """Replacing a running task's reset event by reset_to_states with the same name, bindings and params runs the new
    event's init, so the next reset restores its states."""
    for backend in ("torch", "warp"):
        scene = Scene(num_worlds=2)
        mdps = []
        for term in (mdp2.Term(torch=_zero_joint), mdp.reset_to_states):
            event = mdp2.Event(term, outputs={"value": robot.joint_pos}, params={"source": _bank(0.5), "shared": True})
            builder = mdp2.MDPBuilder(scene.schema)
            builder.add_task(mdp2.TaskCfg(events={"reset": event}))
            mdps.append(builder.finalize(device=DEVICE, backend=backend))
        state = mdps[0].state(scene, seed=3)
        mdp2.startup(mdps[0], state)
        updated_state = mdps[1].state(scene, seed=3)
        mdp2.migrate(mdps[0], state, mdps[1], updated_state)

        reset(mdps[1], updated_state, [True, True])
        assert joint_pos(scene).tolist() == [0.5, 0.5], backend
