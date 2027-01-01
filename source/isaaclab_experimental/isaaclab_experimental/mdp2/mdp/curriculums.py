# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms, the MDP2 counterparts of :mod:`isaaclab.envs.mdp.curriculums`.

A curriculum is a reset event that keeps its progress in persistent state, which other terms read through
:func:`~isaaclab_experimental.mdp2.term_state`, for example to scale observation noise or a reward, or to move a bound.
"""

from __future__ import annotations

import torch
import warp as wp

from ..config import Event, FieldSelector, Quantity, typed_term
from ..eager import TermContext
from ..rng import uniform
from ..terms import State


@wp.kernel
def _promote(
    mask: wp.array(dtype=wp.bool),
    succeeded: wp.array(dtype=float),
    difficulty: wp.array(dtype=float),
    total: wp.array(dtype=float),
    min_difficulty: float,
    max_difficulty: float,
    demotion: float,
):
    world = wp.tid()
    if not mask[world]:
        return

    step = wp.where(succeeded[world] > 0.5, 1.0, demotion)
    promoted = wp.clamp(difficulty[world] + step, min_difficulty, max_difficulty)
    # Difficulties are whole numbers, so their sum over the worlds is exact in any order.
    wp.atomic_add(total, 0, promoted - difficulty[world])
    difficulty[world] = promoted


@wp.kernel
def _set_progress(
    total: wp.array(dtype=float),
    fraction: wp.array(dtype=float),
    progress: wp.array(dtype=float),
    scale: float,
    min_progress: float,
):
    world = wp.tid()
    mean = total[0] * scale
    fraction[world] = mean
    if mean >= min_progress:
        progress[world] = mean


def _difficulty_scheduler(
    mask: wp.array,
    succeeded: wp.array,
    difficulty: wp.array,
    fraction: wp.array,
    progress: wp.array,
    total: wp.array,
    *,
    min_difficulty: float = 0,
    max_difficulty: float = 50,
    promotion_only: bool = False,
    min_progress: float = 0.1,
) -> None:
    num_worlds, device = difficulty.shape[0], difficulty.device
    wp.launch(
        _promote,
        dim=num_worlds,
        inputs=[mask, succeeded, difficulty, total, min_difficulty, max_difficulty, 0.0 if promotion_only else -1.0],
        device=device,
    )
    scale = 1.0 / (num_worlds * max(max_difficulty, 1))
    wp.launch(_set_progress, dim=num_worlds, inputs=[total, fraction, progress, scale, min_progress], device=device)


def _difficulty_scheduler_torch(
    mask: torch.Tensor,
    succeeded: torch.Tensor,
    difficulty: torch.Tensor,
    fraction: torch.Tensor,
    progress: torch.Tensor,
    *,
    min_difficulty: float = 0,
    max_difficulty: float = 50,
    promotion_only: bool = False,
    min_progress: float = 0.1,
) -> None:
    step = torch.where(succeeded > 0.5, 1.0, 0.0 if promotion_only else -1.0)
    promoted = (difficulty + step).clamp(min_difficulty, max_difficulty)
    difficulty.copy_(torch.where(mask, promoted, difficulty))

    mean = difficulty.mean() / max(max_difficulty, 1)
    fraction.fill_(mean)
    progress.copy_(torch.where(mean >= min_progress, mean, progress))


def _init_difficulty(ctx: TermContext, *, init_difficulty: float = 0, **params) -> None:
    """Start every world at ``init_difficulty``, as MDP1 does."""
    ctx.state["difficulty"].fill_(init_difficulty)
    ctx.state["total"].fill_(ctx.state["difficulty"].sum())


@typed_term(
    torch=_difficulty_scheduler_torch,
    warp=_difficulty_scheduler,
    init=_init_difficulty,
    state={
        "difficulty": State(persistent=True, checkpoint=True),
        "fraction": State(persistent=True, checkpoint=True),
        "progress": State(persistent=True, checkpoint=True),
        # Sum of the difficulties, which the Warp kernels keep to take their mean
        "total": State(shape=(1,), checkpoint=True),
    },
)
def difficulty_scheduler(
    succeeded: FieldSelector,
    init_difficulty: float = 0,
    min_difficulty: float = 0,
    max_difficulty: float = 50,
    promotion_only: bool = False,
    min_progress: float = 0.1,
) -> Event:
    """Raise a world's difficulty by one after an episode that succeeded, and lower it by one otherwise.

    Its ``fraction`` state is the mean difficulty over ``max_difficulty``, the same in every world, and its ``progress``
    state follows it from ``min_progress`` on. Terms read either to interpolate, as :func:`interpolate` does. MDP1's
    ``DifficultyScheduler`` with ``initial_final_interpolate_fn``.

    Args:
        succeeded: Whether the ended episode succeeded, above 0.5, such as a sticky success quantity.
        init_difficulty: Difficulty that every world starts at.
        min_difficulty: Lowest difficulty.
        max_difficulty: Highest difficulty.
        promotion_only: Whether to never lower the difficulty.
        min_progress: Mean fraction at which the ``progress`` state starts to follow.
    """


@wp.func
def _step_threshold(world: int, steps: wp.array(dtype=wp.int32), fraction: wp.array(dtype=float), num_steps: int):
    if steps[world] > num_steps:
        fraction[world] = 1.0


def _step_threshold_torch(mask: torch.Tensor, steps: torch.Tensor, fraction: torch.Tensor, *, num_steps: int) -> None:
    fraction.copy_(torch.where(mask & (steps > num_steps), 1.0, fraction))


@typed_term(
    torch=_step_threshold_torch, warp=_step_threshold, state={"fraction": State(persistent=True, checkpoint=True)}
)
def step_threshold(num_steps: int) -> Event:
    """Turn the ``fraction`` state from 0 to 1 at each world's first reset after a number of control steps.

    Terms read it to switch between two values, as :func:`interpolate` does. MDP1's ``modify_reward_weight``.

    Args:
        num_steps: Number of control steps to pass.
    """


@wp.func
def _interpolate(world: int, fraction: wp.array(dtype=float), initial: float, final: float) -> float:
    return initial + (final - initial) * fraction[world]


def _interpolate_torch(fraction: torch.Tensor, *, initial: float, final: float) -> torch.Tensor:
    return initial + (final - initial) * fraction


@typed_term(torch=_interpolate_torch, warp=_interpolate)
def interpolate(fraction: FieldSelector, initial: float, final: float, *, record: bool | str = False) -> Quantity:
    """Value between an initial and a final one, such as a reward's scale that a curriculum ramps.

    Args:
        fraction: Fraction of the way, such as the ``fraction`` or ``progress`` state of a curriculum.
        initial: Value at fraction 0.
        final: Value at fraction 1.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """


@wp.func
def _terrain_levels(
    world: int,
    distance: wp.array(dtype=float),
    level_origins: wp.array2d(dtype=wp.vec3f),
    env_origins: wp.array(dtype=wp.vec3f),
    demote_distance: wp.array(dtype=float),
    level: wp.array(dtype=float),
    promote_distance: float,
    rng: wp.int32,
):
    new_level = level[world]
    if distance[world] > promote_distance:
        new_level += 1.0
    elif distance[world] < demote_distance[world]:
        new_level -= 1.0
    num_levels = float(level_origins.shape[1])
    if new_level >= num_levels:
        new_level = wp.floor(wp.randf(wp.rand_init(rng, 0), 0.0, num_levels))
    new_level = wp.clamp(new_level, 0.0, num_levels - 1.0)
    level[world] = new_level
    env_origins[world] = level_origins[world, int(new_level)]


def _terrain_levels_torch(
    mask: torch.Tensor,
    distance: torch.Tensor,
    level_origins: torch.Tensor,
    env_origins: torch.Tensor,
    demote_distance: torch.Tensor,
    level: torch.Tensor,
    rng: torch.Tensor,
    *,
    promote_distance: float,
) -> None:
    step = torch.where(distance > promote_distance, 1.0, torch.where(distance < demote_distance, -1.0, 0.0))
    num_levels = level_origins.shape[1]
    new_level = level + step
    new_level = torch.where(new_level >= num_levels, uniform(rng, 0.0, num_levels).floor(), new_level)
    level.copy_(torch.where(mask, new_level.clamp(0.0, num_levels - 1), level))
    origins = level_origins[torch.arange(len(level), device=level.device), level.long()]
    env_origins.copy_(torch.where(mask[:, None], origins, env_origins))


def _init_terrain_levels(ctx: TermContext, **params) -> None:
    """Start every world at the level that the terrain importer spawned it on."""
    ctx.state["level"].copy_(ctx.scene_data.scene.terrain.terrain_levels)


@typed_term(
    torch=_terrain_levels_torch,
    warp=_terrain_levels,
    init=_init_terrain_levels,
    state={"level": State(persistent=True, checkpoint=True)},
    random=True,
    outputs=("env_origins",),
)
def terrain_levels(distance: FieldSelector, demote_distance: FieldSelector, promote_distance: float) -> Event:
    """Move a world up a terrain level when its robot walked far in the episode, and down when it did not.

    Worlds that solve the last level go to a random one. The ``level`` state is each world's level. MDP1's
    ``terrain_levels_vel``.

    Args:
        distance: Distance [m] walked in the episode, such as a :func:`distance_from_origin` quantity.
        demote_distance: Distance [m] below which a world moves down, such as a :func:`commanded_distance`
            quantity, which keeps a world commanded to stand where it is.
        promote_distance: Distance [m] above which a world moves up.
    """


@wp.func
def _commanded_distance(world: int, command: wp.array2d(dtype=float), duration: float, fraction: float) -> float:
    return wp.length(wp.vec2f(command[world, 0], command[world, 1])) * duration * fraction


def _commanded_distance_torch(command: torch.Tensor, *, duration: float, fraction: float) -> torch.Tensor:
    return torch.linalg.norm(command[:, :2], dim=1) * duration * fraction


@typed_term(torch=_commanded_distance_torch, warp=_commanded_distance)
def commanded_distance(
    command: FieldSelector, duration: float, fraction: float, *, record: bool | str = False
) -> Quantity:
    """Fraction of the distance [m] that a velocity command asks for over a duration.

    Args:
        command: Velocity command, ``mdp2.commands.<name>``.
        duration: Duration [s], such as the episode's length.
        fraction: Fraction of the distance, 0.5 in MDP1's ``terrain_levels_vel``.
        record: Whether to log the value at the end of each episode, or the tag to log it under.
    """
