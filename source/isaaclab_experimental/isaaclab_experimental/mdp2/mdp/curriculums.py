# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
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

from ..eager import TermContext
from ..rng import uniform
from ..terms import State, Term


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


difficulty_scheduler = Term(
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
"""Adaptive difficulty, like MDP1's ``DifficultyScheduler`` with ``initial_final_interpolate_fn``.

Each world's difficulty starts at ``init_difficulty``, rises by one when the episode that ended ``succeeded`` (an
input, such as a sticky success quantity) and falls by one otherwise, unless ``promotion_only``, within
``[min_difficulty, max_difficulty]``.
Its ``fraction`` state is the mean difficulty over ``max_difficulty``, MDP1's ``difficulty_frac``, and its
``progress`` state follows it once it reaches ``min_progress``: dependent terms interpolate between their initial and
final values by either, as :data:`interpolate` does, and keep their initial values until the progress starts. The same
in every world.
"""


@wp.func
def _step_threshold(world: int, steps: wp.array(dtype=wp.int32), fraction: wp.array(dtype=float), num_steps: int):
    if steps[world] > num_steps:
        fraction[world] = 1.0


def _step_threshold_torch(mask: torch.Tensor, steps: torch.Tensor, fraction: torch.Tensor, *, num_steps: int) -> None:
    fraction.copy_(torch.where(mask & (steps > num_steps), 1.0, fraction))


step_threshold = Term(
    torch=_step_threshold_torch,
    warp=_step_threshold,
    state={"fraction": State(persistent=True, checkpoint=True)},
)
"""Step schedule, like MDP1's ``modify_reward_weight``: a reset event whose ``fraction`` state turns from 0 to 1 at each
world's first reset after ``num_steps`` control steps. Bind ``steps=mdp2.steps``. Dependent terms switch from their
initial to their final values, as :data:`interpolate` does."""


@wp.func
def _interpolate(world: int, fraction: wp.array(dtype=float), initial: float, final: float) -> float:
    return initial + (final - initial) * fraction[world]


def _interpolate_torch(fraction: torch.Tensor, *, initial: float, final: float) -> torch.Tensor:
    return initial + (final - initial) * fraction


interpolate = Term(torch=_interpolate_torch, warp=_interpolate)
"""``initial + (final - initial) * fraction`` per world, such as a reward's scale that a curriculum's ``fraction`` or
``progress`` ramps."""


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


terrain_levels = Term(
    torch=_terrain_levels_torch,
    warp=_terrain_levels,
    init=_init_terrain_levels,
    state={"level": State(persistent=True, checkpoint=True)},
    random=True,
)
"""Terrain curriculum, like MDP1's ``terrain_levels_vel``: a reset event that moves each world up a terrain level when
the ``distance`` its robot covered in the episode that ended exceeds ``promote_distance``, and down one when it is
below the world's ``demote_distance``. Worlds that solve the last level go to a random one. Bind ``distance`` and
``demote_distance`` to quantities, such as :data:`distance_from_origin` and :data:`commanded_distance`, which keeps a
world commanded to stand where it is, ``level_origins=scene.level_origins``, and ``outputs={"env_origins":
scene.env_origins}``. Its ``level`` state is each world's level."""


@wp.func
def _commanded_distance(world: int, command: wp.array2d(dtype=float), duration: float, fraction: float) -> float:
    return wp.length(wp.vec2f(command[world, 0], command[world, 1])) * duration * fraction


def _commanded_distance_torch(command: torch.Tensor, *, duration: float, fraction: float) -> torch.Tensor:
    return torch.linalg.norm(command[:, :2], dim=1) * duration * fraction


commanded_distance = Term(torch=_commanded_distance_torch, warp=_commanded_distance)
"""The ``fraction`` of the distance that a velocity command asks for over ``duration`` [s], the norm of its planar
velocity times the duration [m], as MDP1's ``terrain_levels_vel`` demotes with ``fraction=0.5`` and the episode's
length. Bind ``command`` to a velocity command, ``mdp2.commands.<name>``."""
