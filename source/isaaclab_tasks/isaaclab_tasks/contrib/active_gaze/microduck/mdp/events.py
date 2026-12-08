# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset events that stand an episode's household objects and the robot on the floor.

An episode's start is drawn by how well the policy does from starts like it
(:class:`~isaaclab_tasks.contrib.active_gaze.microduck.sampling.SuccessGuidedSampler`).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from ..sampling import SuccessGuidedSampler, SuccessHistory
from .household import footprint_half_extents

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObjectCollection
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg

PARKED_DEPTH = 5.0
"""How far under the floor an object waits while it is not in the scene [m]."""

ABSENT = 1.0e3
"""Where an object that is not in the scene is said to stand [m]: out of anyone's reach."""

SCATTER_TRIES = 64
"""Random places each object of a scattered layout chooses from."""

BANK_TRIES = 200
"""Batches of starts drawn for one cell of a bank before giving up on filling it."""

START_TRIES = 64
"""Random places round the target that a start beside a row of objects chooses the robot's from."""

RESET_ROLES = ("target", "distractor")
"""What a scattered start's distance and eccentricity are those of: the target, or one of the other objects."""

VIEWS = ("in view", "out of view")
"""Whether a start beside a row of objects has the target inside the field of view or outside it."""


def _ranges(edges: Sequence[float], unit: str) -> tuple[str, ...]:
    """Names of the ranges between consecutive ``edges``."""
    return tuple(f"{low:g}-{high:g} {unit}" for low, high in itertools.pairwise(edges))


class ObjectResets(ManagerTermBase):
    """What an episode's objects are and where, and how the starts of episodes are drawn.

    Every environment has a slot for every kind of object in the scene's collection. The episode's target is in
    slot 0, and the slots of its other objects follow it; an object that is not in the episode waits under the floor.
    The term holds what the episode is about for the other terms to read: :attr:`kind`, :attr:`present`,
    :attr:`positions`, :attr:`velocity`, :attr:`yaw`, :attr:`half_extents` and :attr:`target`.

    A start is a target kind and a reset state. A reset state is one value of each feature in :attr:`axes`, which a
    subclass names and turns into a scene. With ``sampling="sgs"`` the starts are drawn by
    :class:`~isaaclab_tasks.contrib.active_gaze.microduck.sampling.SuccessGuidedSampler` from how the last episodes of
    each ended, so the policy meets mostly the starts it solves about half the time; with ``"uniform"`` every start is
    as likely, which is what an evaluation uses.

    Args:
        cfg: The event term's configuration.
        env: The environment.
        axes: The features of a reset state and each one's values, in the order a state's index counts them.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv, axes: dict[str, tuple[str, ...]]):
        super().__init__(cfg, env)
        params = cfg.params
        self.collection: RigidObjectCollection = env.scene[params.get("objects_name", "objects")]
        members = self.collection.cfg.rigid_objects
        self.names = tuple(members)
        """Names of the kinds of object, in the order of their indices."""
        kinds, device = len(self.names), env.device
        self.kind = torch.arange(kinds, device=device).repeat(env.num_envs, 1)
        """Kind of the object in each slot, the target first; shape (num_envs, kinds)."""
        self.slot = self.kind.clone()
        """Slot of each kind of object: the inverse of :attr:`kind`; shape (num_envs, kinds)."""
        self.present = torch.zeros(env.num_envs, kinds, dtype=torch.bool, device=device)
        """Whether each slot's object is in the episode; shape (num_envs, kinds)."""
        self.positions = torch.zeros(env.num_envs, kinds, 3, device=device)
        """Where each slot's object is on the floor [m], :data:`ABSENT` along x if it is not in the episode; shape
        (num_envs, kinds, 3)."""
        self.positions[..., 0] = ABSENT
        self.velocity = torch.zeros(env.num_envs, kinds, device=device)
        """Speed of each slot's object along x, signed [m/s]; shape (num_envs, kinds)."""
        self.yaw = torch.zeros(env.num_envs, kinds, device=device)
        """How far each slot's object is turned about the vertical [rad]; shape (num_envs, kinds)."""
        self.half_extents = torch.tensor(
            [footprint_half_extents(member.prim_path) for member in members.values()], device=device
        )
        """Half the length of each kind's bounding box along its body's x and y [m]; shape (kinds, 2)."""
        self._rest = torch.tensor([member.spawn.rest_height for member in members.values()], device=device)
        # An object out of the episode waits under the floor, each kind in its own place.
        self._parked = torch.zeros(kinds, 2, device=device)
        self._parked[:, 0] = 0.3 * torch.arange(kinds, device=device)

        self.axes = axes
        """The features of a reset state and their values."""
        self._sizes = [len(values) for values in axes.values()]
        self.sampler = SuccessGuidedSampler(
            kinds * math.prod(self._sizes),
            device,
            history=params["history"],
            target=params["target_success"],
            concentration=params["concentration"],
            temperature=params["temperature"],
        )
        """How the last episodes of each target kind and reset state ended: bin ``kind * states + state``."""
        self.bin = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        """The bin of each environment's episode, shape (num_envs,)."""
        self.set_about = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        """The slot of the object each episode's start is set about, to which its first gaze is tilted; shape
        (num_envs,)."""
        self.recent = SuccessHistory(1, device, history=env.num_envs)
        """How the last ``num_envs`` episodes ended, whatever they started from."""
        self._started = torch.zeros(env.num_envs, dtype=torch.bool, device=device)

    @property
    def target(self) -> torch.Tensor:
        """Kind of the object to reach, shape (num_envs,)."""
        return self.kind[:, 0]

    def table(self, values: torch.Tensor) -> torch.Tensor:
        """Arrange a value per bin as (kinds, then the size of each feature in :attr:`axes`)."""
        return values.reshape(len(self.names), *self._sizes)

    def advance(self, env: ManagerBasedRLEnv) -> None:
        """Move the objects to where they are at the present step of each episode. The objects of this term stand
        still."""

    def _draw_starts(
        self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice, sampling: str
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        """Record how the episodes that are being reset ended, and draw the starts of the next ones.

        Returns:
            The indices of the environments being reset, the target kind of each one's next episode, and the value
            of each feature of its reset state, in the order of :attr:`axes`.
        """
        if sampling not in ("sgs", "uniform"):
            raise ValueError(f'Starts are sampled "sgs" or "uniform", not "{sampling}".')
        if not isinstance(env_ids, torch.Tensor):
            # A full reset names its environments with a slice.
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        # An episode that has just ended counts for its bin; a reset of a robot that was not in one does not.
        over = env.termination_manager.dones[env_ids] & (env.episode_length_buf[env_ids] > 0)
        ended = env_ids[self._started[env_ids] & over]
        succeeded = env.termination_manager.get_term("target_reached")[ended]
        self.sampler.update(self.bin[ended], succeeded)
        self.recent.update(torch.zeros_like(ended), succeeded)

        count = len(env_ids)
        if sampling == "sgs":
            bins = self.sampler.sample(count)
        else:
            bins = torch.randint(len(self.sampler.episodes), (count,), device=env.device)
        self.bin[env_ids] = bins
        self._started[env_ids] = True
        states = math.prod(self._sizes)
        return env_ids, bins // states, torch.unravel_index(bins % states, self._sizes)

    def _stand_robot(
        self, env: ManagerBasedRLEnv, env_ids: torch.Tensor, position: torch.Tensor, heading: torch.Tensor
    ) -> None:
        """Stand the robots of the environments ``env_ids`` at ``position`` [m], shape (count, 2), facing ``heading``
        [rad], shape (count,)."""
        robot: Articulation = env.scene[self.cfg.params.get("robot_name", "robot")]
        root = robot.data.root_pos_w.torch[env_ids].clone()
        root[:, :2] = position
        half = heading / 2.0
        # The reset leaves the robot upright: its orientation is a turn about the vertical.
        quat = torch.stack((torch.zeros_like(half), torch.zeros_like(half), half.sin(), half.cos()), dim=-1)
        robot.write_root_pose_to_sim_index(root_pose=torch.cat((root, quat), dim=-1), env_ids=env_ids)

    def _stand_objects(
        self,
        env_ids: torch.Tensor,
        target: torch.Tensor,
        present: torch.Tensor,
        places: torch.Tensor,
        velocity: torch.Tensor | None = None,
    ) -> None:
        """Start the episodes of the environments ``env_ids`` with their objects in place.

        Args:
            env_ids: The environments.
            target: The kind of each episode's target, shape (count,).
            present: Whether each slot holds an object of the episode, shape (count, kinds).
            places: Where each slot's object stands [m], shape (count, kinds, 2).
            velocity: Speed of each slot's object along x [m/s], shape (count, kinds); at rest if None.
        """
        count, kinds = present.shape
        # The target's kind first, then the other kinds in a random order.
        order = torch.rand(count, kinds, device=self.device)
        order[torch.arange(count, device=self.device), target] = -1.0
        kind = order.argsort(dim=-1)
        self.kind[env_ids] = kind
        self.slot[env_ids] = kind.argsort(dim=-1)
        self.present[env_ids] = present
        positions = torch.zeros(count, kinds, 3, device=self.device)
        positions[..., :2] = places
        positions[..., 0] = torch.where(present, positions[..., 0], ABSENT)
        self.positions[env_ids] = positions
        self.velocity[env_ids] = 0.0 if velocity is None else velocity * present
        # A random turn about the vertical: which side of an object faces the robot carries no information.
        self.yaw[env_ids] = torch.empty(count, kinds, device=self.device).uniform_(0.0, 2.0 * math.pi)
        self._write(env_ids)

    def _write(self, env_ids: torch.Tensor | None) -> None:
        """Write the poses of every kind of object in the environments ``env_ids``, all if None, to the simulation."""
        rows = slice(None) if env_ids is None else env_ids
        slot = self.slot[rows]
        here = self.present[rows].gather(1, slot)
        place = self.positions[rows][..., :2].gather(1, slot[..., None].expand(-1, -1, 2))
        place = torch.where(here[..., None], place, self._parked)
        height = torch.where(here, self._rest, -PARKED_DEPTH)
        half = self.yaw[rows].gather(1, slot) / 2.0
        zeros = torch.zeros_like(half)
        poses = torch.stack((place[..., 0], place[..., 1], height, zeros, zeros, half.sin(), half.cos()), dim=-1)
        self.collection.write_body_pose_to_sim_index(body_poses=poses, env_ids=env_ids)


def scene_objects(env: ManagerBasedRLEnv, event_name: str = "objects") -> ObjectResets:
    """The reset event that holds which objects are in each environment's episode and where, with objects that move
    brought to the present step of each episode."""
    objects: ObjectResets = env.event_manager.get_term_cfg(event_name).func
    objects.advance(env)
    return objects


def target_distance(env: ManagerBasedRLEnv, robot_name: str = "robot") -> torch.Tensor:
    """Distance on the floor from the robot's root to the target [m], shape (num_envs,)."""
    robot: Articulation = env.scene[robot_name]
    return (scene_objects(env).positions[:, 0, :2] - robot.data.root_pos_w.torch[:, :2]).norm(dim=-1)


def scatter_layouts(
    robots: torch.Tensor,
    objects: int,
    floor: tuple[tuple[float, float], tuple[float, float]],
    object_margin: float,
    min_separation: float,
    start_clearance: float,
    standing: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw layouts of ``objects`` objects anywhere on a floor, apart from each other and from a robot.

    The objects are placed one after another. Each takes the first of :data:`SCATTER_TRIES` random places that is
    ``min_separation`` from the objects before it and ``start_clearance`` from the robot; where none is, it takes the
    place that comes nearest to that.

    Args:
        robots: Where each layout's robot stands [m], shape (count, 2).
        objects: Objects in a layout.
        floor: The x and y ranges of the floor [m].
        object_margin: Distance an object keeps from the floor's edge [m].
        min_separation: Least distance between two objects [m].
        start_clearance: Least distance between an object and the robot [m].
        standing: Where a layout's first objects already stand [m], shape (count, k, 2); the others are placed
            around them.
        generator: Source of the random places; the default generator if None.

    Returns:
        The objects' (x, y) positions [m], shape (count, objects, 2).
    """
    count, device = len(robots), robots.device
    low = torch.tensor([floor[0][0], floor[1][0]], device=device) + object_margin
    high = torch.tensor([floor[0][1], floor[1][1]], device=device) - object_margin
    placed = torch.zeros(count, objects, 2, device=device)
    rows = torch.arange(count, device=device)
    first = 0 if standing is None else standing.shape[1]
    if first:
        placed[:, :first] = standing
    for index in range(first, objects):
        tries = low + (high - low) * torch.rand(count, SCATTER_TRIES, 2, device=device, generator=generator)
        # How far each place is from what it must keep clear of, as a share of the distance it must keep.
        room = (tries - robots[:, None]).norm(dim=-1) / start_clearance
        if index:
            gaps = (tries[:, :, None] - placed[:, None, :index]).norm(dim=-1).amin(dim=-1)
            room = torch.minimum(room, gaps / min_separation)
        clear = room >= 1.0
        choice = torch.where(clear.any(dim=-1), clear.float().argmax(dim=-1), room.argmax(dim=-1))
        placed[:, index] = tries[rows, choice]
    return placed


def draw_reset_bank(
    rows: int,
    objects: int,
    distance_edges: Sequence[float],
    eccentricity_edges_deg: Sequence[float],
    floor: tuple[tuple[float, float], tuple[float, float]],
    robot_margin: float,
    object_margin: float,
    min_separation: float,
    start_clearance: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw, ahead of time, starts in which one object stands at a set distance and eccentricity from the robot.

    The bank has one cell for each range of distance and each range of eccentricity, with ``rows`` starts in it. In
    a start the robot stands anywhere on the floor with any heading, one object stands in the cell's range of
    distance from the robot's root and of angle from its heading, to either side, and the other objects are scattered
    over the rest of the floor (:func:`scatter_layouts`). Every start keeps ``min_separation`` between its objects
    and ``start_clearance`` between the robot and the other objects: a draw that does not is drawn again.

    Args:
        rows: Starts in a cell.
        objects: Objects in a start.
        distance_edges: Edges of the ranges of distance [m], increasing.
        eccentricity_edges_deg: Edges of the ranges of eccentricity [deg], increasing, within 0 to 180.
        floor: The x and y ranges of the floor [m].
        robot_margin: Distance the robot keeps from the floor's edge [m].
        object_margin: Distance an object keeps from the floor's edge [m].
        min_separation: Least distance between two objects [m].
        start_clearance: Least distance between the robot and the objects the start is not set about [m].
        seed: Seed of the draw: the same arguments give the same bank.

    Returns:
        The robots' (x, y) [m] and heading [rad], shape (cells, rows, 3), and the objects' (x, y) [m], shape
        (cells, rows, objects, 2), the object a start is set about first. Cells are ordered by distance, then by
        eccentricity.

    Raises:
        RuntimeError: The floor has too little room for the starts of a cell.
    """
    generator = torch.Generator().manual_seed(seed)
    corner = torch.tensor([floor[0][0], floor[1][0]])
    size = torch.tensor([floor[0][1], floor[1][1]]) - corner
    robots, layouts = [], []
    for near, far in itertools.pairwise(distance_edges):
        for inner, outer in itertools.pairwise(eccentricity_edges_deg):
            cell_robots, cell_layouts, drawn = [], [], 0
            for _ in range(BANK_TRIES):
                count = 4 * rows
                uniform = torch.rand(count, 6, generator=generator)
                position = corner + robot_margin + (size - 2.0 * robot_margin) * uniform[:, :2]
                heading = math.pi * (2.0 * uniform[:, 2] - 1.0)
                distance = near + (far - near) * uniform[:, 3]
                side = torch.where(uniform[:, 5] < 0.5, -1.0, 1.0)
                bearing = heading + side * torch.deg2rad(inner + (outer - inner) * uniform[:, 4])
                first = position + distance[:, None] * torch.stack((bearing.cos(), bearing.sin()), dim=-1)
                on_floor = ((first >= corner + object_margin) & (first <= corner + size - object_margin)).all(dim=-1)
                position, heading, first = position[on_floor], heading[on_floor], first[on_floor]
                layout = scatter_layouts(
                    position,
                    objects,
                    floor,
                    object_margin,
                    min_separation,
                    start_clearance,
                    standing=first[:, None],
                    generator=generator,
                )
                gaps = (layout[:, :, None] - layout[:, None]).norm(dim=-1) + 1.0e6 * torch.eye(objects)
                clear = gaps.flatten(start_dim=1).amin(dim=-1) >= min_separation
                if objects > 1:
                    clear &= (layout[:, 1:] - position[:, None]).norm(dim=-1).amin(dim=-1) >= start_clearance
                cell_robots.append(torch.cat((position, heading[:, None]), dim=-1)[clear])
                cell_layouts.append(layout[clear])
                drawn += int(clear.sum())
                if drawn >= rows:
                    break
            else:
                raise RuntimeError(
                    f"The floor has too little room for starts with an object {near} to {far} m away at"
                    f" {inner} to {outer} deg: {drawn} of {rows} found."
                )
            robots.append(torch.cat(cell_robots)[:rows])
            layouts.append(torch.cat(cell_layouts)[:rows])
    return torch.stack(robots), torch.stack(layouts)


class ScatterObjects(ObjectResets):
    """Scatters every kind of object over a floor, around a robot that starts anywhere on it.

    A reset state says where one object stands as the episode begins: in which range of distance from the robot, in
    which range of eccentricity (its angle from the robot's heading, up to 180 deg, so it may be outside the field of
    view or behind the robot), and whether that object is the target or one of the others. The rest stand anywhere
    else on the floor. The starts are drawn ahead of time (:func:`draw_reset_bank`), ``rows`` for each range of
    distance and eccentricity.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        params = cfg.params
        axes = {
            "role": RESET_ROLES,
            "distance": _ranges(params["distance_edges"], "m"),
            "eccentricity": _ranges(params["eccentricity_edges_deg"], "deg"),
        }
        super().__init__(cfg, env, axes)
        if len(self.names) < 2:
            raise ValueError("A start is set about the target or another object: the scene needs two objects.")
        robots, layouts = draw_reset_bank(
            params["rows"],
            len(self.names),
            params["distance_edges"],
            params["eccentricity_edges_deg"],
            params["floor"],
            params["robot_margin"],
            params["object_margin"],
            params["min_separation"],
            params["start_clearance"],
            params["bank_seed"],
        )
        self.robots, self.layouts = robots.to(env.device), layouts.to(env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        rows: int,
        distance_edges: Sequence[float],
        eccentricity_edges_deg: Sequence[float],
        min_separation: float,
        start_clearance: float,
        floor: tuple[tuple[float, float], tuple[float, float]],
        robot_margin: float,
        object_margin: float,
        bank_seed: int,
        sampling: str,
        history: int,
        target_success: float,
        concentration: float,
        temperature: float,
        objects_name: str = "objects",
        robot_name: str = "robot",
    ) -> None:
        env_ids, target, (role, distance, eccentricity) = self._draw_starts(env, env_ids, sampling)
        count, kinds = len(env_ids), len(self.names)
        cell = distance * len(self.axes["eccentricity"]) + eccentricity
        row = torch.randint(self.robots.shape[1], (count,), device=env.device)
        start, placed = self.robots[cell, row], self.layouts[cell, row].clone()
        # A bank's start is set about its first object. Where that is to be one of the other objects, the target
        # takes the place of one of them.
        about_other = role == RESET_ROLES.index("distractor")
        other = torch.randint(1, kinds, (count,), device=env.device)
        swapped = about_other.nonzero().flatten()
        first = placed[swapped, 0].clone()
        placed[swapped, 0] = placed[swapped, other[swapped]]
        placed[swapped, other[swapped]] = first
        self.set_about[env_ids] = torch.where(about_other, other, torch.zeros_like(other))

        self._stand_robot(env, env_ids, start[:, :2], start[:, 2])
        self._stand_objects(env_ids, target, torch.ones(count, kinds, dtype=torch.bool, device=env.device), placed)


class SlideObjects(ObjectResets):
    """Stands an episode's objects in a row and slides each along its own lane.

    The lanes are parallel lines along x, ``spacing`` apart and ``lane_length`` long. An episode's objects start side
    by side in the middle of their lanes, in a row across them, each of a different kind; one is the target. Every
    object then moves along its lane at a speed of its own, drawn once: uniform in ``-max_speed`` to ``max_speed``,
    the sign being the way it sets off, and it turns back at the lane's ends. The term moves the objects itself by
    writing their poses (:meth:`advance`): they are kinematic bodies with no collider the robot can touch, so nothing
    of their motion reaches the robot, and where they are matters only when a step's terminations, rewards and
    observations ask (:func:`scene_objects`).

    The robot starts near the middle, within ``start_half_width`` of the row along the lanes, clear of every other
    object and of the lanes they are about to move down.

    A reset state says how hard the episode is in four ways: whether the target starts inside the field of view
    (within ``in_view_deg`` of the robot's heading) or outside it (at least ``out_of_view_deg`` from it), how far the
    target is from the robot, how many objects are in the row, and how fast the target moves. The ``speed_ranges``
    ranges of the target's speed are equal parts of the range every object's speed is drawn from, so starts drawn
    uniformly give the target the same speeds as the other objects.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        params = cfg.params
        ranges = params["speed_ranges"]
        self.speed_edges = tuple(params["max_speed"] * index / ranges for index in range(ranges + 1))
        """Edges of the ranges of the target's speed [m/s]."""
        axes = {
            "view": VIEWS,
            "distance": _ranges(params["distance_edges"], "m"),
            "objects": tuple(f"{count} objects" for count in params["counts"]),
            "speed": _ranges(self.speed_edges, "m/s"),
        }
        super().__init__(cfg, env, axes)
        self.counts = torch.tensor(params["counts"], device=env.device)
        """Numbers of objects a row may have."""
        if self.counts.min() < 1 or self.counts.max() > len(self.names):
            raise ValueError(
                f"A row of {len(self.names)} kinds of object holds 1 to that many, not {params['counts']}."
            )
        self._moved_to = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        """The step of each episode that its objects have been moved to."""
        self._moved_at: int | None = None
        """The environment step at which the objects were last moved."""

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        spacing: float,
        lane_length: float,
        max_speed: float,
        speed_ranges: int,
        counts: Sequence[int],
        distance_edges: Sequence[float],
        in_view_deg: float,
        out_of_view_deg: float,
        start_half_width: float,
        start_clearance: float,
        lane_clearance: float,
        sampling: str,
        history: int,
        target_success: float,
        concentration: float,
        temperature: float,
        objects_name: str = "objects",
        robot_name: str = "robot",
    ) -> None:
        env_ids, target, (view, distance, number, speed) = self._draw_starts(env, env_ids, sampling)
        count, kinds, device = len(env_ids), len(self.names), env.device
        rows = torch.arange(count, device=device)

        # The first slots hold the row's objects. Each takes a different lane, the target any of them.
        objects = self.counts[number]
        present = torch.arange(kinds, device=device) < objects[:, None]
        lane = torch.rand(count, kinds, device=device).masked_fill(~present, 2.0).argsort(dim=-1).argsort(dim=-1)
        across = (lane - (objects[:, None] - 1) / 2.0) * spacing
        placed = torch.zeros(count, kinds, 2, device=device)
        placed[..., 1] = across

        velocity = torch.empty(count, kinds, device=device).uniform_(-max_speed, max_speed)
        edges = torch.tensor(self.speed_edges, device=device)
        fast = edges[speed] + (edges[speed + 1] - edges[speed]) * torch.rand(count, device=device)
        velocity[:, 0] = torch.where(torch.rand(count, device=device) < 0.5, -fast, fast)

        # The robot: at the state's distance from the target, near the middle of the lanes, clear of the other
        # objects and of the lanes they move down.
        edges = torch.tensor(distance_edges, device=device)
        away = edges[distance] + (edges[distance + 1] - edges[distance]) * torch.rand(count, device=device)
        angle = 2.0 * math.pi * torch.rand(count, START_TRIES, device=device)
        tries = placed[:, None, 0] + away[:, None, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
        others = present.clone()
        others[:, 0] = False
        gap = (tries[:, :, None] - placed[:, None]).norm(dim=-1)
        gap = gap.masked_fill(~others[:, None], math.inf).amin(dim=-1)
        beside = (tries[:, :, None, 1] - across[:, None]).abs().masked_fill(~others[:, None], math.inf).amin(dim=-1)
        # How well each place keeps what it must, one where it keeps it all.
        room = torch.minimum(gap / start_clearance, beside / lane_clearance).clamp(max=1.0)
        room = room - (tries[..., 0].abs() - start_half_width).clamp(min=0.0)
        good = room >= 1.0
        choice = torch.where(good.any(dim=-1), good.float().argmax(dim=-1), room.argmax(dim=-1))
        start = tries[rows, choice]

        # The heading: the target at a small angle from it, or at a large one, to either side.
        bearing = torch.atan2(placed[:, 0, 1] - start[:, 1], placed[:, 0, 0] - start[:, 0])
        uniform = torch.rand(count, device=device)
        inside = math.radians(in_view_deg) * uniform
        outside = math.radians(out_of_view_deg) + (math.pi - math.radians(out_of_view_deg)) * uniform
        offset = torch.where(view == VIEWS.index("in view"), inside, outside)
        offset = torch.where(torch.rand(count, device=device) < 0.5, -offset, offset)

        self.set_about[env_ids] = 0
        self._moved_to[env_ids] = 0
        self._stand_robot(env, env_ids, start, bearing - offset)
        self._stand_objects(env_ids, target, present, placed, velocity)

    def advance(self, env: ManagerBasedRLEnv) -> None:
        """Move every object along its lane to the present step of its episode, turning it back at the lane's ends."""
        if env.common_step_counter == self._moved_at:
            return
        self._moved_at = env.common_step_counter
        elapsed = (env.episode_length_buf - self._moved_to)[:, None] * env.step_dt
        self._moved_to[:] = env.episode_length_buf
        # A lane folded out into a line twice its length, where an object keeps its course: the second half is the
        # way back.
        half_length = self.cfg.params["lane_length"] / 2.0
        course = (self.positions[..., 0] + self.velocity * elapsed + half_length) % (4.0 * half_length)
        back = self.present & (course > 2.0 * half_length)
        along = torch.where(back, 3.0 * half_length - course, course - half_length)
        self.positions[..., 0] = torch.where(self.present, along, self.positions[..., 0])
        self.velocity = torch.where(back, -self.velocity, self.velocity)
        self._write(None)
