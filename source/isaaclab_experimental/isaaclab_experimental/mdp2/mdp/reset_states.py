# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset to stored reset states: the MDP2 event over :mod:`isaaclab.envs.reset`.

A :class:`ResetStates` composes three parts that are chosen independently:

- the states, a :class:`~isaaclab.envs.reset.ResetStateBuffer` that a source builds once at startup, after the
  startup events and their commit, so that generated states see the scene they randomized, and that recording
  extends with states visited during training;
- the choice, a :class:`~isaaclab.envs.reset.ResetStateSampler` that credits each ended episode to the state it
  started from and draws the next one from the use's random stream, unless a slot is pinned;
- the restore, which gathers the drawn states into the event's ``outputs``.

The outputs are the state: any writable fields, such as ``robot.joint_pos`` and ``object.root_link_pose_w``, and
commands, which are restored after the commands resample, so that their restored value stands. A source is a callable
``source(ctx, groups) -> {output: tensor}`` that returns, per output, ``(num_groups, num_states, ...)`` states for each
group of worlds, given the group of each world as ``groups``, ``(num_worlds,)``, or ``(num_states, ...)`` for one set
that every world shares, given None. Reset states per world are a group per world. :func:`get_reset_states` returns
the reset states of a use, to inspect, pin, or save them.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import warp as wp

from isaaclab.envs.reset import (
    BalancedStrataScoreCfg,
    BetaSamplingScoreCfg,
    ResetStateBuffer,
    ResetStateSampler,
    ResetStateSamplerCfg,
)
from isaaclab.utils import replace
from isaaclab.utils.warp import ProxyArray

from ..builder import MDPBuilder
from ..compiled import MDPState
from ..config import TaskCfg
from ..eager import TermContext
from ..plan import Call
from ..runtime import actions_capturable, apply_actions, process_actions, startup
from ..terms import Implementation, Term


@dataclass
class RecordVisited:
    """Record states that the worlds visit during training as extra reset states of their own.

    Each step, a world that did not terminate records its outputs with ``probability``, and only where the
    ``record_if`` input, if bound, is above 0.5. Records go to ``num_states`` extra slots per world, the oldest
    replaced first; they start as copies of the source's states, so that every slot can be drawn from the start, and
    the copied states are drawn about twice as often until their copies are recorded over. A replaced slot forgets its
    outcomes and starts at the success rate that the sampler's first score targets, so that new states are tried.
    """

    num_states: int
    probability: float


@dataclass(eq=False)
class FromTensors:
    """Reset states given as tensors, such as demonstrations.

    ``states`` maps each output to ``(num_groups, num_states, ...)`` states, ``(num_worlds, num_states, ...)`` for
    states per world, or ``(num_states, ...)`` if shared, in the frame the event restores: poses relative to the
    environment origins when the use binds ``env_origins``.
    """

    states: Mapping[str, torch.Tensor]

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        return {name: value.to(ctx.rng.device) for name, value in self.states.items()}

    def __eq__(self, other: object) -> bool:
        # Equal states, element by element, as the builder and migrate compare params.
        if not isinstance(other, FromTensors):
            return NotImplemented
        mine, theirs = self.states, other.states
        return mine.keys() == theirs.keys() and all(
            mine[name].shape == theirs[name].shape
            and mine[name].dtype == theirs[name].dtype
            and mine[name].device == theirs[name].device
            and torch.equal(mine[name], theirs[name])
            for name in mine
        )


@dataclass
class FromFile:
    """Reset states that :meth:`ResetStates.save` wrote, such as a separate generation run."""

    path: str | Path

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        saved = torch.load(self.path, map_location=ctx.rng.device, weights_only=True)
        # The labels the groups were numbered from, such as prototype IDs, so that states fit the same objects.
        held, labels = saved["groups"], ctx.cache.get("group_labels")
        if (held is None) != (groups is None) or groups is not None and not torch.equal(held, groups):
            raise ValueError(f"{self.path} holds {_describe(held)}, but the event needs {_describe(groups)}.")
        held_labels = saved.get("labels")
        if labels is not None and (held_labels is None or not torch.equal(held_labels, labels)):
            raise ValueError(f"{self.path} holds states of other groups, such as other objects, than the event's.")
        return saved["states"]


def _describe(groups: torch.Tensor | None) -> str:
    if groups is None:
        return "shared reset states"
    num_groups = int(groups.max()) + 1
    if num_groups == len(groups):
        return f"reset states of {len(groups)} worlds"
    return f"reset states of {num_groups} groups over {len(groups)} worlds"


def prototype_groups(ctx: TermContext) -> torch.Tensor:
    """Group the worlds by the prototype combination that the scene cloned into them, such as the object each world
    spawned, as MDP1's lift reset does: worlds of a group share their reset states and their success statistics."""
    layout = ctx.scene_data.sim.get_clone_plan().topology.world_prototype_layout
    return torch.as_tensor(layout, device=ctx.rng.device)


class StateGenerator:
    """A reset state generator task bound to a scene, rolled to propose reset states.

    Each :meth:`roll` resets the scene's assets and sensors, then every world through the task's reset events,
    commits them to the scene, and evaluates its terminations, which reject states. With ``steps``, it then steps the
    simulation as many control steps, with zero actions, such as to let an object settle, and evaluates the
    terminations after each: a termination at any step rejects the state. The scene then holds the proposals.

    With ``capture`` and scene data that supports capture, the first roll runs eagerly. Later rolls replay a CUDA
    graph for the proposal and another for each control step. The task's terms must be safe to capture, see
    :class:`~isaaclab_experimental.mdp2.Term`. Newton MPM scene data sets ``generator_capturable=False``, so every
    generator roll runs eagerly even when the environment step uses CUDA graphs.
    """

    def __init__(
        self, task: TaskCfg, scene_data: Any, device: str, seed: int = 0, steps: int = 0, capture: bool = True
    ) -> None:
        builder = MDPBuilder(scene_data.schema)
        builder.add_task(task)
        self.mdp = builder.finalize(device=device, backend="warp")
        self.state, self.transition = self.mdp.state(scene_data, seed=seed), self.mdp.transition()
        self._mask = ProxyArray(wp.ones(self.mdp.num_worlds, dtype=wp.bool, device=device))
        self._commit = functools.partial(scene_data.commit, self._mask.warp)
        startup(self.mdp, self.state, self._commit)
        self._scene_data, self._steps = scene_data, steps
        actions = ProxyArray(wp.zeros((self.mdp.num_worlds, self.mdp.action_dim), dtype=wp.float32, device=device))
        # Stored roll callbacks must not retain the generator. Otherwise cyclic GC can destroy
        # its CUDA memory pool during a later generator's graph capture.
        mdp, state = self.mdp, self.state
        apply = functools.partial(apply_actions, mdp, state, actions)

        def simulate() -> None:
            process_actions(mdp, state, actions)
            scene_data.simulate(apply)

        terminated = self.transition.terminated.torch
        self._rejected = torch.zeros(self.mdp.num_worlds, dtype=torch.bool, device=device)

        # The work of a roll, each item with whether a graph can capture it, as an environment steps.
        # Scene data that cannot capture, such as a test's, says nothing of what can be.
        capturable = functools.partial(getattr, scene_data)
        launches = self.mdp.launches
        reset_call = Call(self.state, mask=self._mask, commit=self._commit)
        evaluate_call = Call(self.state, transition=self.transition, observations=self.transition.observations)
        evaluation = [(launch.capturable, functools.partial(launch, evaluate_call)) for launch in launches.evaluate]
        self._proposal = [
            (capturable("reset_capturable", False), functools.partial(scene_data.reset, self._mask.warp)),
            *[(launch.capturable, functools.partial(launch, reset_call)) for launch in launches.reset],
            (capturable("writes_capturable", False), functools.partial(self._commit, self.mdp.final_reset_writes)),
            *evaluation,
            (True, functools.partial(self._rejected.copy_, terminated)),
        ]
        self._physics_capturable = capturable("physics_capturable", False) and actions_capturable(self.mdp)
        self._settle_step = [
            (self._physics_capturable, simulate),
            *evaluation,
            (True, functools.partial(self._rejected.logical_or_, terminated)),
        ]
        self._capture = (
            capture
            and hasattr(scene_data, "capture")
            and getattr(scene_data, "generator_capturable", True)
            and wp.get_device(device).is_cuda
        )
        self._pool = torch.cuda.MemPool() if self._capture else None  # Torch memory that the graphs use
        self._runs: tuple[list[Callable[[], None]], list[Callable[[], None]]] | None = None
        self._rolled = False

    def roll(self) -> torch.Tensor:
        """Propose a state in every world and return which ones no termination rejects, ``(num_worlds,)``."""
        captured = False
        if self._runs is None and self._capture and self._rolled:
            # The first roll loaded every kernel module, so the capture records launches only. Capturing did the host
            # work of the physics steps of one control step.
            capture = functools.partial(self._scene_data.capture, pool=self._pool)
            self._runs, captured = (capture(self._proposal), capture(self._settle_step) if self._steps else []), True
        proposal, settle_step = self._runs or ([work for _, work in self._proposal], None)
        for run in proposal:
            run()
        for step in range(self._steps):
            if settle_step is None:
                for _, work in self._settle_step:
                    work()
                continue
            for run in settle_step:
                run()
            if self._physics_capturable and not (captured and step == 0):
                # The graph replayed the physics steps, but not their host work, such as counting them.
                self._scene_data.sim.after_replay(self._scene_data.physics_steps)
        self._rolled = True
        return ~self._rejected

    @property
    def is_captured(self) -> bool:
        """Whether the rolls replay CUDA graphs, which they do from the second roll on where they capture."""
        return self._runs is not None

    def field(self, selector: Any) -> torch.Tensor:
        """Return the proposed values of a field of the MDP, such as a command that the generator samples. A command
        of a subtask, such as ``commands.pick.goal``, is the generator's command of the same name, ``commands.goal``."""
        local = dataclasses.replace(selector, field=selector.field.rpartition(".")[2])
        for key in (selector, local):
            if key in self.state.arrays:
                return self.state.arrays[key].torch
        raise ValueError(f"The generator task must define '{local}', which the event restores.")


@dataclass
class FromTask:
    """Generate reset states by rejection sampling the reset events of a generator ``task``.

    The task's reset events draw a state in every world, and the states that none of its terminations reject are
    kept. If the task has a ``descriptor`` observation group, ``oversample_factor`` times as many states are harvested
    and the ones most spread over the descriptor are kept.

    With ``strata``, outputs of shared states and their numbers of categories, such as an object's
    ``mesh_variant_ids``, each stratum gets an even share of the distinct states that the generator proposes in it, as
    MDP1's AlphaNIST reset collects them: at most ``max_attempts_per_stratum`` proposals each if given, after which a
    stratum with a state keeps what it got. The remaining states are the other distinct ones, sparsest strata first.
    A stratum without states is an error.
    """

    task: TaskCfg
    num_states: int
    oversample_factor: float = 2.0
    max_rolls: int = 2000
    steps: int = 0
    strata: Mapping[str, int] | None = None
    max_attempts_per_stratum: int | None = None

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        num_worlds, device = ctx.num_worlds, ctx.rng.device
        group = groups if groups is not None else torch.zeros(num_worlds, dtype=torch.long, device=device)
        num_groups = int(group.max()) + 1
        if self.num_states < 1 or self.oversample_factor < 1.0:
            raise ValueError("FromTask must harvest at least as many states as it keeps, and keep at least one.")
        generator = StateGenerator(self.task, ctx.scene_data, str(device), seed=int(ctx.rng[0]), steps=self.steps)
        descriptor = generator.transition.observations.get("descriptor")
        if self.strata is not None and (groups is not None or descriptor is not None):
            raise ValueError("FromTask stratifies shared reset states, without a descriptor.")
        size = self.num_states if descriptor is None else round(self.num_states * self.oversample_factor)
        # Scene outputs are read from the scene the generator writes; commands from the generator's own state.
        fields = {
            name: value if ctx.selectors[name].scene else generator.field(ctx.selectors[name])
            for name, value in ctx.outputs.items()
        }
        if descriptor is not None:
            fields["descriptor"] = descriptor.torch
        # World-frame poses are kept relative to the environment origins when the use binds them.
        origins = ctx.inputs.get("env_origins")
        poses = _world_poses(ctx) if origins is not None else set()

        if self.strata is not None:
            return _harvest_strata(self, generator, fields, origins, poses)

        harvest = {name: value.new_zeros(num_groups, size, *value.shape[1:]) for name, value in fields.items()}
        filled = torch.zeros(num_groups, dtype=torch.long, device=device)
        worlds = torch.arange(num_worlds, device=device)
        for _ in range(self.max_rolls):
            accepted = generator.roll()
            values = {name: _minus_origin(value, origins) if name in poses else value for name, value in fields.items()}
            # Each group takes its accepted worlds in order, into its next free slots.
            take = worlds[accepted]
            order = torch.argsort(group[take], stable=True)
            take = take[order]
            members = group[take]
            starts = torch.searchsorted(members, members)  # index of the first accepted world of each one's group
            slot = filled[members] + torch.arange(len(take), device=device) - starts
            keep = slot < size
            take, members, slot = take[keep], members[keep], slot[keep]
            for name, value in values.items():
                harvest[name][members, slot] = value[take]
            filled += torch.bincount(members, minlength=num_groups)
            if (filled == size).all():
                break
        else:
            raise RuntimeError(
                f"FromTask harvested fewer than {size} valid reset states after {self.max_rolls} rolls of the"
                f" generator ({filled.min().item()} in the worst group)."
            )

        if descriptor is not None:
            # Keep the most spread states, each descriptor axis rescaled to unit span so that all axes count.
            points = harvest.pop("descriptor")
            span = (points.amax(dim=(0, 1)) - points.amin(dim=(0, 1))).clamp(min=1e-6)
            kept = _farthest_points(points / span, self.num_states)
            rows = torch.arange(num_groups, device=device)
            harvest = {name: value[rows[:, None], kept] for name, value in harvest.items()}
        return harvest if groups is not None else {name: value[0] for name, value in harvest.items()}


@dataclass
class FromSources:
    """Shared reset states from several sources, one after the other, such as a :class:`FromTask` for each reset
    strategy, whose generators may step the physics differently. Each source draws from its own random stream."""

    sources: Sequence[Callable[[TermContext, torch.Tensor | None], dict[str, torch.Tensor]]]

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        if groups is not None or not self.sources:
            raise ValueError("FromSources concatenates the shared reset states of at least one source.")
        # Generators seed from the first world's stream, so each source's own offset keeps their draws apart.
        parts = [
            source(dataclasses.replace(ctx, rng=ctx.rng + 7919 * i), None) for i, source in enumerate(self.sources)
        ]
        if any(part.keys() != parts[0].keys() for part in parts):
            raise ValueError("Every source of FromSources must return states for the same outputs.")
        return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


def _harvest_strata(
    source: FromTask,
    generator: StateGenerator,
    fields: Mapping[str, torch.Tensor],
    origins: torch.Tensor | None,
    poses: Collection[str],
) -> dict[str, torch.Tensor]:
    """Harvest shared states with an even share for each stratum, then fill the rest sparsest strata first."""
    strata, capacity = dict(source.strata), source.num_states
    if not set(strata) <= fields.keys():
        raise ValueError(f"FromTask strata {sorted(strata)} must be outputs of the event, {sorted(fields)}.")
    num_strata = math.prod(strata.values())
    quota = capacity // num_strata
    if quota < 1:
        raise ValueError(f"FromTask needs at least one state for each of its {num_strata} strata.")
    budget = source.max_attempts_per_stratum
    device = next(iter(fields.values())).device
    attempts = torch.zeros(num_strata, dtype=torch.long, device=device)
    # Distinct accepted states, flattened, with their strata, in the order they were proposed.
    rows = torch.empty(0, sum(value[0].numel() for value in fields.values()), device=device)
    labels = torch.empty(0, dtype=torch.long, device=device)
    for _ in range(source.max_rolls):
        accepted = generator.roll()
        values = {name: _minus_origin(value, origins) if name in poses else value for name, value in fields.items()}
        stratum = _strata({name: values[name] for name in strata}, strata)
        # A stratum takes the proposals that its budget allows; it stops counting once it is full.
        counts = torch.bincount(labels, minlength=num_strata)
        within = _ranks(stratum)
        # As in MDP1, the budget limits filling a stratum up to its share, not finding its first state.
        allowed = (
            accepted if budget is None else accepted & ((attempts[stratum] + within < budget) | (counts == 0)[stratum])
        )
        attempts += torch.bincount(stratum, minlength=num_strata) * (counts < quota)
        if budget is not None:
            attempts.clamp_(max=budget)
        flat = torch.cat([value.reshape(len(value), -1).float() for value in values.values()], dim=1)
        rows, labels = _distinct(torch.cat((rows, flat[allowed])), torch.cat((labels, stratum[allowed])), len(rows))
        # A stratum keeps no more states than it could ever contribute, the capacity less the others' shares.
        rank = _ranks(labels)
        shares = torch.bincount(labels, minlength=num_strata).clamp(max=quota)
        keep = rank < capacity - (shares.sum() - shares)[labels]
        rows, labels = rows[keep], labels[keep]
        counts = torch.bincount(labels, minlength=num_strata)
        exhausted = counts >= quota if budget is None else (counts >= quota) | (attempts >= budget) & (counts > 0)
        if exhausted.all() and len(rows) >= capacity:
            break
    else:
        counts = torch.bincount(labels, minlength=num_strata)
        if (counts == 0).any() or len(rows) < capacity:
            raise RuntimeError(
                f"FromTask harvested {len(rows)} of {capacity} distinct reset states after {source.max_rolls} rolls,"
                f" with {int((counts == 0).sum())} of {num_strata} strata empty."
            )
    counts = torch.bincount(labels, minlength=num_strata)
    if (counts == 0).any():
        raise RuntimeError(f"FromTask found no valid state in {int((counts == 0).sum())} of {num_strata} strata.")
    # Each stratum keeps its first ``quota`` states, then the others fill the rest by their rank in their stratum.
    rank = _ranks(labels)
    kept = torch.argsort(torch.where(rank < quota, 0, rank), stable=True)[:capacity]
    kept = kept[torch.argsort(labels[kept], stable=True)]
    states, start = {}, 0
    for name, value in fields.items():
        width = value[0].numel()
        states[name] = rows[kept, start : start + width].to(value.dtype).view(capacity, *value.shape[1:])
        start += width
    return states


def _ranks(labels: torch.Tensor) -> torch.Tensor:
    """Return the rank of each element among the earlier elements of its label."""
    order = torch.argsort(labels, stable=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=labels.device) - torch.searchsorted(labels[order], labels[order])
    return rank


def _distinct(rows: torch.Tensor, labels: torch.Tensor, kept: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop the rows that repeat an earlier row of the same stratum, keeping the first ``kept`` rows, which are
    distinct already, and the order."""
    keyed = torch.cat((labels[:, None].to(rows.dtype), rows), dim=1)
    _, inverse = torch.unique(keyed, dim=0, return_inverse=True)
    first = torch.full((int(inverse.max()) + 1 if len(inverse) else 0,), len(rows), device=rows.device)
    first.scatter_reduce_(0, inverse, torch.arange(len(rows), device=rows.device), reduce="amin")
    keep = first[inverse] == torch.arange(len(rows), device=rows.device)
    keep[:kept] = True
    return rows[keep], labels[keep]


def _farthest_points(points: torch.Tensor, count: int) -> torch.Tensor:
    """Return, for each batch of ``points`` of shape ``(batch, n, dim)``, the indices of ``count`` points chosen by
    greedy farthest-point selection: from the first point, each next one is the farthest from those chosen."""
    batch = torch.arange(len(points), device=points.device)
    chosen = torch.zeros(len(points), count, dtype=torch.long, device=points.device)
    nearest = torch.full(points.shape[:2], float("inf"), device=points.device)
    farthest = torch.zeros(len(points), dtype=torch.long, device=points.device)
    for k in range(count):
        chosen[:, k] = farthest
        nearest = torch.minimum(nearest, (points - points[batch, farthest][:, None]).norm(dim=-1))
        farthest = nearest.argmax(dim=-1)
    return chosen


class ResetStates:
    """The reset states of a reset event, the sampler that chooses among them, and the worlds' current choices.

    Slots are numbered within a group's reset states, a world's for states per world, or within the shared ones. Get
    it with :func:`get_reset_states`. Reading allocates and synchronizes; :meth:`pin` and the event's hooks do not, and
    pinned slots restore inside the step's CUDA graph.
    """

    def __init__(
        self,
        states: Mapping[str, torch.Tensor],
        outputs: Mapping[str, wp.array],
        sampler: ResetStateSamplerCfg,
        *,
        groups: torch.Tensor | None,
        commands: Collection[str],
        labels: torch.Tensor | None,
        origins: wp.array | None,
        poses: Collection[str],
        uniform: bool,
        credits: bool,
        default_reset_probability: float,
        record: RecordVisited | None,
        strata: torch.Tensor | None = None,
        strata_shape: tuple[int, ...] | None = None,
    ) -> None:
        first = next(iter(outputs.values()))
        num_worlds, device = first.shape[0], first.device
        shared = groups is None
        filled = next(iter(states.values())).shape[0 if shared else 1]
        recorded = 0 if record is None else record.num_states
        self.num_worlds, self.shared, self.size = num_worlds, shared, filled + recorded
        # Commands are restored after they resample, the scene before, so that the later reset events see it.
        self.commands = tuple(name for name in outputs if name in commands)
        self.groups = groups  # The group of each world, None if shared
        self.labels = labels  # The labels the groups were numbered from, such as prototype IDs, if given
        self._uniform = uniform  # Uniform draws use no outcome history
        self.tracks_steps = credits or record is not None  # Whether the update hook runs each step
        self.num_groups = 1 if shared else int(groups.max()) + 1
        self._group = torch.zeros(num_worlds, dtype=torch.long, device=wp.device_to_torch(device))
        if not shared:
            self._group.copy_(groups)
        self._filled, self._record, self._default = filled, record, float(default_reset_probability)

        # Recorded slots start as copies of the source's states, so every slot can be drawn from the start.
        cycle = torch.arange(self.size, device=states[next(iter(states))].device) % filled
        rows = {}
        for name, value in states.items():
            value = value[cycle] if shared else value[:, cycle]
            rows[name] = wp.from_torch(
                value.reshape(-1, *value.shape[1 if shared else 2 :]).contiguous(), dtype=outputs[name].dtype
            )
        scene_rows = {name: value for name, value in rows.items() if name not in self.commands}
        self.buffer = ResetStateBuffer(scene_rows) if scene_rows else None
        command_rows = {name: rows[name] for name in self.commands}
        self.command_buffer = ResetStateBuffer(command_rows) if command_rows else None
        sampler_cfg, metrics = sampler, None
        if strata is not None:
            score = BalancedStrataScoreCfg(
                strata_shape=strata_shape, scores=sampler.scores, uniform_weight=sampler.uniform_weight
            )
            sampler_cfg = replace(sampler, scores=[score], uniform_weight=0.0)
            metrics = {"strata": wp.from_torch(strata.int().contiguous())}
        self.sampler = ResetStateSampler(
            sampler_cfg,
            num_worlds,
            self.size * self.num_groups,
            device,
            group_ids=None if shared else wp.from_torch(self._group.int()),
            num_groups=self.num_groups,
            metrics=metrics,
        )
        self.strata = strata  # The stratum of each slot, if the event balances strata
        self._strata_shape = strata_shape
        scores = [score for score in sampler.scores if isinstance(score, BetaSamplingScoreCfg)]
        self._prior = scores[0].target if scores else 0.0

        # Scene outputs stay bound; commands are the state's, which the hooks get.
        self._outputs = {name: value for name, value in outputs.items() if name not in self.commands}
        self._origins = origins
        # World-frame poses, which restore shifts by the origins: one per world, or more, such as of bodies.
        self._poses = {name: outputs[name] for name in poses}
        zeros = functools.partial(wp.zeros, num_worlds, device=device)
        self._requests = wp.full(num_worlds, -1, dtype=wp.int32, device=device)
        self._restored, self._credit, self._valid = zeros(dtype=wp.bool), zeros(dtype=wp.bool), zeros(dtype=wp.bool)
        self._ended = zeros(dtype=wp.bool)  # the worlds whose episodes ended at their last step
        self._writes = zeros(dtype=wp.bool)  # the worlds that this reset restores
        self._recording, self._record_rows = zeros(dtype=wp.bool), zeros(dtype=wp.int32)
        self._cursor = zeros(dtype=wp.int32)
        # Recording stores poses relative to the origins, from copies of the outputs.
        self._record_values = {
            name: wp.empty_like(value) if name in self._poses else value for name, value in self._outputs.items()
        }

    @property
    def states(self) -> dict[str, torch.Tensor]:
        """Copies of the stored states, ``(num_groups, size, ...)`` per output, ``(num_worlds, size, ...)`` for states
        per world, or ``(size, ...)`` if shared. Poses are relative to the environment origins when the use binds
        them."""
        buffers = [buffer for buffer in (self.buffer, self.command_buffer) if buffer is not None]
        rows = {name: value.torch for buffer in buffers for name, value in buffer.states.items()}
        return (
            rows
            if self.shared
            else {name: value.view(self.num_groups, self.size, *value.shape[1:]) for name, value in rows.items()}
        )

    @property
    def success_rate(self) -> torch.Tensor:
        """Recent success rate of each slot, ``(num_groups, size)``, or ``(size,)`` if shared."""
        return self._per_slot(self.sampler.success_rate.torch)

    @property
    def stratum_probabilities(self) -> torch.Tensor | None:
        """Probability that the next draw picks each stratum, in the shape of the event's ``strata``, or None."""
        if self.strata is None:
            return None
        probabilities = torch.zeros(math.prod(self._strata_shape), device=self.strata.device)
        return probabilities.index_add_(0, self.strata, self.sampler.probabilities.torch).view(self._strata_shape)

    @property
    def episode_counts(self) -> torch.Tensor:
        """Episodes that started from each slot since it was stored, ``(num_groups, size)`` or ``(size,)``."""
        return self._per_slot(self.sampler.episode_counts.torch)

    @property
    def probabilities(self) -> torch.Tensor:
        """Probability that the next draw picks each slot, ``(num_groups, size)`` or ``(size,)``.

        With groups, a slot's probability is that of a draw by a world of its group."""
        return self._per_slot(self.sampler.probabilities.torch)

    @property
    def started_from(self) -> torch.Tensor:
        """The slot each world's episode started from, ``(num_worlds,)``; -1 for a default reset or before the first
        reset."""
        indices = self.sampler.indices.torch.long()
        slots = indices - self._group * self.size
        return torch.where(wp.to_torch(self._restored) & (indices >= 0), slots, -1)

    def pin(self, slots: torch.Tensor) -> None:
        """Reset the worlds to the given slots at their next resets, ``(num_worlds,)``, -1 to draw as usual.

        The pins hold until replaced or :meth:`unpin`. A slot out of range leaves the world's reset unchanged and sets
        the sampler's ``invalid_requests``. Pinned episodes are credited like drawn ones.
        """
        requests = wp.to_torch(self._requests)
        slots = slots.to(requests.device, torch.int32)
        if not self.shared:
            in_range = (slots >= 0) & (slots < self.size)
            rows = self._group.int() * self.size + slots
            slots = torch.where(in_range, rows, torch.where(slots < 0, -1, self.size * self.num_groups))
        requests.copy_(slots)

    def unpin(self) -> None:
        """Draw every world's reset states as usual again."""
        wp.to_torch(self._requests).fill_(-1)

    def save(self, path: str | Path) -> None:
        """Save the states, for a later run to load with :class:`FromFile`."""
        torch.save({"states": self.states, "groups": self.groups, "labels": self.labels}, path)

    def restore(self, mask: wp.array, rng: wp.array, succeeded: wp.array | None) -> None:
        """Credit the ended episodes, choose the next starts, and write the restored ones to the outputs."""
        wp.launch(
            _choose_starts,
            mask.shape,
            [
                mask,
                rng,
                self._requests,
                self._default,
                self._ended,
                self._credit,
                self._valid,
                self._restored,
                self._writes,
            ],
            device=mask.device,
        )
        success = None if self._uniform else succeeded
        self.sampler.reset(
            mask, success=success, valid=self._valid, state_ids=self._requests, rng=rng, sample_unrequested=True
        )
        # A rejected request leaves the world's reset as the earlier events wrote it.
        wp.launch(
            _skip_invalid,
            mask.shape,
            [self.sampler.invalid_requests.warp, self._writes, self._restored, self._credit],
            device=mask.device,
        )
        if self.buffer is not None:
            self.buffer.get_state(self.sampler.indices, out=self._outputs, mask=self._writes)
        for pose in self._poses.values():
            _shift(self._writes, self._origins, pose, pose, 1.0)

    def restore_commands(self, commands: Mapping[str, wp.array]) -> None:
        """Write the restored commands, after the commands resample, in the worlds that :meth:`restore` restored."""
        if self.command_buffer is not None:
            self.command_buffer.get_state(self.sampler.indices, out=dict(commands), mask=self._writes)

    def step(
        self,
        mask: wp.array | None,
        rng: wp.array,
        terminated: wp.array,
        time_out: wp.array,
        record_if: wp.array | None,
        commands: Mapping[str, wp.array],
    ) -> None:
        """Note the masked worlds whose episodes ended, and record the states of those selected into their oldest
        recorded slots."""
        record = self._record
        wp.launch(
            _after_step,
            self.num_worlds,
            [
                mask,
                rng,
                terminated,
                time_out,
                record_if,
                0.0 if record is None else record.probability,
                self._filled,
                0 if record is None else record.num_states,
                self.size,
                self.sampler.indices.warp,
                self._cursor,
                self._ended,
                self._credit,
                self._recording,
                self._record_rows,
            ],
            device=rng.device,
        )
        if record is None:
            return
        for name, pose in self._poses.items():
            _shift(self._recording, self._origins, pose, self._record_values[name], -1.0)
        self.sampler.forget(self._record_rows, self._recording, success_rate=self._prior)
        if self.buffer is not None:
            self.buffer.set_state(self._record_rows, self._record_values, mask=self._recording)
        if self.command_buffer is not None:
            self.command_buffer.set_state(self._record_rows, dict(commands), mask=self._recording)

    def _per_slot(self, values: torch.Tensor) -> torch.Tensor:
        return values.clone() if self.shared else values.view(self.num_groups, self.size).clone()


def get_reset_states(state: MDPState, use: str = "events.reset") -> ResetStates:
    """Return the reset states of a :data:`reset_to_states` use, by its name in the schedule."""
    cache = state.caches.get(use, {})
    if "reset_states" not in cache:
        raise KeyError(f"'{use}' is not a reset_to_states use. Uses with a cache: {sorted(state.caches)}.")
    return cache["reset_states"]


def _init(
    ctx: TermContext,
    *,
    source: Callable[[TermContext, torch.Tensor | None], dict[str, torch.Tensor]],
    sampler: ResetStateSamplerCfg | None = None,
    shared: bool = False,
    groups: Callable[[TermContext], torch.Tensor] | None = None,
    default_reset_probability: float = 0.0,
    record: RecordVisited | None = None,
    strata: Mapping[str, int] | None = None,
) -> None:
    """Build the reset states once from the source, then the sampler and bind the outputs it restores."""
    outputs = {name: _warp_view(ctx, name) for name in ctx.outputs}
    poses = _world_poses(ctx)
    has_poses = bool(poses)
    if shared and groups is not None:
        raise ValueError("Reset states are either shared or per group of worlds, not both.")
    if (shared or groups is not None) and "env_origins" not in ctx.inputs and has_poses:
        raise ValueError(
            "Shared or grouped reset states with poses need the env_origins input, so that poses transfer across"
            " worlds."
        )
    if strata is not None and (not shared or not strata or not set(strata) <= ctx.outputs.keys()):
        raise ValueError("strata name outputs of shared reset states, such as an object's mesh_variant_ids.")
    if record is not None and (shared or groups is not None or record.num_states < 1):
        raise ValueError("Recording needs reset states per world and at least one slot.")
    if sampler is not None and sampler.scores and "succeeded" not in ctx.inputs:
        raise ValueError("A sampler with scores needs the succeeded input, to score the states by their outcomes.")
    credits = sampler is not None and "succeeded" in ctx.inputs
    if (credits or record is not None) and not {"terminated", "time_out"} <= ctx.inputs.keys():
        raise ValueError(
            "Crediting or recording needs the terminated and time_out inputs (mdp2.terminated, mdp2.time_out), so"
            " that only ended episodes are credited and states that end episodes are not recorded."
        )
    if not 0.0 <= default_reset_probability <= 1.0:
        raise ValueError(f"default_reset_probability must be in [0, 1], got {default_reset_probability}.")
    device = ctx.rng.device
    labels = None
    if shared:
        group = None
    elif groups is not None:
        # Number the groups 0, 1, ..., so that any labels work; the labels are saved with the states.
        labels = ctx.cache["group_labels"] = torch.as_tensor(groups(ctx), device=device)
        group = torch.unique(labels, return_inverse=True)[1]
        if group.shape != (ctx.num_worlds,):
            raise ValueError(f"groups must give one group per world, got shape {tuple(group.shape)}.")
    else:
        group = torch.arange(ctx.num_worlds, device=device)
    states = source(ctx, group)
    if states.keys() != outputs.keys():
        raise ValueError(f"The source returned states for {sorted(states)}, but the event writes {sorted(outputs)}.")
    leading = 1 if shared else 2
    num_groups = 0 if shared else int(group.max()) + 1
    if (
        len({value.shape[leading - 1] for value in states.values()}) != 1
        or not shared
        and any(value.shape[0] != num_groups for value in states.values())
    ):
        raise ValueError("Every output needs the same number of states, per group of worlds unless they are shared.")
    for name, value in states.items():
        output = ctx.outputs[name]
        if value.shape[leading:] != output.shape[1:] or value.dtype != output.dtype or not value.isfinite().all():
            raise ValueError(
                f"The reset states for {name} must be finite {output.dtype} with trailing shape"
                f" {tuple(output.shape[1:])}, got {value.dtype} {tuple(value.shape)}."
            )

    strata_shape = None if strata is None else tuple(strata.values())
    stratum = None if strata is None else _strata(states, strata)
    origins = ctx.inputs.get("env_origins")
    reset_states = ResetStates(
        states,
        outputs,
        sampler if sampler is not None else ResetStateSamplerCfg(history_length=1, scores=[]),
        groups=group,
        commands={name for name in outputs if not ctx.selectors[name].scene},
        labels=labels,
        origins=None if origins is None else wp.from_torch(origins.contiguous(), dtype=wp.vec3f),
        poses=poses if origins is not None else (),
        uniform=sampler is None,
        credits=credits,
        default_reset_probability=default_reset_probability,
        record=record,
        strata=stratum,
        strata_shape=strata_shape,
    )
    ctx.cache["reset_states"] = reset_states
    # Load every kernel and the sampler's sort and scan scratch before a graph captures the hooks: a step and a reset
    # of no worlds.
    nothing = wp.zeros(ctx.num_worlds, dtype=wp.bool, device=reset_states.sampler.device)
    rng, inputs = _as_warp(ctx.rng), ctx.inputs
    commands = {name: outputs[name] for name in reset_states.commands}
    reset_states.restore(nothing, rng, _as_warp(inputs.get("succeeded")))
    reset_states.restore_commands(commands)
    if reset_states.tracks_steps:
        ended = (_as_warp(inputs[name]) for name in ("terminated", "time_out"))
        reset_states.step(nothing, rng, *ended, _as_warp(inputs.get("record_if")), commands)


def _strata(states: Mapping[str, torch.Tensor], strata: Mapping[str, int]) -> torch.Tensor:
    """Return the stratum of each shared state: the flat index of its categories, the values of the ``strata``
    outputs, over the category counts."""
    stratum = None
    for name, size in strata.items():
        values = states[name].reshape(len(states[name]), -1)
        if values.shape[1] != 1 or (values != values.round()).any() or (values < 0).any() or (values >= size).any():
            raise ValueError(f"The strata output '{name}' must hold one category in [0, {size}) per state.")
        category = values[:, 0].long()
        stratum = category if stratum is None else stratum * size + category
    return stratum


def _restore(
    mask: wp.array | torch.Tensor,
    cache: dict[str, Any],
    rng: wp.array | torch.Tensor,
    succeeded: wp.array | torch.Tensor | None = None,
    **_: Any,
) -> None:
    cache["reset_states"].restore(_as_warp(mask), _as_warp(rng), _as_warp(succeeded))


def _restore_commands(cache: dict[str, Any], **arguments: Any) -> None:
    reset_states: ResetStates = cache["reset_states"]
    reset_states.restore_commands({name: _as_warp(arguments[name]) for name in reset_states.commands})


def _step(
    mask: wp.array | torch.Tensor | None,
    cache: dict[str, Any],
    rng: wp.array | torch.Tensor,
    terminated: wp.array | torch.Tensor | None = None,
    time_out: wp.array | torch.Tensor | None = None,
    record_if: wp.array | torch.Tensor | None = None,
    **arguments: Any,
) -> None:
    reset_states: ResetStates = cache["reset_states"]
    if reset_states.tracks_steps:
        commands = {name: _as_warp(arguments[name]) for name in reset_states.commands}
        reset_states.step(*map(_as_warp, (mask, rng, terminated, time_out, record_if)), commands)


_hooks = Implementation(compute=_restore, update=_step, reset=_restore_commands)
reset_to_states = Term(torch=_hooks, warp=_hooks, random=True, init=_init, init_after_startup=True)
"""Reset the worlds to reset states drawn from a stored set, the MDP2 counterpart of MDP1's lift
``conditional_reset``.

Params:

- ``source``: a callable that returns the states, such as :class:`FromTask` or :class:`FromFile`;
- ``sampler``: a :class:`~isaaclab.envs.reset.ResetStateSamplerCfg` that weighs the states by their recent success,
  or None to draw uniformly;
- ``shared``: whether every world draws from one set of states rather than its own. Share states only between worlds
  whose states fit each other: a state stored with one object spawned does not fit a world with another;
- ``groups``: a callable that returns the group of each world, such as :func:`prototype_groups`, for one set of
  states per group: the worlds of a group draw from its states and share their success statistics, as MDP1's lift
  reset does per object. Without it, each world has its own states;
- ``default_reset_probability``: the fraction of resets that keep what the earlier reset events wrote. Those episodes
  are not credited to any slot;
- ``record``: :class:`RecordVisited`, to store states visited during training;
- ``strata``: for shared states, the outputs that sort them into strata, by their number of categories, such as
  ``{"label": 8, "variant": 19}`` for a command that names the strategy that generated a state and an object's
  ``mesh_variant_ids``: the sampler draws the categories of each output equally often, as MDP1's AlphaNIST reset does,
  see :class:`~isaaclab.envs.reset.BalancedStrataScoreCfg`.

Inputs: ``succeeded``, the ended episode's success, credited to the slot it started from, required by a sampler
with scores;
``env_origins``, which stores the world-frame poses (scene fields ``*_w`` of transforms, such as
``root_link_pose_w``) relative to the environment origins, while local ones, such as ``default_root_pose``, stay;
``terminated`` and ``time_out`` (``mdp2.terminated``, ``mdp2.time_out``), required to credit or record, so that only
ended episodes are credited, not those reset by hand mid-episode; and ``record_if``, a quantity above 0.5 where a state
may be recorded.

Place it after the other reset events: it overwrites the outputs they wrote. Its commands are restored after the
commands resample, so that they stand. The states and the sampler's history
persist across episodes; :func:`get_reset_states` returns them.
"""


@wp.kernel
def _choose_starts(
    mask: wp.array(dtype=wp.bool),
    rng: wp.array(dtype=wp.int32),
    requests: wp.array(dtype=wp.int32),
    default_reset_probability: float,
    ended: wp.array(dtype=wp.bool),
    credit: wp.array(dtype=wp.bool),
    valid: wp.array(dtype=wp.bool),
    restored: wp.array(dtype=wp.bool),
    writes: wp.array(dtype=wp.bool),
):
    world = wp.tid()
    writes[world] = False
    if not mask[world]:
        return
    # The episode counts if it ended, from a slot that was not recorded over since.
    valid[world] = credit[world] and ended[world]
    ended[world] = False
    restore = requests[world] >= 0 or wp.randf(wp.rand_init(rng[world], 1)) >= default_reset_probability
    restored[world] = restore
    writes[world] = restore
    credit[world] = restore


@wp.kernel
def _after_step(
    mask: wp.array(dtype=wp.bool),
    rng: wp.array(dtype=wp.int32),
    terminated: wp.array(dtype=wp.bool),
    time_out: wp.array(dtype=wp.bool),
    record_if: wp.array(dtype=wp.float32),
    probability: float,
    first: int,
    slots: int,
    size: int,
    indices: wp.array(dtype=wp.int32),
    cursor: wp.array(dtype=wp.int32),
    ended: wp.array(dtype=wp.bool),
    credit: wp.array(dtype=wp.bool),
    recording: wp.array(dtype=wp.bool),
    rows: wp.array(dtype=wp.int32),
):
    world = wp.tid()
    if mask and not mask[world]:
        ended[world] = False
        recording[world] = False
        return
    ended[world] = terminated[world] or time_out[world]
    record = not terminated[world] and wp.randf(wp.rand_init(rng[world], 2)) < probability
    if record_if:
        record = record and record_if[world] > 0.5
    recording[world] = record
    if not record:
        return
    row = world * size + first + cursor[world]
    cursor[world] = (cursor[world] + 1) % slots
    rows[world] = row
    if indices[world] == row:
        credit[world] = False


@wp.kernel
def _skip_invalid(
    invalid: wp.array(dtype=wp.bool),
    writes: wp.array(dtype=wp.bool),
    restored: wp.array(dtype=wp.bool),
    credit: wp.array(dtype=wp.bool),
):
    world = wp.tid()
    if invalid[world]:
        writes[world] = False
        restored[world] = False
        credit[world] = False


@wp.kernel
def _shift_poses(
    mask: wp.array(dtype=wp.bool),
    origins: wp.array(dtype=wp.vec3f),
    pose: wp.array(dtype=wp.transformf),
    out: wp.array(dtype=wp.transformf),
    sign: float,
):
    world = wp.tid()
    if mask[world]:
        out[world] = wp.transformf(
            wp.transform_get_translation(pose[world]) + sign * origins[world], wp.transform_get_rotation(pose[world])
        )


@wp.kernel
def _shift_pose_rows(
    mask: wp.array(dtype=wp.bool),
    origins: wp.array(dtype=wp.vec3f),
    pose: wp.array2d(dtype=wp.transformf),
    out: wp.array2d(dtype=wp.transformf),
    sign: float,
):
    world, k = wp.tid()
    if mask[world]:
        out[world, k] = wp.transformf(
            wp.transform_get_translation(pose[world, k]) + sign * origins[world],
            wp.transform_get_rotation(pose[world, k]),
        )


def _shift(mask: wp.array, origins: wp.array, pose: wp.array, out: wp.array, sign: float) -> None:
    """Shift the masked worlds' poses by ``sign`` times their origins into ``out``: one pose per world, or more, such
    as of bodies, whose arrays are then contiguous."""
    if pose.ndim == 1:
        wp.launch(_shift_poses, pose.shape, [mask, origins, pose, out, sign], device=pose.device)
        return
    rows = (pose.shape[0], -1)
    pose, out = pose.reshape(rows), out.reshape(rows)
    wp.launch(_shift_pose_rows, pose.shape, [mask, origins, pose, out, sign], device=pose.device)


def _warp_view(ctx: TermContext, name: str) -> wp.array:
    """Return a Warp view of an output, keeping the element type of scene fields such as ``wp.transformf``."""
    selector = ctx.selectors[name]
    if selector.scene:
        return ctx.scene_data.data(selector.entity, selector.field).warp
    return wp.from_torch(ctx.outputs[name])


def _world_poses(ctx: TermContext) -> set[str]:
    """Return the outputs that are poses in the world frame: scene fields of transforms named ``*_w``."""
    return {
        name
        for name, selector in ctx.selectors.items()
        if name in ctx.outputs
        and selector.scene
        and selector.field.endswith("_w")
        and _warp_view(ctx, name).dtype == wp.transformf
    }


def _minus_origin(pose: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
    """Return poses of shape ``(num_worlds, ..., 7)`` relative to the environment origins."""
    relative = pose.clone()
    relative[..., :3] -= origins.view(len(origins), *(1,) * (pose.dim() - 2), 3)
    return relative


def _as_warp(value: Any) -> wp.array:
    return wp.from_torch(value) if isinstance(value, torch.Tensor) else value
