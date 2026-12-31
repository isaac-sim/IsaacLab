# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task configuration: scene entities, field selectors, and term uses. The builder resolves this plain data."""

from __future__ import annotations

import dataclasses
import enum
import inspect
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generic, ParamSpec, TypeVar

from .terms import Term

P = ParamSpec("P")
U = TypeVar("U", bound="TermCfg")

MISSING: Any = dataclasses.MISSING
"""Leaves a use or a config field for the tasks built on a task to set: :data:`dataclasses.MISSING`, typed so that type
checkers accept it in a task's dicts of uses and in any field."""


class Phase(enum.IntEnum):
    """Kind of a term use, which determines where it runs in a step.

    Uses of the same phase run in schedule order. :func:`.plan.build_plan` defines where each phase runs within the
    runtime functions.
    """

    STARTUP_EVENTS = enum.auto()
    ACTIONS = enum.auto()
    QUANTITIES = enum.auto()
    TERMINATIONS = enum.auto()
    REWARDS = enum.auto()
    COMMANDS = enum.auto()
    INTERVAL_EVENTS = enum.auto()
    OBSERVATIONS = enum.auto()
    RESET_EVENTS = enum.auto()


class Constant(enum.Enum):
    """A param value that the builder resolves, such as ``params={"step_dt": mdp2.step_dt}``."""

    STEP_DT = enum.auto()  # Duration of one control step [s]


step_dt = Constant.STEP_DT
"""Duration of one control step [s], resolved by the builder."""


class EventMode(enum.Enum):
    """When an event runs: once at startup, on reset, at random intervals, or when its task starts."""

    STARTUP = enum.auto()
    RESET = enum.auto()
    INTERVAL = enum.auto()
    # When its task starts: at the reset for a task that runs from the start of an episode, and at the step it starts
    # otherwise, for a task of a sequence or a choice, or one that repeats
    START = enum.auto()


@dataclass(frozen=True)
class FieldSelector:
    """Selects a field of a scene entity (``robot.joint_pos``) or of the MDP (``mdp2.commands.target``)."""

    entity: str
    field: str
    scene: bool = True  # False for data owned by the MDP: commands, the last action, the episode length

    def __str__(self) -> str:
        return f"{self.entity}.{self.field}"


@dataclass(frozen=True)
class SubsetSelector:
    """Selects the elements of an entity dimension whose names match regular expressions, in entity order.

    Bound to an input, as in ``inputs={"joint_ids": robot.joints(".*_hip")}``, it passes the term an ``int32`` index
    array. The argument name also becomes a dimension that the term's shapes can use.
    """

    entity: str
    dim: str
    patterns: tuple[str, ...]  # Regular expressions, matched against whole names

    def __str__(self) -> str:
        return f"{self.entity}.{self.dim}({', '.join(map(repr, self.patterns))})"


@dataclass(frozen=True)
class Entity:
    """A scene entity. Accessing an attribute selects one of its fields, as in ``robot.joint_vel``."""

    name: str
    scene: bool = True

    def __getattr__(self, name: str) -> FieldSelector:
        if name.startswith("_"):
            raise AttributeError(name)
        return FieldSelector(self.name, name, self.scene)

    def __str__(self) -> str:
        return self.name

    def joints(self, *patterns: str) -> SubsetSelector:
        """Select the joints whose names match any of the patterns."""
        return SubsetSelector(self.name, "joints", patterns)

    def bodies(self, *patterns: str) -> SubsetSelector:
        """Select the bodies whose names match any of the patterns."""
        return SubsetSelector(self.name, "bodies", patterns)


commands = Entity("commands", scene=False)
"""Command values, selected by command name: ``mdp2.commands.target``."""

quantities = Entity("quantities", scene=False)
"""Quantity values, selected by quantity name: ``mdp2.quantities.goal_error``."""

actions = Entity("actions", scene=False)
"""The columns of the action that an action of the task takes, selected by its name: ``mdp2.actions.arm``. Only an
output of an external action, which gives them in place of the policy, see :class:`~.external_term.ExternalTerm`."""

last_action = FieldSelector("mdp", "last_action", scene=False)
"""The last actions, zero after a reset. Their shape is ``("worlds", "actions")``."""

episode_length = FieldSelector("mdp", "episode_length", scene=False)
"""Control steps since the last reset, ``int32`` of shape ``(num_worlds,)``."""

steps = FieldSelector("mdp", "steps", scene=False)
"""Control steps since the MDP started, which resets keep, ``int32`` of shape ``(num_worlds,)``."""


def term_state(use: str, name: str) -> FieldSelector:
    """Select the state ``name`` of another term use, as in ``term_state("rewards.success", "succeeded")``.

    Terms read it as an input; only the use that owns it writes it. Reset events see the state of the episode that
    ended, since term state resets after them. World configs that define the use differently share its state, each
    in its own worlds, so its shapes must agree; state that the worlds share, such as a table filled by ``init``, is
    filled by each of them in turn.
    """
    return FieldSelector(use, name, scene=False)


terminated = FieldSelector("mdp", "terminated", scene=False)
"""Whether a termination, not a time-out, ended the episode this step, ``bool`` of shape ``(num_worlds,)``.

Terminations run before rewards, so rewards can read it, like MDP1's ``is_terminated``.
"""

time_out = FieldSelector("mdp", "time_out", scene=False)
"""Whether a time-out was reached this step, ``bool`` of shape ``(num_worlds,)``, like MDP1's ``time_outs``.

The time limit or a termination with ``time_out`` sets it, also in worlds where a termination ended the episode too.
Quantities run before terminations, so they see only the time limit; rewards and observations see both.
"""


@dataclass(frozen=True)
class Tunable:
    """A value that may change while the MDP runs, per world: a param, as in ``params={"std": mdp2.Tunable(0.5)}``,
    or a reward's ``weight``.

    A param is a field of the MDP, ``mdp2.tunable("rewards.track", "std")``, of one value per world: ``float32``,
    ``int32``, ``bool``, or, for a tuple of numbers, a ``float32`` vector. A ``wp.func`` takes it as a param, of its
    world's value; Python hooks get the array, which Torch hooks get as a ``(num_worlds,)`` tensor per number. A
    weight is the reward's column of :attr:`~.MDPState.reward_weights`. :func:`~.tune` changes either, at each
    world's next reset by default, so that no episode mixes two values; other terms may read a param and events may
    write it, such as a curriculum.
    """

    default: float | int | bool | tuple[float, ...]


def tunable(use: str, name: str) -> FieldSelector:
    """Select the tunable param ``name`` of a use, or its tunable ``when``: ``tunable("rewards.track", "std")``."""
    return FieldSelector("tunables", f"{use}.{name}", scene=False)


@dataclass(frozen=True)
class UniformNoise:
    """Noise drawn uniformly from ``[n_min, n_max]`` for each element, like MDP1's ``UniformNoiseCfg``."""

    n_min: float
    n_max: float
    scale: FieldSelector | None = None  # A float field of shape (num_worlds,) that multiplies the noise, if given


@dataclass
class TermCfg:
    """Base configuration of a term use: the term, the fields bound to its inputs, and constant parameters."""

    phase: ClassVar[Phase]

    term: Term
    # Passed by name, read-only; Python hooks may also take scene entities
    inputs: Mapping[str, FieldSelector | SubsetSelector | Entity] = field(default_factory=dict)
    # Constant keyword arguments, or Tunable values. The MDP keeps the values themselves, not copies: do not change
    # them after finalizing.
    params: dict[str, Any] = field(default_factory=dict)
    # Run only in the worlds where this field of one value per world is positive, taken at the start of each step: a
    # use that does not run outputs zero, and its state, timer, command, and history restart when it turns on. A
    # Tunable(True) is a switch per world, mdp2.tunable(use, "when"). Resets prepare the use in every world.
    when: FieldSelector | Tunable | None = field(default=None, kw_only=True)


@dataclass
class Quantity(TermCfg):
    """Configuration for a quantity: a value per world that other terms read as ``mdp2.quantities.<name>``.

    Quantities are computed once per step, before the terminations and rewards, so that terms share a calculation
    instead of repeating it. A quantity keeps its value until the next step: reset events read what the episode that
    ended left, such as whether it succeeded. A quantity that observations or action offsets read is the exception:
    it is computed again after a reset, with the quantities that it reads.
    """

    phase: ClassVar[Phase] = Phase.QUANTITIES

    # Reduce it per episode, taking its value at the end of each: the environment logs its average over the worlds'
    # last finished episodes, under ``Metrics/<name>`` for True or under the given tag, such as
    # ``"Curriculum/adr"``, and records it in the episode records of an episode budget
    record: bool | str = False


@dataclass
class Observation(TermCfg):
    """Configuration for an observation term, whose output is flattened per world into its group's buffer.

    As in MDP1, the noise is added first, then the value is clipped, then scaled. With a history, the group holds the
    last ``history_length`` values, oldest first, and a new episode starts with its first value repeated.
    """

    phase: ClassVar[Phase] = Phase.OBSERVATIONS

    noise: UniformNoise | None = None
    clip: tuple[float, float] | None = None  # Bounds of the noisy value
    scale: float | None = None
    history_length: int = 0  # Steps of history to observe, 0 for the latest value only


@dataclass
class ObservationGroup:
    """A group of observation uses, like MDP1's ``ObservationGroupCfg``. A plain dict of uses is short for a
    concatenated group.

    A concatenated group is one ``float32`` buffer of its terms in declaration order. Otherwise each term keeps its
    own buffer, shape, and type, and may output another type, such as a ``uint8`` image, when it has no noise, clip,
    scale, or history.

    Histories are oldest first, or newest first with ``history_newest_first``. Each term in turn holds each step of its
    history, or, with ``history_by_step`` in a concatenated group whose terms have the same history length, each step
    in turn holds every term, so that the group reshapes to ``(history_length, columns)`` for a policy that reads a
    sequence. These are MDP1's ``history_newest_first`` and ``history_order="time"``.

    A concatenated group with a ``shape`` is observed in that shape, such as ``(channels, height, width)`` for a
    convolutional policy. Its terms then share the shape after their first dimension, and concatenate along it in the
    order of the history: one channel-first image term with a history of two gives both frames as one stack of
    channels. By step, the history is the first dimension of the shape, such as ``(history_length, columns)``, and the
    terms concatenate along the next. The buffer stays flat for :meth:`~isaaclab_experimental.mdp2.MDP.spec`.
    """

    terms: dict[str, Observation | None] = field(default_factory=dict)
    concatenate: bool = True  # Concatenate the terms into one buffer, or keep a buffer per term
    shape: tuple[int, ...] | None = None  # Shape per world of a concatenated group, None for flat
    history_by_step: bool = False  # Hold the histories step by step, every term in each, rather than term by term
    history_newest_first: bool = False  # Order the histories from the current step back


def group_terms(group: dict[str, Observation | None] | ObservationGroup) -> tuple[dict[str, Observation | None], bool]:
    """Return the uses of an observation group of :attr:`TaskCfg.observations`, and whether they are concatenated."""
    if isinstance(group, ObservationGroup):
        return group.terms, group.concatenate
    return group, True


def group_settings(group: dict[str, Observation | None] | ObservationGroup) -> ObservationGroup:
    """Return the settings of an observation group of :attr:`TaskCfg.observations`: the group without its terms, a
    dict of uses being a concatenated group."""
    return dataclasses.replace(group, terms={}) if isinstance(group, ObservationGroup) else ObservationGroup()


@dataclass
class Reward(TermCfg):
    """Configuration for a reward term, whose output adds ``weight * scale * value * step_dt`` to the reward.

    The ``scale`` is a field that the MDP changes, such as a curriculum's ramp of a penalty, and the ``weight`` the
    value that :func:`~.tune` changes. Where the scale is 0, the term adds nothing, even if its value is not finite, so
    that a scale can gate out worlds whose state broke, such as after a solver failure.
    """

    phase: ClassVar[Phase] = Phase.REWARDS

    # Initial weight, which MDPState.reward_weights holds per world; a Tunable weight can be tuned at resets
    weight: float | Tunable = 1.0
    scale: FieldSelector | None = None  # A float field of shape (num_worlds,) that multiplies the reward, if given


@dataclass
class Termination(TermCfg):
    """Configuration for a termination term, which ends the episode of every world where its output is true."""

    phase: ClassVar[Phase] = Phase.TERMINATIONS

    time_out: bool = False  # Whether a true output is a time-out (truncation) rather than a termination


@dataclass
class Command(TermCfg):
    """Configuration for a command term, which is resampled on reset and whenever its resampling timer expires."""

    phase: ClassVar[Phase] = Phase.COMMANDS

    resampling_time_range: tuple[float, float] | None = None  # Seconds between resamples, None for only on reset


@dataclass
class Event(TermCfg):
    """Configuration for an event term, which writes its ``outputs`` for the worlds selected by ``mask``."""

    outputs: dict[str, FieldSelector] = field(default_factory=dict)  # Passed by argument name; the event writes them
    mode: EventMode = EventMode.RESET
    interval_range_s: tuple[float, float] | None = None  # Seconds between interval events
    # Reset and start events: whether the scene commits the writes of the earlier events of the reset before it runs,
    # so that it reads what they changed. None infers it: before an event that reads a field derived from written
    # ones, such as the body poses after joint writes. True always commits first, and False never does. Within an
    # episode, the start events of a task that starts commit together after the step, as interval events do.
    commit: bool | None = None

    @property
    def phase(self) -> Phase:
        phases = {
            EventMode.STARTUP: Phase.STARTUP_EVENTS,
            EventMode.RESET: Phase.RESET_EVENTS,
            EventMode.INTERVAL: Phase.INTERVAL_EVENTS,
            EventMode.START: Phase.RESET_EVENTS,
        }
        return phases[self.mode]


@dataclass
class TimeLimit:
    """Truncates episodes after ``episode_length_s`` seconds."""

    phase: ClassVar[Phase] = Phase.TERMINATIONS

    episode_length_s: float  # Episode duration [s]


class ActionRate(enum.Enum):
    """How often an action applies in a control step."""

    PHYSICS = enum.auto()  # Before every physics step, as MDP1 applies actions
    CONTROL = enum.auto()  # Once, before the physics steps, as MDP1 processes actions: such as an embedded policy


@dataclass
class DirectAction:
    """Write ``scale * action + offset`` to an entity field, clipping the result if configured.

    Dictionaries bind scales or clip ranges by regular expressions over the selected element names.
    Unmatched elements keep a unit scale or an unbounded clip range.
    """

    phase: ClassVar[Phase] = Phase.ACTIONS

    target: FieldSelector
    scale: float | dict[str, float] = 1.0
    offset: float | FieldSelector = 0.0  # A field gives an offset per element, like robot.default_joint_pos
    subset: SubsetSelector | None = None  # Elements of the target to write, like robot.joints("slider_to_cart")
    clip: tuple[float, float] | dict[str, tuple[float, float]] | None = None
    rate: ActionRate = ActionRate.PHYSICS


@dataclass
class Action(TermCfg):
    """Configuration for an action term, whose hooks turn the columns of the action into writes to ``outputs``.

    The term's shape is ``("worlds", n)``, with the number of columns ``n`` it takes, and its hooks get them as
    ``action``: a Python hook ``compute(action, mask, **args)`` writes its outputs in place in the worlds where
    ``mask`` holds, every world when it is ``None``, and a func ``compute(world, action, **args)`` writes its world.
    Actions apply before every physics step, as in MDP1, or once per control step at ``ActionRate.CONTROL``, such as
    an embedded whole-body controller that writes joint targets.
    """

    phase: ClassVar[Phase] = Phase.ACTIONS

    outputs: dict[str, FieldSelector] = field(default_factory=dict)  # Passed by argument name; the action writes them
    rate: ActionRate = ActionRate.PHYSICS


SCENE_FIELDS = ("env_origins", "gravity_w", "level_origins")
"""Fields of the scene that typed terms bind by name, see :func:`typed_term`."""


@dataclass(frozen=True)
class TypedTerm(Term, Generic[P, U]):
    """A term that is also the typed constructor of its uses, see :func:`typed_term`."""

    signature: Callable[P, U] = field(kw_only=True)  # The constructor's parameters and the type of use it returns
    outputs: tuple[str, ...] = field(default=(), kw_only=True)  # Arguments of the Torch hook that an event writes

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.torch is None:
            raise ValueError("A typed term needs a Torch hook: its parameters name the term's inputs.")
        _, taken = _hook_names(self)
        constructor = inspect.signature(self.signature).parameters.items()
        defaults = {name: p.default for name, p in constructor if name in taken and p.default not in (p.empty, None)}
        object.__setattr__(self, "params", {**self.params, **defaults})

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> U:
        arguments = inspect.signature(self.signature).bind(*args, **kwargs)
        arguments.apply_defaults()
        # An argument left at None keeps the default of the use or the hook, or leaves an optional input unbound
        return _bind(self, {name: value for name, value in arguments.arguments.items() if value is not None})


def typed_term(*, outputs: tuple[str, ...] = (), **term: Any) -> Callable[[Callable[P, U]], TypedTerm[P, U]]:
    """Define a term, from the settings of :class:`~.terms.Term`, that is also the constructor of its uses.

    The decorated function only declares the constructor: its parameters, the use it returns, and the docstring of
    both. Calling the term binds its inputs by the names of its Torch hooks' parameters:

    - A :class:`FieldSelector` argument, such as a command, or a subset argument named ``*_ids`` binds the input of its
      own name.
    - One other argument may be an :class:`Entity` or a :class:`SubsetSelector`, which selects the elements:
      ``joint_ids`` and ``body_ids`` get its joints or bodies, all of an entity's, and ``asset`` gets the entity.
    - Fields of the MDP, such as ``terminated`` and ``actions``, and of the scene, :data:`SCENE_FIELDS`, bind by name.
    - Every other input gets the selected entity's field of that name.

    The other arguments set the use, such as ``weight`` or ``noise``, or else the term's params. The signature's
    defaults are the defaults of both, and of :attr:`~.terms.Term.params` for explicit uses.

    .. code-block:: python

        @typed_term(torch=lambda joint_vel, joint_ids: joint_vel[:, joint_ids].abs().sum(-1), warp=_joint_vel_l1)
        def joint_vel_l1(joints: Entity | SubsetSelector, *, weight: float | Tunable = 1.0) -> Reward: ...


        mdp.joint_vel_l1(robot.joints("slider_to_cart"), weight=-0.01)  # A Reward
        mdp2.Reward(mdp.joint_vel_l1, inputs={...})  # The term, bound explicitly

    Args:
        outputs: The arguments of the Torch hook that an event writes, rather than reads.
        term: The settings of the term, such as ``torch``, ``warp`` and ``shape``.
    """

    def decorate(signature: Callable[P, U]) -> TypedTerm[P, U]:
        typed = TypedTerm(signature=signature, outputs=outputs, **term)
        for name in ("__module__", "__name__", "__qualname__", "__doc__"):
            object.__setattr__(typed, name, getattr(signature, name))
        object.__setattr__(typed, "__wrapped__", signature)
        return typed

    return decorate


class TaskMode(enum.Enum):
    """How the subtasks of a task run, see :func:`compose`, :func:`sequence`, and :func:`split`."""

    TOGETHER = enum.auto()  # In the same worlds and steps
    SEQUENCE = enum.auto()  # In the same worlds, one after another
    SPLIT = enum.auto()  # Each in its own worlds
    CHOICE = enum.auto()  # One per episode and world, drawn at the reset


@dataclass
class TaskCfg:
    """Configuration of the MDP of a task. Setting a term use to ``None`` disables it, and ``MISSING`` leaves it for
    the tasks built on this one to set, which the builder checks.

    A task may also say when it is done, and hold named subtasks, which are tasks too. Its uses run whenever it runs;
    those of a subtask run when the subtask does, and their names get the subtask's name as a prefix, as in
    ``rewards.grasp.lift``, except in a :func:`split`. A subtask reads its own fields by their names, as a task that
    runs alone does: its commands and quantities, the :func:`term_state` and :func:`tunable` values of its uses, and
    the :data:`progress` of itself and its subtasks. Inner names win: inside a subtask, ``mdp2.progress.done`` is the
    subtask's own. The progress of every task is a set of fields that terms read, see :data:`progress`.

    Each role is a dict of uses by name, or a config class instance whose fields are the uses in declaration order;
    see :meth:`to_task_cfg`.
    """

    actions: dict[str, DirectAction | Action | None] = field(default_factory=dict)
    commands: dict[str, Command | None] = field(default_factory=dict)
    quantities: dict[str, Quantity | None] = field(default_factory=dict)
    # Groups, such as "policy", of observation uses: a dict of uses is a concatenated group, see ObservationGroup.
    observations: dict[str, dict[str, Observation | None] | ObservationGroup] = field(default_factory=dict)
    rewards: dict[str, Reward | None] = field(default_factory=dict)
    terminations: dict[str, Termination | TimeLimit | None] = field(default_factory=dict)
    events: dict[str, Event | None] = field(default_factory=dict)

    # Completion of a task without subtasks: a field of one value per world, true where it is positive.
    done: FieldSelector | None = None
    hold: int = 1  # Consecutive steps that ``done`` must hold, counted from the step after the task starts
    score: float = 1.0  # Weight of the task in its parent's score
    # Whether the parent is done only while this task's completion holds (True) or does not (False); None to not check
    final: bool | None = None
    # Restart once done and its completion no longer holds, to count how often it happens in an episode, such as drops
    # of an object: its progress and uses restart, ``count`` counts the completions, and ``done`` stays true
    repeat: bool = False

    subtasks: dict[str, TaskCfg] = field(default_factory=dict)
    mode: TaskMode = TaskMode.TOGETHER
    require: int | None = None  # Together: the subtasks that must be done, None for all of those with a completion
    worlds: dict[str, int] | None = None  # Split: the worlds of each subtask, None for even shares
    weights: dict[str, float] | None = None  # Choice: the relative chance of each subtask, None for even chances
    # Keep the task's progress out of its parent's completion and score, for an event to watch rather than a goal, such
    # as drops of an object. Only a subtask of a task that runs its subtasks together can be tracked
    tracked: bool = False

    def to_task_cfg(self) -> TaskCfg:
        """Return a plain TaskCfg whose roles and subtasks are dictionaries of the same uses, in declaration order."""
        groups = {}
        for name, group in _fields(self.observations).items():
            if isinstance(group, ObservationGroup):
                settings = {f.name: getattr(group, f.name) for f in dataclasses.fields(ObservationGroup)}
                declared = {key: use for key, use in _fields(group).items() if key not in settings}
                terms = _fields(group.terms)
                if overlap := terms.keys() & declared.keys():
                    raise ValueError(f"Observation group '{name}' defines {sorted(overlap)} twice.")
                settings["terms"] = {**terms, **declared}
                groups[name] = ObservationGroup(**settings)
            elif group is not None:
                groups[name] = _fields(group)
        values = {f.name: getattr(self, f.name) for f in dataclasses.fields(TaskCfg)}
        for role in ("actions", "commands", "quantities", "rewards", "terminations", "events"):
            values[role] = _fields(values[role])
        values["observations"] = groups
        values["subtasks"] = {name: task.to_task_cfg() for name, task in self.subtasks.items()}
        return TaskCfg(**values)


@dataclass(init=False)
class Milestone(TaskCfg):
    """A task that only has a completion, such as a step of a :func:`sequence`."""

    def __init__(
        self,
        done: FieldSelector,
        hold: int = 1,
        score: float = 1.0,
        final: bool | None = None,
        repeat: bool = False,
        tracked: bool = False,
        **fields: Any,
    ) -> None:
        # The other fields are those of a task, as ``dataclasses.replace`` passes them.
        super().__init__(done=done, hold=hold, score=score, final=final, repeat=repeat, tracked=tracked, **fields)


PROGRESS_FIELDS = ("done", "holding", "active", "score", "done_at", "started_at", "stage", "count")
"""Fields of the progress of a task: whether it is done (once done, until the episode ends), whether its completion
holds at this step, whether it runs, its score in ``[0, 1]``, the episode step at which it was first done (-1 before)
and at which it last started, the subtask that a sequence or a choice runs, and how often a task that repeats was
done."""


@dataclass(frozen=True)
class TaskSelector:
    """Selects the progress of a task: ``mdp2.progress.done``, or ``mdp2.progress.grasp.done`` for a subtask."""

    path: tuple[str, ...] = ()

    def __getattr__(self, name: str) -> TaskSelector | FieldSelector:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in PROGRESS_FIELDS:
            return progress_field(".".join(self.path), name)
        return TaskSelector((*self.path, name))


def progress_field(task: str, name: str) -> FieldSelector:
    """Select a field of the progress of the task at the dotted path ``task``, "" for the root task."""
    return FieldSelector("progress", f"{task}.{name}" if task else name, scene=False)


progress = TaskSelector()
"""The progress of the task and its subtasks, as fields of one value per world, see :data:`PROGRESS_FIELDS`."""


def compose(*tasks: TaskCfg, require: int | None = None, **subtasks: TaskCfg) -> TaskCfg:
    """Run tasks together, in the same worlds and steps.

    Unnamed tasks, such as those of a scene, an embodiment, and a task, merge into one: uses keep the order of the
    tasks, then their order within each task, and observation groups merge term by term. Two tasks may not both define
    a use, unless the later one sets it to ``None``, which removes it, or one leaves it ``MISSING``, and only one may
    say when it is done or hold subtasks. Named tasks become subtasks that run together, and the task is done once
    ``require`` of them are done (None for all of them). Raises a single ``ValueError`` that lists every conflict.
    """
    composed, errors = TaskCfg(), []
    owners: dict[tuple[str, ...], int] = {}  # Task that defines each use
    settings: dict[str, ObservationGroup] = {}  # The settings of each observation group, see group_settings

    def merge(path: tuple[str, ...], target: dict, uses: dict, index: int) -> None:
        for name, use in uses.items():
            if use is MISSING and name in target:  # A placeholder does not replace a use
                continue
            if use is not None and use is not MISSING and target.get(name, MISSING) not in (None, MISSING):
                errors.append(f"Tasks {owners[(*path, name)]} and {index} both define '{'.'.join((*path, name))}'.")
                continue
            owners[(*path, name)] = index
            target[name] = use

    for index, task in enumerate(task.to_task_cfg() for task in tasks):
        merge(("actions",), composed.actions, task.actions, index)
        merge(("commands",), composed.commands, task.commands, index)
        merge(("quantities",), composed.quantities, task.quantities, index)
        merge(("rewards",), composed.rewards, task.rewards, index)
        merge(("terminations",), composed.terminations, task.terminations, index)
        merge(("events",), composed.events, task.events, index)
        for group, observations in task.observations.items():
            if settings.setdefault(group, group_settings(observations)) != group_settings(observations):
                errors.append(f"Task {index} and an earlier task give group '{group}' different settings.")
                continue
            target = composed.observations.setdefault(group, group_settings(observations)).terms
            merge(("observations", group), target, group_terms(observations)[0], index)

    # The completion and subtasks come from the one task that has them.
    cores = [task for task in tasks if task.done is not None or task.subtasks]
    if len(cores) > 1:
        errors.append("Only one of the tasks may have a completion or subtasks; name the others to make them subtasks.")
    elif cores:
        core = cores[0]
        composed.done, composed.hold, composed.score, composed.final = core.done, core.hold, core.score, core.final
        composed.repeat, composed.tracked = core.repeat, core.tracked
        composed.subtasks, composed.mode = dict(core.subtasks), core.mode
        composed.require, composed.worlds, composed.weights = core.require, core.worlds, core.weights
    if subtasks:
        if cores:
            errors.append("Tasks with a completion or subtasks cannot also get named subtasks; name them as well.")
        composed.subtasks, composed.mode, composed.require = dict(subtasks), TaskMode.TOGETHER, require

    if errors:
        raise ValueError("Cannot compose the tasks:\n  " + "\n  ".join(errors))
    return composed


def rename(task: TaskCfg, **entities: str) -> TaskCfg:
    """Return a copy of a task whose uses read and write other scene entities, by their old names: with
    ``rename(ARM, robot="left_arm")``, the uses of a part written for an entity ``robot`` act on ``left_arm``, so that
    a part can appear twice, as subtasks that run together, such as ``compose(left=..., right=...)``."""
    return _renamed(task, entities)


def _renamed(value: Any, entities: dict[str, str]) -> Any:
    """Return a copy of a config value with the scene entities of its selectors renamed; params and terms stay."""
    if isinstance(value, SubsetSelector) or isinstance(value, FieldSelector) and value.scene:
        return dataclasses.replace(value, entity=entities.get(value.entity, value.entity))
    if isinstance(value, FieldSelector):
        return value
    if isinstance(value, Entity):
        return Entity(entities.get(value.name, value.name), value.scene) if value.scene else value
    if isinstance(value, dict):
        return {key: _renamed(item, entities) for key, item in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, (type, Term, Tunable)):
        changes = {
            spec.name: _renamed(getattr(value, spec.name), entities)
            for spec in dataclasses.fields(value)
            if spec.init and spec.name not in ("params", "term")
        }
        return dataclasses.replace(value, **changes)
    return value


def sequence(*, repeat: bool = False, tracked: bool = False, **subtasks: TaskCfg) -> TaskCfg:
    """Run subtasks one after another, in the same worlds. A subtask starts at the step after the previous one is
    done, and the task is done once the last one is, which keeps running until the episode ends. ``repeat`` and
    ``tracked`` are those of :class:`TaskCfg`, such as for an event of several steps to count beside the task."""
    if not isinstance(repeat, bool) or not isinstance(tracked, bool):
        raise TypeError("'repeat' and 'tracked' are flags of the sequence and cannot name its subtasks")
    return TaskCfg(subtasks=dict(subtasks), mode=TaskMode.SEQUENCE, repeat=repeat, tracked=tracked)


def choice(weights: dict[str, float] | None = None, **subtasks: TaskCfg) -> TaskCfg:
    """Run one of the subtasks in each episode and world, drawn at the reset with the relative chances ``weights``,
    even ones if None, such as one skill of several for a policy to learn. The task is done once the drawn subtask is,
    and ``mdp2.progress.<task>.stage`` is the index of the drawn subtask."""
    return TaskCfg(subtasks=dict(subtasks), mode=TaskMode.CHOICE, weights=weights)


def split(worlds: dict[str, int] | None = None, **subtasks: TaskCfg) -> TaskCfg:
    """Run each subtask in its own worlds, ``worlds[name]`` of them, or an even share if ``worlds`` is None; the first
    subtasks get one more world when the worlds do not split evenly. A split may be anywhere in a task, such as a step
    of a sequence, and several subtasks that split divide the same worlds: a world runs, of each, the subtask of its
    share.

    The subtasks step together, in one simulation. An :class:`~isaaclab_experimental.envs.MDP2SplitEnv` runs a task
    that is a split with a simulation per subtask, so that the worlds of some can step while the others stay as they
    are."""
    return TaskCfg(subtasks=dict(subtasks), mode=TaskMode.SPLIT, worlds=worlds)


def split_shares(task: TaskCfg, num_worlds: int) -> dict[str, tuple[TaskCfg, int]]:
    """Return, for each subtask of a split in order, the split with only that subtask and its share of the worlds."""
    names = list(task.subtasks)
    if not names:
        raise ValueError("A split needs at least one subtask.")
    shares = task.worlds
    if shares is None:
        shares = {name: num_worlds // len(names) + (k < num_worlds % len(names)) for k, name in enumerate(names)}
    if set(shares) != set(names) or sum(shares.values()) != num_worlds:
        raise ValueError(f"A split must give its subtasks {names} all of its {num_worlds} worlds, got {shares}.")
    return {
        name: (dataclasses.replace(task, subtasks={name: task.subtasks[name]}, worlds=None), shares[name])
        for name in names
    }


def _fields(group: Any) -> dict[str, Any]:
    """Keep selectors, term identities and disabled slots intact, unlike recursive dataclass serialization."""
    if isinstance(group, dict):
        items = group.items()
    elif not isinstance(group, type) and dataclasses.is_dataclass(group):
        if "__dataclass_fields__" not in vars(type(group)):
            raise TypeError(f"{type(group).__name__} is not a config class: add @configclass.")
        items = ((f.name, getattr(group, f.name)) for f in dataclasses.fields(group))
    else:
        raise TypeError(f"Expected a dictionary or config instance, got {group!r}.")
    # configclass deep-copies defaults, including dataclasses.MISSING. Composition checks identity.
    return {name: MISSING if type(value) is type(MISSING) else value for name, value in items}


def _hook_names(term: Term) -> tuple[list[str], set[str]]:
    """Return the arguments that the Torch hooks of a term need, in order, and all that its hooks and ``init`` take."""
    needed, taken = {}, set()
    for hook in (*vars(term.torch).values(), term.init):
        for name, p in inspect.signature(hook).parameters.items() if hook is not None else ():
            if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                taken.add(name)
                if p.default is p.empty and hook is not term.init:
                    needed[name] = None
    return list(needed), taken


def _bind(term: TypedTerm, arguments: Mapping[str, Any]) -> TermCfg:
    """Return the use of a typed term that its constructor's arguments describe, see :func:`typed_term`."""
    use_type = typing.get_type_hints(term.signature)["return"]
    settings = {f.name for f in dataclasses.fields(use_type)} - {"term", "inputs", "params"}
    needed, taken = _hook_names(term)
    selection, use, params, fields = None, {}, {}, {}
    for name, value in arguments.items():
        if name in settings:
            use[name] = value
        elif isinstance(value, FieldSelector) or (isinstance(value, SubsetSelector) and name.endswith("_ids")):
            fields[name] = value
        elif isinstance(value, Entity | SubsetSelector):
            if selection is not None:
                raise TypeError(
                    f"{term.__name__} selects one entity or subset; pass the fields and subsets of others by the names"
                    " of its inputs."
                )
            selection = value
        elif name in taken:
            params[name] = value
        else:
            raise TypeError(f"'{name}' of {term.__name__} is neither a {use_type.__name__} setting nor a term param.")
    if isinstance(selection, SubsetSelector) and not {"joint_ids", "body_ids"} & set(needed):
        raise TypeError(f"{term.__name__} reads every element of its entity; pass the entity, not {selection}.")

    # The other inputs come from the MDP, the scene, or the selected entity
    passed = {"mask", "out", "cache", "rng", *term.state, *term.params, *params, *fields}
    passed |= {Command: {"command"}, Action: {"action"}}.get(use_type, set())
    known = {f.field: f for f in (last_action, episode_length, steps, terminated, time_out)}
    known |= {"actions": last_action, **{name: getattr(Entity("scene"), name) for name in SCENE_FIELDS}}
    for name in (name for name in needed if name not in passed):
        if name in known:
            fields[name] = known[name]
            continue
        if selection is None:
            raise TypeError(f"{term.__name__} reads '{name}' of an entity, but no entity or subset was given.")
        entity = selection if isinstance(selection, Entity) else Entity(selection.entity)
        if name in ("joint_ids", "body_ids"):
            dim = "joints" if name == "joint_ids" else "bodies"
            subset = getattr(selection, dim)(".*") if isinstance(selection, Entity) else selection
            if subset.dim != dim:
                raise ValueError(f"{term.__name__} expects {dim}, got {subset}.")
            fields[name] = subset
        else:
            fields[name] = entity if name == "asset" else getattr(entity, name)
    outputs = {name: fields.pop(name) for name in term.outputs}
    if outputs:
        use["outputs"] = outputs
    return use_type(term, inputs=fields, params=params, **use)
