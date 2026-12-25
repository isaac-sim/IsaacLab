# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Term descriptors: what a term computes, the state it keeps, and its implementation per backend, or, for an
external term, the function that computes it off the step."""

from __future__ import annotations

import enum
import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

import warp as wp


@dataclass(frozen=True)
class State:
    """A buffer that a term keeps across steps, with one value per world and element by default.

    It is ``float32`` unless :attr:`dtype` says otherwise, such as ``wp.float64`` for accumulators and filter states
    whose increments are below the resolution of ``float32``. Torch hooks get it in that dtype, and Warp hooks
    declare it: ``wp.array(dtype=wp.float64)``. Observations, rewards, and actions stay ``float32``.
    """

    # Resolved like Term.shape. Without "worlds", the worlds share one buffer, which outlives episodes: a hook that
    # launches its own kernels can reduce over the worlds into it, such as a sum with ``wp.atomic_add``.
    shape: tuple[str | int, ...] = ("worlds",)
    initial: float = 0.0  # Value at creation, and on reset when the term has no reset hook
    persistent: bool = False  # Whether it outlives episodes, such as data that the term's ``init`` fills once
    checkpoint: bool = False  # Whether checkpoints keep it, as training progress that a resumed run continues
    dtype: type = wp.float32  # Element type: wp.float32 or wp.float64


@dataclass(frozen=True)
class Implementation:
    """Backend hooks of a term. Hooks take any of the term's inputs, state, params, and ``rng`` by name.

    Fields arrive as arrays of shape ``(num_worlds, ...)``, and subsets as ``int32`` index arrays.

    Torch hooks are batched over worlds:

    - ``compute(**args)`` returns the output. Quantities, terminations, and rewards are computed once per step, so
      their ``compute`` may also advance the term's state in place. An observation's must not: observations are
      computed again after a reset, and continuing worlds must get the same sample. Nor may the ``compute`` of a
      quantity that observations read, unless repeating it leaves the state as it is.
    - ``update(**args)`` advances state in place, once per step after ``compute``, for terms whose ``compute``
      must not. A hook that writes a field that
      other world configs share, such as a command, also takes ``mask``, the worlds where its op runs (None for
      every world).
    - ``reset(mask, **args)`` resets the masked worlds' state, after the reset events ran and the commands were
      resampled. Without it, state is set to ``initial``.

    Warp hooks are ``wp.func`` s that handle one world, called from the kernels generated for the MDP:

    - ``compute(world, *indices, **args)`` returns one output element, with one index per output dimension after
      ``"worlds"``; ``bool`` for terminations and ``float32`` otherwise.
    - ``update(world, **args)`` and ``reset(world, **args)`` act on one world; ``reset`` runs for reset worlds only.
    - A func gets ``rng`` as its world's ``int32`` seed. It must only write its own world, and may read other
      worlds only where no term writes.

    A Python hook, a Torch hook or a Warp hook that launches kernels itself, may also take scene entities bound as
    inputs, such as ``inputs={"robot": robot}``, to call any of their methods, and ``cache``, a dict that the use keeps
    across calls for host objects. A capturable Python hook runs once, at capture, and its launches replay: it must not
    read values on the host or draw from Torch's random generators, and its Python branches take the path they took at
    capture. Mark the term ``capturable=False`` otherwise: it then runs on the host between the graphs. A hook that
    takes scene entities also runs between the graphs on scenes whose commit cannot be captured.

    A Warp hook can instead be a function that launches kernels itself, with the Torch arguments plus ``out`` for
    ``compute``, an array of the output shape to fill for every world, and ``rng`` as the stream of every world.
    It runs between the generated kernels.

    Event and command terms are ``compute(mask, **args)``, or a func ``compute(world, **args)`` run for the selected
    worlds, and write their outputs in place. A command gets its value as ``command``: ``compute`` resamples it and
    writes the command's state, ``update`` may change it every step, and commands have no ``reset`` hook. A reset
    event's ``update`` runs once per step after the rewards, to observe the step without writing its outputs, such as
    recording states to restart from.
    """

    compute: Callable
    update: Callable | None = None
    reset: Callable | None = None


@dataclass(frozen=True)
class Term:
    """A reusable calculation with separate state per use. A function is short for ``Implementation(compute=fn)``."""

    torch: Implementation | Callable | None = None
    warp: Implementation | Callable | None = None
    shape: tuple[str | int, ...] = ("worlds",)  # Output shape; other names are dimensions of inputs or int params
    state: dict[str, State] = field(default_factory=dict)
    random: bool = False  # Pass the use's per-world random stream as ``rng``, see :mod:`.rng`
    params: dict[str, Any] = field(default_factory=dict)  # Defaults of params that a use may leave out
    init: Callable | None = None  # ``fn(ctx, **params)`` run on the host once by ``startup``, to fill the state
    # Run ``init`` after the startup events and their commit rather than before, such as to generate states in the
    # scene that they randomized
    init_after_startup: bool = False
    # False for Python hooks that cannot run inside a CUDA graph, such as hooks that read values on the host. They run
    # between the graphs, which splits them.
    capturable: bool = True
    dtype: type | None = None  # Output element type of an observation, such as wp.uint8; float32 if None

    def __post_init__(self) -> None:
        if self.torch is not None and not isinstance(self.torch, Implementation):
            object.__setattr__(self, "torch", Implementation(compute=self.torch))
        if self.warp is not None and not isinstance(self.warp, Implementation):
            object.__setattr__(self, "warp", Implementation(compute=self.warp))

    def __deepcopy__(self, memo: dict) -> Term:
        # Functions and Warp funcs cannot be copied, and a term is immutable, so copies share it.
        return self


class OnMissing(enum.Enum):
    """What a step does while an :class:`ExternalTerm` has no new result."""

    WAIT = enum.auto()  # Wait for it: the step blocks, the physics does not advance, and the viewer keeps rendering
    HOLD = enum.auto()  # Go on with the last result, and take the new one at the step after it arrives


class Executor(enum.Enum):
    """Where the ``compute`` of an :class:`ExternalTerm` runs."""

    THREAD = enum.auto()  # In a thread of its own: for calls that wait on a device or a network
    INLINE = enum.auto()  # In the thread that steps the environment: for devices that must be polled from it


@dataclass(frozen=True)
class ExternalTerm(Term):
    """A term whose calculation runs off the step, used like any other as an observation, a quantity, or an action.

    ``compute(**inputs)`` gets copies of the inputs and params that it names, as Torch tensors of every world, and
    returns the term's output for every world, or None when it has none yet, such as a device without a valid frame.
    It runs in the term's worker, where it may block, read values on the host, and call any library. If it names
    ``post``, it gets a function that takes ``fn(env)`` to run where the next step starts, such as
    ``post(lambda env: env.tune("rewards.track.weight", 3.0))``.

    As an observation or a quantity, the output has the term's ``shape``. A waiting term requests and waits where it
    is computed, such as after the cameras rendered, and a holding one requests where the step starts.

    As an action, the term stands in for the policy: its outputs name actions of the task, as in
    ``outputs={"arm": mdp2.actions.arm}``, and its result, ``(num_worlds, columns)`` with their columns in that order,
    replaces these columns of the action before the step takes it. The actions it names then scale, clip and write it
    as they do a policy's, and :data:`~.config.last_action` holds it. It takes no columns of its own,
    ``shape=("worlds", 0)``, and its requests take the state that the last step left, with the frames that it
    rendered. A world without a result of its episode keeps the columns that the caller gave.

    A reset clears the output of a holding term in the worlds it resets, and these worlds drop the result of a request
    from their last episode. The inputs of a request are as old as the request: a holding ``compute`` that blocks, such
    as on a peer, returns a result of the state that it was asked with.
    """

    compute: Callable[..., Any] | None = None
    on_missing: OnMissing = OnMissing.WAIT
    executor: Executor = Executor.THREAD
    # Seconds that a wait may take before it raises, None for no limit. A wait checks it between the calls of an
    # inline ``compute``, which must return for that, with None while it has no result.
    timeout: float | None = None
    start: Callable[[], None] | None = None  # Run once in the worker before the first ``compute``, such as to load
    # Run once when the environment closes or drops the term: in the worker, after its last ``compute`` returned
    close: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        if self.compute is None:
            raise ValueError("An ExternalTerm needs 'compute', the function that its worker runs.")
        # A copy, such as of ``dataclasses.replace``, comes with the hooks of the term it copies.
        own = self.torch is None or self.torch.compute is _read
        if not own or self.warp is not None:
            raise ValueError("An ExternalTerm runs 'compute' in its worker: it takes no 'torch' or 'warp' hooks.")
        holds = self.on_missing is OnMissing.HOLD
        # A holding term only reads its buffer, inside the graphs. A waiting one blocks on the host between them.
        hooks = Implementation(compute=_read, reset=_clear if holds else None)
        object.__setattr__(self, "torch", hooks)
        object.__setattr__(self, "capturable", holds)


def _read(
    cache: dict, mask: torch.Tensor | None = None, action: torch.Tensor | None = None, **arguments: Any
) -> torch.Tensor | None:
    """Return the newest result, after waiting for it where the term waits and runs in some world. An action
    returns nothing: its worker wrote its result into the action where the step started."""
    worker = cache["external"]  # An ExternalWorker
    if worker.columns is not None:
        return None
    if worker.term.on_missing is OnMissing.WAIT and worker.runs(mask):
        worker.wait()
    return worker.value


def _clear(cache: dict, mask: torch.Tensor, **arguments: Any) -> None:
    """Clear the output in the reset worlds, which then drop the result of a request from their last episode."""
    worker = cache["external"]  # An ExternalWorker
    worker.value.masked_fill_(mask.view(-1, *[1] * (worker.value.ndim - 1)), 0)
    worker.fresh.masked_fill_(mask, False)
    worker.episode.add_(mask)


def hook_arguments(hook: Callable, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Return the arguments that a Python hook names, or all of them if it takes ``**kwargs``."""
    names = keyword_names(hook)
    return dict(arguments) if names is None else {name: arguments[name] for name in names if name in arguments}


@functools.cache
def keyword_names(hook: Callable) -> frozenset[str] | None:
    """Return the names of a Python hook's parameters, or None if it takes ``**kwargs``."""
    parameters = inspect.signature(hook).parameters.values()
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return None
    return frozenset(parameter.name for parameter in parameters)
