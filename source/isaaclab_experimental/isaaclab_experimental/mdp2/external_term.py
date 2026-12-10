# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""External terms: terms whose calculation runs off the step, such as a world model, a teleoperation device, or a
language model.

The step only reads the newest result, from a buffer on the device. The environment exchanges requests and results
with the term's worker on the host, where each step starts, and waits for a result there or holds the last one.
"""

from __future__ import annotations

import enum
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import warp as wp

from .compiled import MDP, MDPState
from .config import Phase
from .plan import TermOp
from .terms import Implementation, Term, hook_arguments

logger = logging.getLogger(__name__)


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
        own = self.torch is None or getattr(self.torch.compute, "__func__", None) is ExternalTerm._read
        if not own or self.warp is not None:
            raise ValueError("An ExternalTerm runs 'compute' in its worker: it takes no 'torch' or 'warp' hooks.")
        holds = self.on_missing is OnMissing.HOLD
        # A holding term only reads its buffer, inside the graphs. A waiting one blocks on the host between them.
        hooks = Implementation(compute=self._read, reset=_clear if holds else None)
        object.__setattr__(self, "torch", hooks)
        object.__setattr__(self, "capturable", holds)

    def _read(
        self, cache: dict, mask: torch.Tensor | None = None, action: torch.Tensor | None = None, **arguments: Any
    ) -> torch.Tensor | None:
        """Return the newest result, after waiting for it where the term waits and runs in some world. An action
        returns nothing: its worker wrote its result into the action where the step started.

        A method, so that :func:`external_workers` finds the term of an op by its hook."""
        worker: ExternalWorker = cache["external"]
        if worker.columns is not None:
            return None
        if self.on_missing is OnMissing.WAIT and worker.runs(mask):
            worker.wait()
        return worker.value


def _clear(cache: dict, mask: torch.Tensor, **arguments: Any) -> None:
    """Clear the output in the reset worlds, which then drop the result of a request from their last episode."""
    worker: ExternalWorker = cache["external"]
    worker.value.masked_fill_(mask.view(-1, *[1] * (worker.value.ndim - 1)), 0)
    worker.fresh.masked_fill_(mask, False)
    worker.episode.add_(mask)


class ExternalWorker:
    """The worker of one use of an :class:`ExternalTerm`: its thread, its request in flight, and its newest result."""

    def __init__(self, term: ExternalTerm, num_worlds: int) -> None:
        self.term = term
        self.num_worlds = num_worlds
        self.value: torch.Tensor | None = None  # The newest result, which the step reads; written in place
        self.episode: torch.Tensor | None = None  # Counts each world's resets, to drop results of earlier episodes
        self.fresh: torch.Tensor | None = None  # The worlds that have a result of their episode
        self.columns: torch.Tensor | None = None  # Actions: the columns of the action that the result replaces
        self._name = ""
        self._active: torch.Tensor | None = None  # The worlds where the term runs at this step, None for every world
        self._arguments: dict[str, Any] = {}
        self._idle: Callable[[], None] = lambda: None
        self._post: Callable[[Callable], None] | None = None
        self._lock = threading.Condition()
        self._serial = 0  # Number of the last request
        self._request: tuple[int, dict[str, Any], torch.Tensor] | None = None  # Waiting for the thread
        self._result: tuple[int, Any, torch.Tensor] | None = None  # Waiting for the step
        self._busy = False
        self._error: BaseException | None = None
        self._closed = False
        self._started = False
        self._thread: threading.Thread | None = None

    def bind(self, op: TermOp, mdp: MDP, state: MDPState, idle: Callable[[], None], post: Callable) -> None:
        """Bind the worker to its op in an MDP, and allocate its buffers."""
        shape = (self.num_worlds, *op.shape)
        if op.phase is Phase.ACTIONS:
            slots = {slot.name: slot.columns for slot in mdp.action_slots}
            columns = [torch.arange(slots[name].start, slots[name].stop, device=mdp.device) for name in op.supplies]
            self.columns = torch.cat(columns)
            shape = (self.num_worlds, len(self.columns))
        dtype = wp.dtype_to_torch(op.dtype)
        if self.value is None or self.value.shape != shape or self.value.dtype != dtype:
            self.value = torch.zeros(shape, dtype=dtype, device=mdp.device)
            self.episode = torch.zeros(self.num_worlds, dtype=torch.int32, device=mdp.device)
            self.fresh = torch.zeros(self.num_worlds, dtype=torch.bool, device=mdp.device)
        self._name = op.name
        self._active = None if op.active_key is None else state.arrays[op.active_key].torch
        self._arguments, self._idle, self._post = state.arguments[op.name], idle, post

    def runs(self, mask: torch.Tensor | None = None) -> bool:
        """Return whether the term runs in some world at this step, of those of ``mask`` if given. A waiting term
        waits only then: a device of a later task of a sequence, or of a use that is off, has nothing to give yet."""
        worlds = mask if self._active is None else self._active if mask is None else mask & self._active
        return worlds is None or bool(worlds.any())

    def sync(self, actions: torch.Tensor) -> None:
        """Exchange with the worker where a step starts: take a new result, and request the next. An action that
        waits does so here, and an action writes its result into its columns of ``actions``, before the step takes
        them."""
        if self.term.on_missing is OnMissing.WAIT:
            if self.columns is not None and self.runs():
                self.wait()
        elif self.term.executor is Executor.INLINE:
            self._latch(self._call(self._snapshot()), self.episode)
        else:
            with self._lock:
                self._raise()
                result, self._result = self._result, None
                idle = not self._busy and self._request is None
            if result is not None:
                self._latch(*result[1:])
            if idle:
                self._submit()
        if self.columns is not None:
            given = self.fresh if self._active is None else self.fresh & self._active
            actions[:, self.columns] = torch.where(given[:, None], self.value, actions[:, self.columns])

    def wait(self) -> None:
        """Request a result of the current state and block until it arrives, keeping the viewer responsive."""
        deadline = None if self.term.timeout is None else time.monotonic() + self.term.timeout
        inline = self.term.executor is Executor.INLINE
        serial = None if inline else self._submit()
        while True:
            if inline:
                value, episode = self._call(self._snapshot()), self.episode
            else:
                with self._lock:
                    self._raise()
                    if self._result is None and (self._busy or self._request is not None):
                        self._lock.wait(0.002)
                    result, self._result = self._result, None
                    idle = not self._busy and self._request is None
                # A result of another request is of a wait that timed out, and of the state that wait saw.
                _, value, episode = result if result is not None and result[0] == serial else (None, None, None)
                if value is None and idle:
                    serial = self._submit()  # The worker returned None, as it has no result yet: ask again
            if value is not None:
                self._latch(value, episode)
                return
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"The external term '{self._name}' waited more than {self.term.timeout} s.")
            self._idle()
            if inline:
                time.sleep(0.001)

    def shutdown(self) -> None:
        """Stop the worker, which runs the term's ``close`` after its last ``compute``."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._lock.notify_all()
        if self._thread is None:
            self._close()
            return
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            logger.warning(f"The external term '{self._name}' is still computing: it closes once 'compute' returns.")

    def _snapshot(self) -> dict[str, Any]:
        """Return copies of the inputs that ``compute`` names, which it may keep and change."""
        names = hook_arguments(self.term.compute, self._arguments)
        return {name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in names.items()}

    def _submit(self) -> int:
        """Hand the inputs to the thread, with the episodes they are of, and return the number of the request."""
        request = self._snapshot()
        with self._lock:
            self._serial += 1
            self._request = (self._serial, request, self.episode.clone())
            if self._thread is None:
                self._thread = threading.Thread(target=self._serve, name=f"mdp2-external-{self._name}", daemon=True)
                self._thread.start()
            self._lock.notify_all()
            return self._serial

    def _call(self, arguments: dict[str, Any]) -> Any:
        """Run the term's ``start`` once, then its ``compute``, in the calling thread."""
        if not self._started:
            self._started = True
            if self.term.start is not None:
                self.term.start()
        return self.term.compute(**hook_arguments(self.term.compute, {**arguments, "post": self._post}))

    def _close(self) -> None:
        if self.term.close is not None:
            self.term.close()

    def _latch(self, value: Any, episode: torch.Tensor) -> None:
        """Copy a result into the buffer that the step reads, in the worlds whose episode it is of."""
        if value is None:
            return
        value = torch.as_tensor(value).to(self.value.device, self.value.dtype, non_blocking=True)
        value = value.reshape(self.value.shape)
        current = episode == self.episode
        self.value.copy_(torch.where(current.view(-1, *[1] * (value.ndim - 1)), value, self.value))
        self.fresh.logical_or_(current)

    def _raise(self) -> None:
        if self._error is not None:
            error, self._error = self._error, None
            raise RuntimeError(f"The compute of the external term '{self._name}' failed in its worker.") from error

    def _serve(self) -> None:
        """Run requests as they arrive, one at a time, until the worker closes; then run the term's ``close``."""
        while True:
            with self._lock:
                while self._request is None and not self._closed:
                    self._lock.wait()
                if self._closed:
                    break
                (serial, arguments, episode), self._request = self._request, None
                self._busy = True
            value, error = None, None
            try:
                value = self._call(arguments)
            except BaseException as exception:  # Raised in the thread that steps, at its next exchange
                error = exception
            with self._lock:
                self._result, self._error, self._busy = (serial, value, episode), error, False
                self._lock.notify_all()
        try:
            self._close()
        except Exception:
            logger.exception(f"The close of the external term '{self._name}' failed.")


def external_workers(
    mdp: MDP,
    state: MDPState,
    idle: Callable[[], None] = lambda: None,
    post: Callable[[Callable], None] | None = None,
) -> list[ExternalWorker]:
    """Bind the workers of the MDP's external terms to it, and return them.

    The caller calls :meth:`ExternalWorker.sync` on each where a step starts, with the actions of the step, and
    :meth:`ExternalWorker.shutdown` when it is done. ``idle`` runs while a term waits, such as to render the viewer, and
    ``post`` takes the functions that a ``compute`` posts.
    """
    workers = []
    for op in mdp.term_ops:
        term = getattr(op.compute, "__self__", None)
        if isinstance(term, ExternalTerm):
            # The worker of a use that an earlier MDP had came with its cache, see :func:`~.runtime.migrate`.
            worker = state.caches[op.name].setdefault("external", ExternalWorker(term, mdp.num_worlds))
            worker.bind(op, mdp, state, idle, post)
            workers.append(worker)
    return workers
