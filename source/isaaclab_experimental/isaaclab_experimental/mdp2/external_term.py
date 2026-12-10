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
    returns the output of every world, shape ``(num_worlds, *shape)``, or None when it has none yet, such as a device
    without a valid frame. It runs in the term's worker, where it may block, read values on the host, and call any
    library. If it names ``post``, it gets a function that takes ``fn(env)`` to run where the next step starts, such
    as ``post(lambda env: env.tune("rewards.track.weight", 3.0))``.

    As an action, the term takes no columns of the policy's action, ``shape=("worlds", 0)``, and writes its result to
    its one output, before the physics steps; requests take the state that the last step left. As an observation or
    a quantity, a waiting term requests and waits where it is computed, such as after the cameras rendered, and a
    holding one requests where the step starts.

    A reset clears the output of a holding term in the worlds it resets, and these worlds drop the result of a request
    from their last episode.
    """

    compute: Callable[..., Any] | None = None
    on_missing: OnMissing = OnMissing.WAIT
    executor: Executor = Executor.THREAD
    timeout: float | None = None  # Seconds that a wait may take before it raises, None for no limit
    start: Callable[[], None] | None = None  # Run once in the worker before the first ``compute``, such as to load
    close: Callable[[], None] | None = None  # Run once when the environment closes or drops the term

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
    ) -> Any:
        """Return the newest result, after waiting for it where the term waits; an action writes it to its output.

        A method, so that :func:`external_workers` finds the term of an op by its hook."""
        return _read(cache, mask, **arguments)


def _read(cache: dict, mask: torch.Tensor | None = None, **arguments: Any) -> Any:
    worker: ExternalWorker = cache["external"]
    if worker.output is None:
        if worker.term.on_missing is OnMissing.WAIT:
            worker.wait()
        return worker.value
    target = arguments[worker.output]
    value = worker.value.view(target.shape)
    target.copy_(value if mask is None else torch.where(mask.view(-1, *[1] * (value.ndim - 1)), value, target))
    return None


def _clear(cache: dict, mask: torch.Tensor, **arguments: Any) -> None:
    """Clear the output in the reset worlds, which then drop the result of a request from their last episode."""
    worker: ExternalWorker = cache["external"]
    worker.value.masked_fill_(mask.view(-1, *[1] * (worker.value.ndim - 1)), 0)
    worker.episode.add_(mask)


class ExternalWorker:
    """The worker of one use of an :class:`ExternalTerm`: its thread, its request in flight, and its newest result."""

    def __init__(self, term: ExternalTerm, num_worlds: int) -> None:
        self.term = term
        self.num_worlds = num_worlds
        self.value: torch.Tensor | None = None  # The newest result, which the step reads; written in place
        self.episode: torch.Tensor | None = None  # Counts each world's resets, to drop results of earlier episodes
        self.output: str | None = None  # Actions: the argument of the output that the result is written to
        self.requests = 0  # Requests that completed, with a result or without
        self._arguments: dict[str, Any] = {}
        self._idle: Callable[[], None] = lambda: None
        self._post: Callable[[Callable], None] | None = None
        self._lock = threading.Condition()
        self._request: tuple[dict[str, Any], torch.Tensor] | None = None  # Waiting for the thread
        self._result: tuple[Any, torch.Tensor] | None = None  # Waiting for the step
        self._busy = False
        self._error: BaseException | None = None
        self._closed = False
        self._started = False
        self._thread: threading.Thread | None = None

    def bind(
        self, op: TermOp, arguments: dict[str, Any], device: str, idle: Callable[[], None], post: Callable
    ) -> None:
        """Bind the worker to its op in an MDP: allocate its buffers, and start its thread once."""
        shape = (self.num_worlds, *op.shape)
        if op.phase is Phase.ACTIONS:
            outputs = [argument for argument, selector in op.inputs.items() if selector in op.writes]
            if len(outputs) != 1 or op.shape != (0,):
                raise ValueError(
                    f"{op.name}: an external action takes no columns of the action, shape=('worlds', 0), and writes one"
                    f" output, got shape {('worlds', *op.shape)} and outputs {outputs}."
                )
            self.output = outputs[0]
            shape = arguments[self.output].shape
        dtype = wp.dtype_to_torch(op.dtype)
        if self.value is None or self.value.shape != shape or self.value.dtype != dtype:
            self.value = torch.zeros(shape, dtype=dtype, device=device)
            self.episode = torch.zeros(self.num_worlds, dtype=torch.int32, device=device)
        self._arguments, self._idle, self._post = arguments, idle, post
        if self.term.executor is Executor.THREAD and self._thread is None:
            self._thread = threading.Thread(target=self._serve, name=f"mdp2-external-{op.name}", daemon=True)
            self._thread.start()

    def sync(self) -> None:
        """Exchange with the worker where a step starts: take a new result, and request the next. An action that
        waits does so here, before the physics steps."""
        if self.term.on_missing is OnMissing.WAIT:
            if self.output is not None:
                self.wait()
            return
        if self.term.executor is Executor.INLINE:
            self._latch((self._call(self._arguments), self.episode))
            return
        with self._lock:
            self._raise()
            result, self._result = self._result, None
            idle = not self._busy and self._request is None
        if result is not None:
            self._latch(result)
        if idle:
            self._submit()

    def wait(self) -> None:
        """Request a result of the current state and block until it arrives, keeping the viewer responsive."""
        deadline = None if self.term.timeout is None else time.monotonic() + self.term.timeout
        inline = self.term.executor is Executor.INLINE
        if not inline:
            self._submit()
        while True:
            if inline:
                value = self._call(self._arguments)
                result = None if value is None else (value, self.episode)
            else:
                with self._lock:
                    self._raise()
                    if self._result is None and (self._busy or self._request is not None):
                        self._lock.wait(0.002)
                    result, self._result = self._result, None
                    # A worker that returned None has no result yet: ask again.
                    again = result is None and not self._busy and self._request is None
                if again:
                    self._submit()
            if result is not None and result[0] is not None:
                self._latch(result)
                return
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"An external term waited more than {self.term.timeout} s for its result.")
            self._idle()
            if inline:
                time.sleep(0.001)

    def shutdown(self) -> None:
        """Stop the thread and run the term's ``close``."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._lock.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self.term.close is not None:
            self.term.close()

    def _submit(self) -> None:
        """Hand copies of the inputs to the thread, with the episodes they are of."""
        names = hook_arguments(self.term.compute, self._arguments)
        request = {name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in names.items()}
        with self._lock:
            self._request = (request, self.episode.clone())
            self._lock.notify_all()

    def _call(self, arguments: dict[str, Any]) -> Any:
        """Run the term's ``start`` once, then its ``compute``, in the calling thread."""
        if not self._started:
            self._started = True
            if self.term.start is not None:
                self.term.start()
        self.requests += 1
        return self.term.compute(**hook_arguments(self.term.compute, {**arguments, "post": self._post}))

    def _latch(self, result: tuple[Any, torch.Tensor]) -> None:
        """Copy a result into the buffer that the step reads, in the worlds whose episode it is of."""
        value, episode = result
        if value is None:
            return
        value = torch.as_tensor(value).to(self.value.device, self.value.dtype, non_blocking=True)
        value = value.reshape(self.value.shape)
        fresh = (episode == self.episode).view(-1, *[1] * (value.ndim - 1))
        self.value.copy_(torch.where(fresh, value, self.value))

    def _raise(self) -> None:
        if self._error is not None:
            error, self._error = self._error, None
            raise RuntimeError("An external term's compute failed in its worker.") from error

    def _serve(self) -> None:
        """Run requests as they arrive, one at a time, until the worker closes."""
        while True:
            with self._lock:
                while self._request is None and not self._closed:
                    self._lock.wait()
                if self._closed:
                    return
                (arguments, episode), self._request = self._request, None
                self._busy = True
            value, error = None, None
            try:
                value = self._call(arguments)
            except BaseException as exception:  # Raised in the thread that steps, at its next exchange
                error = exception
            with self._lock:
                self._result, self._error, self._busy = (value, episode), error, False
                self._lock.notify_all()


def external_workers(
    mdp: MDP,
    state: MDPState,
    idle: Callable[[], None] = lambda: None,
    post: Callable[[Callable], None] | None = None,
) -> list[ExternalWorker]:
    """Bind the workers of the MDP's external terms to it, and return them.

    The caller calls :meth:`ExternalWorker.sync` on each where a step starts, before the actions apply, and
    :meth:`ExternalWorker.shutdown` when it is done. ``idle`` runs while a term waits, such as to render the viewer, and
    ``post`` takes the functions that a ``compute`` posts.
    """
    workers = []
    for op in mdp.term_ops:
        term = getattr(op.compute, "__self__", None)
        if isinstance(term, ExternalTerm):
            # The worker of a use that an earlier MDP had came with its cache, see :func:`~.runtime.migrate`.
            worker = state.caches[op.name].setdefault("external", ExternalWorker(term, mdp.num_worlds))
            worker.bind(op, state.arguments[op.name], mdp.device, idle, post)
            workers.append(worker)
    return workers
