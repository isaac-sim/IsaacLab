# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The workers of external terms, see :class:`~.terms.ExternalTerm`.

The step only reads the newest result, from a buffer on the device. The environment exchanges requests and results
with the term's worker on the host, where each step starts, and waits for a result there or holds the last one.
"""

from __future__ import annotations

import concurrent.futures
import logging
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import torch
import warp as wp

from .compiled import MDP, MDPState
from .config import Phase
from .plan import TermOp
from .terms import Executor, ExternalTerm, OnMissing, hook_arguments

logger = logging.getLogger(__name__)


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
        self._requests: queue.SimpleQueue[tuple[Future, dict[str, Any]] | None] = queue.SimpleQueue()
        self._pending: tuple[Future, torch.Tensor] | None = None  # The last request, with the episodes it is of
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
        elif self._pending is None or self._pending[0].done():
            if self._pending is not None:
                self._latch(*self._take())
            self._submit()
        if self.columns is not None:
            given = self.fresh if self._active is None else self.fresh & self._active
            actions[:, self.columns] = torch.where(given[:, None], self.value, actions[:, self.columns])

    def wait(self) -> None:
        """Request a result of the current state and block until it arrives, keeping the viewer responsive."""
        deadline = None if self.term.timeout is None else time.monotonic() + self.term.timeout
        inline = self.term.executor is Executor.INLINE
        if not inline:
            self._submit()
        while True:
            value = episode = None
            if inline:
                value, episode = self._call(self._snapshot()), self.episode
            elif concurrent.futures.wait([self._pending[0]], timeout=0.002).done:
                value, episode = self._take()
                if value is None:
                    self._submit()  # The worker returned None, as it has no result yet: ask again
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
        if self._closed:
            return
        self._closed = True
        if self._thread is None:
            self._close()
            return
        if self._pending is not None:
            self._pending[0].cancel()
        self._requests.put(None)
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            logger.warning(f"The external term '{self._name}' is still computing: it closes once 'compute' returns.")

    def _snapshot(self) -> dict[str, Any]:
        """Return copies of the inputs that ``compute`` names, which it may keep and change."""
        names = hook_arguments(self.term.compute, self._arguments)
        return {name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in names.items()}

    def _submit(self) -> None:
        """Hand the inputs to the thread, with the episodes they are of. A request that has not started yet is of a
        state that has passed, as of a wait that timed out, and is dropped."""
        if self._pending is not None:
            self._pending[0].cancel()
        future = Future()
        self._pending = (future, self.episode.clone())
        if self._thread is None:
            self._thread = threading.Thread(target=self._serve, name=f"mdp2-external-{self._name}", daemon=True)
            self._thread.start()
        self._requests.put((future, self._snapshot()))

    def _take(self) -> tuple[Any, torch.Tensor]:
        """Return the result of the last request, which is done, with the episodes it is of."""
        (future, episode), self._pending = self._pending, None
        if (error := future.exception()) is not None:
            raise RuntimeError(f"The compute of the external term '{self._name}' failed in its worker.") from error
        return future.result(), episode

    def _call(self, arguments: dict[str, Any]) -> Any:
        """Run the term's ``start`` once, then its ``compute``, in the calling thread."""
        if not self._started:
            self._started = True
            if self.term.start is not None:
                self.term.start()
        return self.term.compute(**hook_arguments(self.term.compute, {**arguments, "post": self._post}))

    def _close(self) -> None:
        """Run the term's ``close``, and log its failure: the environment goes on closing."""
        try:
            if self.term.close is not None:
                self.term.close()
        except Exception:
            logger.exception(f"The close of the external term '{self._name}' failed.")

    def _latch(self, value: Any, episode: torch.Tensor) -> None:
        """Copy a result into the buffer that the step reads, in the worlds whose episode it is of."""
        if value is None:
            return
        value = torch.as_tensor(value).to(self.value.device, self.value.dtype, non_blocking=True)
        if value.shape != self.value.shape:
            raise ValueError(
                f"The external term '{self._name}' returned shape {tuple(value.shape)},"
                f" expected {tuple(self.value.shape)}."
            )
        current = episode == self.episode
        self.value.copy_(torch.where(current.view(-1, *[1] * (value.ndim - 1)), value, self.value))
        self.fresh.logical_or_(current)

    def _serve(self) -> None:
        """Run requests as they arrive, one at a time, until the worker closes; then run the term's ``close``."""
        while (request := self._requests.get()) is not None:
            future, arguments = request
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(self._call(arguments))
            except BaseException as error:  # Raised in the thread that steps, when it takes the result
                future.set_exception(error)
        self._close()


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
        if op.external is not None:
            # The worker of a use that an earlier MDP had came with its cache, see :func:`~.runtime.migrate`.
            worker = state.caches[op.name].setdefault("external", ExternalWorker(op.external, mdp.num_worlds))
            worker.bind(op, mdp, state, idle, post)
            workers.append(worker)
    return workers
