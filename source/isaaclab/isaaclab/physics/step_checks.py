# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Report accumulated step failures outside graph capture, immediately or after a group of replays."""

from __future__ import annotations

import builtins
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

import torch


class _Pending:
    def __init__(self, reports: list[Callable[[], None]]):
        self.reports = reports
        self.callbacks: set[Callable[[], None]] = set()
        self.flags: dict[str, torch.Tensor] = {}


_active: ContextVar[dict[int, _Pending] | None] = ContextVar("step_checks", default=None)


def _pending(owner: object) -> _Pending | None:
    scopes = _active.get()
    return scopes.get(id(owner)) if scopes else None


def is_deferred(owner: object) -> bool:
    """Whether the owner must preserve its status until the reporting boundary."""
    return _pending(owner) is not None


@contextmanager
def defer(*owners: object) -> Iterator[None]:
    """Report checks for the given objects on exit, including on exceptional exit.

    The outermost scope for each owner reports its failures. Checks on other objects
    remain immediate. Use only for work that can safely continue after a failure.
    Keep the owners alive on the same stream without reset, capture, or coroutine
    suspension. Leave the scope before consuming results. Only calls to this
    module's reporting functions participate. Simultaneous failures are raised
    together, with the original step exception first if the step itself failed.
    """
    if not owners:
        raise ValueError("Provide at least one owner for deferred step checks.")
    reports: list[Callable[[], None]] = []
    scopes = dict(_active.get() or {})
    for owner in owners:
        if id(owner) not in scopes:
            scopes[id(owner)] = _Pending(reports)
    token = _active.set(scopes)
    step_error = None
    try:
        yield
    except BaseException as exc:
        step_error = exc
        raise
    finally:
        _active.reset(token)
        # Disarm copies of this context before invoking user code.
        scopes.clear()
        failures = []
        for report in reports:
            try:
                report()
            except Exception as exc:
                failures.append(exc)
        if failures and step_error is not None:
            raise builtins.BaseExceptionGroup("Step and deferred checks failed", [step_error, *failures]) from None
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise builtins.ExceptionGroup("Multiple step checks failed", failures)


def run_once(owner: object, check: Callable[[], None]) -> None:
    """Run a host check now or once at scope exit for a status that already accumulates on device.

    Pass the same hashable callable each time. For transient flags, use :func:`raise_if`.
    """
    pending = _pending(owner)
    if pending is None:
        check()
    elif check not in pending.callbacks:
        pending.callbacks.add(check)
        pending.reports.append(check)


def _report(flag: torch.Tensor, message: str) -> None:
    if flag:
        raise RuntimeError(message)


def raise_if(owner: object, flag: torch.Tensor, message: str) -> None:
    """Raise for a scalar boolean failure flag, retaining transient failures across replays.

    Use a stable message for each condition. Deferred checks take a device copy on
    first use because the next replay can overwrite the original tensor.
    """
    if flag.dtype != torch.bool or flag.numel() != 1:
        raise ValueError("Expected a single boolean failure flag.")
    pending = _pending(owner)
    if pending is None:
        _report(flag, message)
    elif message in pending.flags:
        pending.flags[message].logical_or_(flag.reshape(()))
    else:
        saved = pending.flags[message] = flag.reshape(()).clone()
        pending.reports.append(partial(_report, saved, message))
