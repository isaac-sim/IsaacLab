# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay boundary contracts for application and solver checks."""

import builtins

import pytest
import torch

from isaaclab.physics import step_checks
from isaaclab.test.utils import DeviceScope, test_devices


def test_reused_failure_flag():
    """Later successful replays cannot erase the first failure or contaminate the next decision."""
    owner = object()
    flag = torch.tensor(True)
    with pytest.raises(RuntimeError, match="invalid surface"):
        step_checks.raise_if(owner, flag, "invalid surface")

    completed = []
    with pytest.raises(RuntimeError, match="invalid surface"):
        with step_checks.defer(owner):
            step_checks.raise_if(owner, flag, "invalid surface")
            flag.fill_(False)
            with step_checks.defer(owner):
                step_checks.raise_if(owner, flag, "invalid surface")
            completed.append(True)
    assert completed
    with step_checks.defer(owner):
        step_checks.raise_if(owner, flag, "invalid surface")
        flag.fill_(True)
    assert flag.item()


def test_independent_owners_and_exception_cleanup():
    """Only selected owners wait. Every pending check runs even when another fails."""
    solver, observer = object(), object()
    calls = []

    def check():
        calls.append("solver")
        raise RuntimeError("grid failure")

    with pytest.raises(builtins.ExceptionGroup) as error:
        with step_checks.defer(solver, observer):
            step_checks.run_once(solver, check)
            step_checks.run_once(solver, check)
            step_checks.raise_if(observer, torch.tensor(False), "late failure")
            step_checks.raise_if(observer, torch.tensor(True), "late failure")
            step_checks.run_once(object(), lambda: calls.append("other"))
            assert calls == ["other"]
    assert calls == ["other", "solver"]
    assert [str(exc) for exc in error.value.exceptions] == ["grid failure", "late failure"]
    assert not step_checks.is_deferred(observer)


def test_step_and_report_fail_together():
    """Preserve the original exception alongside failures discovered during cleanup."""
    owner = object()
    original = ValueError("step failed")
    with pytest.raises(builtins.ExceptionGroup) as caught:
        with step_checks.defer(owner):
            step_checks.raise_if(owner, torch.tensor(True), "grid failed")
            raise original
    step, report = caught.value.exceptions
    assert step is original
    assert isinstance(report, RuntimeError)
    assert str(report) == "grid failed"
    assert not step_checks.is_deferred(owner)

    with pytest.raises(ValueError) as caught_step:
        with step_checks.defer(owner):
            raise original
    assert caught_step.value is original


@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature:UserWarning")
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_replayed_flag_is_not_read_on_each_step(device):
    """Replays overwrite one output buffer. Only the reporting boundary may read it on the host."""
    owner = object()
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        signal = torch.zeros((), dtype=torch.bool, device=device)
        output = torch.empty_like(signal)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            output.copy_(signal)

        previous = torch.cuda.get_sync_debug_mode()
        with pytest.raises(RuntimeError, match="invalid step"):
            with step_checks.defer(owner):
                try:
                    torch.cuda.set_sync_debug_mode("error")
                    for failed in (False, True, False):
                        signal.fill_(failed)
                        graph.replay()
                        step_checks.raise_if(owner, output, "invalid step")
                finally:
                    torch.cuda.set_sync_debug_mode(previous)
        assert not output.item()
