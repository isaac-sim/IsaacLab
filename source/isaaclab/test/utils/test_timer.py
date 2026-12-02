# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import statistics
import time

import pytest
import warp as wp

wp.init()

import isaaclab.utils.timer as timer_module
from isaaclab.utils.timer import Timer, TimerError

pytestmark = pytest.mark.unit


class _FakeClock:
    """Manually advanced replacement for :func:`time.perf_counter`."""

    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch) -> _FakeClock:
    """Patch the timer clock so elapsed times are exact and tests do not sleep."""
    fake_clock = _FakeClock()
    monkeypatch.setattr(timer_module.time, "perf_counter", fake_clock)
    return fake_clock


@pytest.mark.parametrize(
    "kwargs, elapsed, remaining",
    [
        ({}, 14.0, {"cpu": 0.0, "other": 0.0}),
        ({"synchronize": "none"}, 2.0, {"cpu": 5.0, "other": 7.0}),
        ({"synchronize": "both"}, 5.0, {"cpu": 0.0, "other": 0.0}),
        ({"synchronize": "both", "device": "cpu"}, 5.0, {"cpu": 0.0, "other": 7.0}),
        ({"device": "cpu"}, 7.0, {"cpu": 0.0, "other": 7.0}),
    ],
)
def test_timer_as_context_manager(clock, monkeypatch, kwargs, elapsed, remaining):
    """Synchronization boundaries determine which pending work is charged to the timer."""
    Timer.reset()
    pending = {"cpu": 2.0, "other": 7.0}

    def synchronize_all():
        clock.advance(sum(pending.values()))
        pending.update(cpu=0.0, other=0.0)

    def synchronize_device(device):
        clock.advance(pending[str(device)])
        pending[str(device)] = 0.0

    monkeypatch.setattr(wp, "synchronize", synchronize_all)
    monkeypatch.setattr(wp, "synchronize_device", synchronize_device)
    with Timer(**kwargs) as timer:
        assert timer.time_elapsed == 0.0
        clock.advance(1.0)
        assert timer.time_elapsed == 1.0
        clock.advance(1.0)
        pending["cpu"] += 3.0
        assert timer.time_elapsed == 2.0
    assert timer.total_run_time == elapsed
    assert pending == remaining


def test_named_timer_statistics(clock):
    """Test that a named timer logs its single measurement to the global dict and the getters."""
    Timer.reset()
    # used as a regular object, start()/stop() bracket the measurement
    timer = Timer()
    timer.start()
    assert timer.time_elapsed == 0.0
    clock.advance(1.0)
    assert timer.time_elapsed == 1.0
    timer.stop()
    assert timer.total_run_time == 1.0

    timer_name = "test_named_timer"

    with Timer(name=timer_name):
        clock.advance(0.5)

    info = Timer.timing_info[timer_name]
    assert set(info) == {"last", "mean", "std", "n"}
    assert info["n"] == 1
    assert info["last"] == 0.5
    # For a single measurement, std is 0 and mean equals last
    assert info["std"] == 0.0
    assert info["mean"] == info["last"]
    # get_timer_info returns the last elapsed time (backward compatibility)
    last_time = Timer.get_timer_info(timer_name)
    assert isinstance(last_time, float)
    assert last_time == info["last"]
    assert Timer.get_timer_statistics(timer_name) == info

    # the getters raise TimerError for a non-existent timer
    for getter in (Timer.get_timer_info, Timer.get_timer_statistics):
        with pytest.raises(TimerError):
            getter("nonexistent_timer")


def test_welford_statistics_multiple_iterations(clock):
    """Test that Welford's algorithm correctly computes statistics over multiple timer instances."""
    Timer.reset()
    timer_name = "test_welford"
    durations = [1.0, 2.0, 3.0, 4.0, 5.0]

    for duration in durations:
        with Timer(name=timer_name):
            clock.advance(duration)

    stats = Timer.get_timer_statistics(timer_name)
    assert stats["n"] == len(durations)
    assert stats["last"] == durations[-1]
    assert stats["mean"] == pytest.approx(statistics.mean(durations))
    assert stats["std"] == pytest.approx(statistics.stdev(durations))


def test_instance_enable_toggle(monkeypatch):
    """Test that per-instance enable=False disables a single timer."""
    Timer.reset()

    def unexpected_sync(*args):
        pytest.fail("Disabled timers must not resolve or synchronize devices")

    monkeypatch.setattr(wp, "get_device", unexpected_sync)
    monkeypatch.setattr(wp, "synchronize", unexpected_sync)
    monkeypatch.setattr(wp, "synchronize_device", unexpected_sync)
    timer = Timer(name="instance_disabled", enable=False, synchronize="both", device="cpu")
    timer.start()
    time.sleep(0.01)
    timer.stop()

    assert "instance_disabled" not in Timer.timing_info
    assert timer.total_run_time == 0.0

    # Timer.enable=False globally disables every timer
    try:
        Timer.enable = False
        timer = Timer(name="disabled_timer")
        timer.start()
        timer.stop()
        assert "disabled_timer" not in Timer.timing_info
        assert timer.total_run_time == 0.0
    finally:
        Timer.enable = True


def test_reset_specific_timer():
    """Test that Timer.reset(name) only resets the specified timer."""
    Timer.reset()

    with Timer(name="keep"):
        time.sleep(0.01)
    with Timer(name="remove"):
        time.sleep(0.01)

    assert "keep" in Timer.timing_info
    assert "remove" in Timer.timing_info

    Timer.reset("remove")

    assert "keep" in Timer.timing_info
    assert "remove" not in Timer.timing_info
