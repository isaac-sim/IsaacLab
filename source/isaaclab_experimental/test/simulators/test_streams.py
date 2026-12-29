# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stream: per-world time series read at a per-world cursor, from a bank of series."""

import torch
from isaaclab_experimental.simulators import Stream

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
P, T, C = 3, 10, 2


def bank() -> torch.Tensor:
    """bank[p, t, c] = 1000 p + 10 t + c."""
    p, t, c = torch.meshgrid(torch.arange(P), torch.arange(T), torch.arange(C), indexing="ij")
    return (1000 * p + 10 * t + c).float().to(DEVICE)


def expected(series: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """Values of each world's series at times (worlds, k), as (worlds, C, k)."""
    return (
        1000 * series[:, None, None] + 10 * times[:, None, :] + torch.arange(C, device=DEVICE)[None, :, None]
    ).float()


def test_now_and_window_follow_the_cursor():
    stream = Stream("load", ("a", "b"), bank(), num_worlds=4, step_samples=3, horizon=2, random_start=False)
    keys = torch.tensor([5, 6, 7, 8], dtype=torch.int32, device=DEVICE)
    stream.reset(torch.ones(4, dtype=torch.bool, device=DEVICE), keys)
    series = stream.series.clone()
    for cursor in (0, 3, 6, 9, 2):  # wraps: 12 -> 2
        assert stream.cursor.tolist() == [cursor] * 4
        times = torch.tensor([cursor, cursor + 3, cursor + 6], device=DEVICE) % T
        both = expected(series, times.expand(4, 3))
        assert torch.equal(stream.now(), both[:, :, 0])
        assert torch.equal(stream.window(), both[:, :, 1:])
        stream.advance()


def test_stream_wraps_and_exhausts():
    stream = Stream("load", ("a", "b"), bank(), num_worlds=2, step_samples=3, horizon=2, wrap=False, random_start=False)
    stream.reset(torch.ones(2, dtype=torch.bool, device=DEVICE), None)
    # Without wrapping, a step's reads must stay in the series: cursor + (horizon + 1) * step_samples <= T - 1 for the
    # next step, so the episode ends at the step after which they would not.
    flags = []
    for _ in range(4):
        flags.append(stream.exhausted.tolist())
        assert stream.window().max() < 1000 * P  # never out of range: reads are clamped
        stream.advance()
    assert flags == [[False, False], [True, True], [True, True], [True, True]]
    last = stream.series[:, None, None] * 1000 + 10 * (T - 1) + torch.arange(C, device=DEVICE)[None, :, None]
    assert torch.equal(stream.window(), last.float().expand(2, C, 2))  # clamped at the series' end


def test_keys_pick_series_and_start():
    stream = Stream("load", ("a", "b"), bank(), num_worlds=64, step_samples=1)
    keys = torch.arange(64, dtype=torch.int32, device=DEVICE)
    stream.reset(torch.ones(64, dtype=torch.bool, device=DEVICE), keys)
    first = stream.series.clone(), stream.cursor.clone()
    assert set(first[0].tolist()) == set(range(P)) and first[1].max() < T and len(set(first[1].tolist())) > 3
    stream.advance()
    stream.reset(torch.ones(64, dtype=torch.bool, device=DEVICE), keys)
    assert torch.equal(stream.series, first[0]) and torch.equal(stream.cursor, first[1])


def test_reset_touches_only_masked_worlds():
    stream = Stream("load", ("a", "b"), bank(), num_worlds=4, step_samples=1)
    stream.reset(torch.ones(4, dtype=torch.bool, device=DEVICE), torch.arange(4, dtype=torch.int32, device=DEVICE))
    stream.advance()
    before = stream.series.clone(), stream.cursor.clone()
    mask = torch.tensor([False, True, False, False], device=DEVICE)
    stream.reset(mask, torch.full((4,), 99, dtype=torch.int32, device=DEVICE))
    for after, old in zip((stream.series, stream.cursor), before):
        assert torch.equal(after[~mask], old[~mask])
