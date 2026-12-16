# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the per-episode distances of the velocity command term."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.utils import instantiate

pytestmark = pytest.mark.unit

STEP_DT = 0.5


def _make_command_term(num_envs: int):
    """Build the command term on a stand-in environment whose robot velocities the test sets."""
    data = SimpleNamespace(
        root_lin_vel_w=SimpleNamespace(torch=torch.zeros(num_envs, 3)),
        root_lin_vel_b=SimpleNamespace(torch=torch.zeros(num_envs, 3)),
        root_ang_vel_b=SimpleNamespace(torch=torch.zeros(num_envs, 3)),
    )
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        step_dt=STEP_DT,
        scene={"robot": SimpleNamespace(data=data)},
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda term: None)),
        extras={},
    )
    cfg = UniformVelocityCommandCfg(
        asset_name="robot",
        # never resample on its own: the test writes each command, as a resample would
        resampling_time_range=(100.0, 100.0),
        debug_vis=False,
        ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)),
    )
    return instantiate(cfg, env), data


def test_episode_distances_follow_every_command_and_clear_on_reset() -> None:
    """Integrate the planar norms of every command and robot velocity, and clear only the reset environments."""
    term, data = _make_command_term(num_envs=2)
    term.reset()
    # environment 0 is commanded 5 m/s for two steps, then 1 m/s for two steps (as after a resample);
    # environment 1 is commanded 1 m/s throughout. Yaw rates and vertical velocities are not planar distance.
    commands = [[[3.0, 4.0, 2.0], [1.0, 0.0, -2.0]]] * 2 + [[[0.0, 1.0, 2.0], [1.0, 0.0, -2.0]]] * 2
    data.root_lin_vel_w.torch[:] = torch.tensor([[0.6, 0.8, 9.0], [-1.0, 0.0, -9.0]])
    for command in commands:
        term.vel_command_b[:] = torch.tensor(command)
        term.compute(dt=STEP_DT)

    # env 0: (5 + 5 + 1 + 1) * 0.5 = 6 m commanded, 4 * 1 * 0.5 = 2 m traveled; env 1: 2 m and 2 m
    torch.testing.assert_close(term.commanded_distance, torch.tensor([6.0, 2.0]))
    torch.testing.assert_close(term.traveled_distance, torch.tensor([2.0, 2.0]))

    term.reset(env_ids=torch.tensor([1]))

    torch.testing.assert_close(term.commanded_distance, torch.tensor([6.0, 0.0]))
    torch.testing.assert_close(term.traveled_distance, torch.tensor([2.0, 0.0]))
