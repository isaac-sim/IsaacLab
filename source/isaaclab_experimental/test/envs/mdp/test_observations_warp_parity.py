# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Parity tests for warp-first observation MDP terms."""

from __future__ import annotations

import pytest
import torch
import warp as wp

# Skip entire module if no CUDA device available
wp.init()
pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA device required")

import isaaclab_experimental.deprecated.envs.mdp.observations as warp_obs
from parity_helpers import (
    CMD_DIM,
    NUM_ACTIONS,
    NUM_ENVS,
    NUM_JOINTS,
    assert_close,
    mutate_art_data,
    run_warp_captured_mutated,
    run_warp_obs,
)

import isaaclab.envs.mdp.observations as stable_obs

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture(autouse=True)
def _clear_caches():
    yield
    for fn in [warp_obs.generated_commands]:
        for attr in list(vars(fn)):
            if attr.startswith("_"):
                delattr(fn, attr)


# ============================================================================
# Observation parity tests (from test_mdp_warp_parity.py)
# ============================================================================


class TestObservationParity:
    """Verify experimental observation Warp kernels match stable torch implementations.

    Each term is checked eagerly, then captured, has its inputs overwritten in place, and is
    replayed: the replay must match stable on the *new* data, which proves it is capture-safe.
    """

    @staticmethod
    def _check(warp_fn, stable_fn, warp_env, stable_env, art_data, shape, **kwargs):
        assert_close(run_warp_obs(warp_fn, warp_env, shape, **kwargs), stable_fn(stable_env, **kwargs))
        actual_cap = run_warp_captured_mutated(
            warp_fn, warp_env, lambda: mutate_art_data(art_data, warp_env), shape=shape, **kwargs
        )
        assert_close(actual_cap, stable_fn(stable_env, **kwargs))

    # -- Root state observations ------------------------------------------------

    def test_base_pos_z(self, warp_env, stable_env, art_data, all_joints_cfg):
        self._check(
            warp_obs.base_pos_z,
            stable_obs.base_pos_z,
            warp_env,
            stable_env,
            art_data,
            (NUM_ENVS, 1),
            asset_cfg=all_joints_cfg,
        )

    def test_base_lin_vel(self, warp_env, stable_env, art_data, all_joints_cfg):
        self._check(
            warp_obs.base_lin_vel,
            stable_obs.base_lin_vel,
            warp_env,
            stable_env,
            art_data,
            (NUM_ENVS, 3),
            asset_cfg=all_joints_cfg,
        )

    def test_base_ang_vel(self, warp_env, stable_env, art_data, all_joints_cfg):
        self._check(
            warp_obs.base_ang_vel,
            stable_obs.base_ang_vel,
            warp_env,
            stable_env,
            art_data,
            (NUM_ENVS, 3),
            asset_cfg=all_joints_cfg,
        )

    def test_projected_gravity(self, warp_env, stable_env, art_data, all_joints_cfg):
        self._check(
            warp_obs.projected_gravity,
            stable_obs.projected_gravity,
            warp_env,
            stable_env,
            art_data,
            (NUM_ENVS, 3),
            asset_cfg=all_joints_cfg,
        )

    # -- Joint observations (non-identity subset, so the id gather is exercised) ----

    def test_joint_pos_subset(self, warp_env, stable_env, art_data, subset_cfg):
        shape = (NUM_ENVS, len(subset_cfg.joint_ids))
        self._check(
            warp_obs.joint_pos, stable_obs.joint_pos, warp_env, stable_env, art_data, shape, asset_cfg=subset_cfg
        )

    def test_joint_vel_subset(self, warp_env, stable_env, art_data, subset_cfg):
        shape = (NUM_ENVS, len(subset_cfg.joint_ids))
        self._check(
            warp_obs.joint_vel, stable_obs.joint_vel, warp_env, stable_env, art_data, shape, asset_cfg=subset_cfg
        )

    # -- Normalized joint position ----------------------------------------------

    def test_joint_pos_limit_normalized(self, warp_env, stable_env, art_data, all_joints_cfg):
        self._check(
            warp_obs.joint_pos_limit_normalized,
            stable_obs.joint_pos_limit_normalized,
            warp_env,
            stable_env,
            art_data,
            (NUM_ENVS, NUM_JOINTS),
            asset_cfg=all_joints_cfg,
        )

    # -- Action observation -----------------------------------------------------

    def test_last_action(self, warp_env, stable_env, art_data):
        # Stable last_action returns env.action_manager.action (torch tensor)
        self._check(
            warp_obs.last_action, stable_obs.last_action, warp_env, stable_env, art_data, (NUM_ENVS, NUM_ACTIONS)
        )


class TestObservationParityNewTerms:
    """Verify observation Warp kernels for newly migrated terms match stable torch implementations."""

    def test_generated_commands(self, warp_env_bodies, stable_env_bodies, cmd_tensor):
        expected = stable_obs.generated_commands(stable_env_bodies, command_name="vel")
        actual = run_warp_obs(warp_obs.generated_commands, warp_env_bodies, (NUM_ENVS, CMD_DIM), command_name="vel")
        assert_close(actual, expected)

        # Mutate the command tensor in-place: the cached zero-copy view must pick it up on replay.
        def mutate():
            cmd_tensor[:] = torch.randn_like(cmd_tensor)

        actual_cap = run_warp_captured_mutated(
            warp_obs.generated_commands, warp_env_bodies, mutate, shape=(NUM_ENVS, CMD_DIM), command_name="vel"
        )
        assert_close(actual_cap, stable_obs.generated_commands(stable_env_bodies, command_name="vel"))
