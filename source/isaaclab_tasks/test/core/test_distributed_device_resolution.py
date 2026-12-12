# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the device a launch runs on: the distributed rank's GPU and ``launch_simulation`` precedence.

No actual GPUs required: ``torch.cuda.device_count`` and the CUDA device-selection helper are mocked.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.physics import PhysicsCfg
from isaaclab.sim.simulation_cfg import SimulationCfg

_RANK_ENV_VARS = ("LOCAL_RANK", "JAX_LOCAL_RANK", "WORLD_SIZE", "RANK", "JAX_RANK")


def _set_rank_env(monkeypatch, env: dict[str, str]):
    """Replace the distributed launcher environment variables with *env*."""
    for name in _RANK_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize(
    "args, env, gpu_count, expected",
    [
        pytest.param(
            argparse.Namespace(distributed=True), {"LOCAL_RANK": "3", "WORLD_SIZE": "4"}, 4, "cuda:3", id="multi_gpu"
        ),
        # CUDA_VISIBLE_DEVICES leaves each rank one GPU, so rank 1 must not select cuda:1
        pytest.param(
            argparse.Namespace(distributed=True),
            {"LOCAL_RANK": "1", "WORLD_SIZE": "2"},
            1,
            "cuda:0",
            id="restricted_visible_devices",
        ),
        pytest.param(
            argparse.Namespace(distributed=True),
            {"LOCAL_RANK": "0", "JAX_LOCAL_RANK": "1", "WORLD_SIZE": "2"},
            2,
            "cuda:1",
            id="jax_local_rank_added",
        ),
        pytest.param({"distributed": True}, {"LOCAL_RANK": "2", "WORLD_SIZE": "4"}, 4, "cuda:2", id="dict_args"),
        pytest.param(argparse.Namespace(distributed=True), {}, 4, "cuda:0", id="missing_env_defaults_to_rank0"),
        # 2 nodes x 4 GPUs: the local rank is compared with the local GPU count, not WORLD_SIZE
        pytest.param(
            argparse.Namespace(distributed=True),
            {"LOCAL_RANK": "3", "WORLD_SIZE": "8", "RANK": "7"},
            4,
            "cuda:3",
            id="multi_node",
        ),
        pytest.param({"distributed": False}, {"LOCAL_RANK": "1"}, 2, None, id="not_distributed"),
        pytest.param({}, {"LOCAL_RANK": "1"}, 2, None, id="no_distributed_key"),
    ],
)
def test_launch_selects_distributed_device(monkeypatch, args, env, gpu_count, expected):
    """A distributed run selects this rank's GPU in the launcher args and CUDA; other runs are left alone."""
    _set_rank_env(monkeypatch, env)
    args_dict = vars(args) if isinstance(args, argparse.Namespace) else args

    with (
        patch("torch.cuda.device_count", return_value=gpu_count),
        patch.object(sim_launcher, "set_cuda_device") as set_cuda_device,
    ):
        with sim_launcher.launch_simulation(PhysicsCfg(), args):
            pass

    if expected is None:
        assert "device" not in args_dict
        set_cuda_device.assert_not_called()
    else:
        # the Kit launcher reads the resolved device from the launcher args
        assert args_dict["device"] == expected
        set_cuda_device.assert_called_once_with(expected)


@pytest.mark.parametrize(
    "cfg_device, args, env, expected",
    [
        # every distributed rank runs on its own GPU, overriding the config
        *(
            pytest.param(
                "cpu",
                argparse.Namespace(distributed=True),
                {"LOCAL_RANK": str(rank), "WORLD_SIZE": "2"},
                f"cuda:{rank}",
                id=f"distributed_rank{rank}",
            )
            for rank in (0, 1)
        ),
        pytest.param("cuda:0", argparse.Namespace(device="cuda:1"), {}, "cuda:1", id="cuda1"),
        # a bare ``cuda`` is pinned to the physics GPU index
        pytest.param("cuda:1", argparse.Namespace(device="cuda"), {}, "cuda:0", id="cuda"),
        pytest.param("cuda:0", argparse.Namespace(device="cpu"), {}, "cpu", id="cpu"),
    ],
)
def test_launch_simulation_device(monkeypatch, cfg_device, args, env, expected):
    """The run's device is written to the config and the args, and the rank's GPU is selected in CUDA."""
    _set_rank_env(monkeypatch, env)
    env_cfg = SimpleNamespace(sim=SimulationCfg(device=cfg_device, physics=PhysicsCfg()))

    with (
        patch("torch.cuda.device_count", return_value=2),
        patch.object(sim_launcher, "set_cuda_device") as set_cuda_device,
    ):
        with sim_launcher.launch_simulation(env_cfg, args):
            assert env_cfg.sim.device == expected
            assert args.device == expected

    if getattr(args, "distributed", False):
        set_cuda_device.assert_called_once_with(expected)
    else:
        set_cuda_device.assert_not_called()
