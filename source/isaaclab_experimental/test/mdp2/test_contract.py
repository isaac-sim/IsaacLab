# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run a scene's randomization contract in MDP2: banked layouts at resets, and keyed draws of masses at startup."""

import shutil

import gymnasium as gym
import numpy as np
import pytest
import torch

rc = pytest.importorskip("usd_randomizer.contract")

from isaaclab_experimental.envs import mdp2_verify  # noqa: E402
from isaaclab_experimental.mdp2 import mdp  # noqa: E402
from isaaclab_experimental.mdp2.contract import contract_task  # noqa: E402
from isaaclab_tasks_experimental.mdp2.contract_tabletop.tabletop_env_cfg import SCENE_USD  # noqa: E402

from pxr import Usd, Vt  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

TASK = "Isaac-Contract-Tabletop-Franka-MDP2"
BANK = np.load(SCENE_USD.replace(".usda", ".bank/bank.npz"))


@pytest.mark.kitless
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")
def test_worlds_take_bank_rows_and_contract_draws(monkeypatch):
    """Each world starts on the bank row its reset states drew, takes the contract's draws of the masses for its
    environment, and the captured steps match the uncaptured ones. The props' contacts are not always reproducible
    run to run on Newton, as the Kuka lift's are not, so the capture check compares the MDP alone."""
    monkeypatch.setattr(mdp2_verify, "_with_reproducible_physics", lambda cfg: False)
    env_cfg, _ = resolve_task_config(TASK, None, overrides=["physics=newton_mjwarp"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    env_cfg.verify_capture = 20
    env = gym.make(TASK, cfg=env_cfg)
    try:
        unwrapped = env.unwrapped
        env.reset(seed=0)
        scene = unwrapped.scene

        stage = Usd.Stage.Open(SCENE_USD)
        (contract,) = rc.read(stage)
        sampler = rc.Sampler(contract, stage, envs=4)
        draws = sampler.draw(rc.Request(seed=0))
        distribution = contract.node(f"{contract.root}/Operators/prop_mass").first("distribution")
        rows = mdp.get_reset_states(unwrapped.state, "events.contract_layout").started_from.cpu()
        assert ((rows >= 0) & (rows < len(BANK["poses"]))).all()
        for k, name in enumerate(BANK["prims"]):
            body = scene[str(name)]
            expected = [draws.value(distribution, sampler.identity(f"/Scene/{name}"), env) for env in range(4)]
            torch.testing.assert_close(body.data.body_mass.torch[:, 0].cpu(), torch.tensor(expected), check_dtype=False)
            pose = body.data.root_link_pose_w.torch.cpu().clone()
            pose[:, :3] -= scene.env_origins.cpu()
            torch.testing.assert_close(pose, torch.from_numpy(BANK["poses"][rows, k]), atol=1e-5, rtol=0.0)
    finally:
        env.close()


def test_bank_of_another_contract_is_rejected(tmp_path):
    """A bank solved before the contract's layout changed is refused rather than replayed."""
    scene = tmp_path / "tabletop.usda"
    shutil.copy(SCENE_USD, scene)
    shutil.copytree(SCENE_USD.replace(".usda", ".bank"), tmp_path / "tabletop.bank")
    contract_task(str(scene))  # The copied bank matches the copied contract.

    stage = Usd.Stage.Open(str(scene))
    pose = stage.GetPrimAtPath("/Scene/DomainRandomization/Distributions/prop_pose")
    pose.GetAttribute("randomization:maximum").Set(Vt.DoubleArray([0.1, 0.3, 180.0]))
    stage.Save()
    with pytest.raises(ValueError, match="another version of the contract"):
        contract_task(str(scene))
