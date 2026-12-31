# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch
from torch.utils._pytree import tree_map

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.test.env_cfgs import make_empty_manager_based_env_cfg
from isaaclab.test.integration_scene_cfgs import ArticulationRigidObjectSceneCfg
from isaaclab.test.utils import DeviceScope, test_devices

pytest.importorskip("ovphysx")
from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.ov]


def assert_initial_state(env: ManagerBasedEnv, env_id: int, state: dict):
    recorded = env.recorder_manager.get_episode(env_id).get_initial_state()
    # The recorder stores tensor fields, so empty asset groups are absent.
    assets = {key: group for key, group in state.items() if group}
    expected = tree_map(lambda value: value[env_id : env_id + 1], assets)
    torch.testing.assert_close(recorded, expected, atol=0.01, rtol=0.0)


# Two environments, so that resetting the last one is a partial reset; recorder bookkeeping is device independent.
@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_action_state_recorder_terms(device, tmp_path):
    """Check action state recorder terms."""
    num_envs = 2
    sim_utils.create_new_stage()

    # create a core-only environment with articulation and rigid-object state
    env_cfg = make_empty_manager_based_env_cfg(device=device, num_envs=num_envs)
    env_cfg.sim.physics = OvPhysxCfg()
    env_cfg.scene = ArticulationRigidObjectSceneCfg(num_envs=num_envs, env_spacing=2.5)
    # set recorder configurations for this test
    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = str(tmp_path)

    # create environment
    env = ManagerBasedEnv(cfg=env_cfg)

    # reset all environment instances to trigger post-reset recorder callbacks
    env.reset()
    initial_state = env.scene.get_state(is_relative=True)
    for env_id in range(num_envs):
        assert_initial_state(env, env_id, initial_state)

    # move the object in the first environment only, so its state differs from its recorded initial state
    # and from the state of the environment that is reset next
    rigid_object = env.scene["object"]
    root_pose = rigid_object.data.root_pose_w.torch.clone()
    root_pose[0, 2] += 0.5
    rigid_object.write_root_pose_to_sim_index(root_pose=root_pose)
    env.sim.step(visualize=False)
    env.scene.update(dt=env.physics_dt)
    moved_state = env.scene.get_state(is_relative=True)
    recorded = env.recorder_manager.get_episode(0).get_initial_state()
    recorded_pose = recorded["rigid_object"]["object"]["root_pose"]
    assert abs(moved_state["rigid_object"]["object"]["root_pose"][0, 2] - recorded_pose[0, 2]) > 0.01

    # reset only one environment that is not the first one: only it records a new initial state
    env.reset(env_ids=torch.tensor([num_envs - 1], device=env.device))
    current_state = env.scene.get_state(is_relative=True)
    assert_initial_state(env, num_envs - 1, current_state)
    assert_initial_state(env, 0, initial_state)

    # close the environment
    env.close()
