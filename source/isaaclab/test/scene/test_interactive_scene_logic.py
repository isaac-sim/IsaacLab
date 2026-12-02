# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kit-less tests of InteractiveScene state and asset-config bookkeeping, driven without a simulation."""

from types import SimpleNamespace

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.cloner import CloneCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensorCfg


def test_relative_deformable_state():
    env_origins = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    nodal_position = torch.arange(60, dtype=torch.float32).reshape(4, 5, 3)
    nodal_velocity = torch.zeros_like(nodal_position)
    written_state = {}
    deformable = SimpleNamespace(
        data=SimpleNamespace(
            nodal_pos_w=SimpleNamespace(torch=nodal_position),
            nodal_vel_w=SimpleNamespace(torch=nodal_velocity),
        ),
        write_nodal_pos_to_sim=lambda value, env_ids: written_state.update(position=value, env_ids=env_ids),
        write_nodal_velocity_to_sim=lambda value, env_ids: written_state.update(velocity=value),
    )
    scene = SimpleNamespace(
        device="cpu",
        env_origins=env_origins,
        _articulations={},
        _cable_objects={},
        _deformable_objects={"object": deformable},
        _rigid_objects={},
        _surface_grippers={},
        _rigid_object_collections={},
        write_data_to_sim=lambda: None,
    )

    state = InteractiveScene.get_state(scene, is_relative=True)

    torch.testing.assert_close(
        state["deformable_object"]["object"]["nodal_position"], nodal_position - env_origins[:, None, :]
    )

    env_ids = torch.tensor([3, 1])
    reset_nodal_position = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3)
    reset_nodal_velocity = torch.ones_like(reset_nodal_position)
    reset_state = {
        "deformable_object": {
            "object": {
                "nodal_position": reset_nodal_position,
                "nodal_velocity": reset_nodal_velocity,
            },
        }
    }

    InteractiveScene.reset_to(scene, reset_state, env_ids=env_ids, is_relative=True)

    torch.testing.assert_close(written_state["position"], reset_nodal_position + env_origins[env_ids, None, :])
    torch.testing.assert_close(written_state["velocity"], reset_nodal_velocity)
    torch.testing.assert_close(written_state["env_ids"], env_ids)


def test_collect_asset_cfgs_preserves_declarations_and_resolves_namespaces():
    """Collections, shared assets, and non-spawning sensors feed one plan without parallel manifests."""
    scene = object.__new__(InteractiveScene)
    cube_cfg = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Cube", spawn=sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1)))
    variants = [sim_utils.ConeCfg(radius=0.1, height=0.2), sim_utils.SphereCfg(radius=0.1)]
    shape_cfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Shape", spawn=sim_utils.MultiAssetSpawnerCfg(assets_cfg=variants)
    )
    scene.cfg = SimpleNamespace(
        num_envs=2,
        objects=RigidObjectCollectionCfg(rigid_objects={"cube": cube_cfg, "shape": shape_cfg}),
        ground=AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg()),
        sensor=ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Cube"),
    )
    scene.cloner_cfg = CloneCfg()
    scene._env_fmt = scene.cloner_cfg.clone_template

    cfgs, world_prototypes, weights = scene._collect_asset_cfgs()
    sensor = scene.cfg.sensor
    cube_cfg, shape_cfg = scene.cfg.objects.rigid_objects.values()
    markers = (sensor.visualizer_cfg, sensor.normal_force_visualizer_cfg, sensor.friction_force_visualizer_cfg)
    assert cfgs == [cube_cfg, shape_cfg, scene.cfg.ground, *markers, sensor]
    assert cube_cfg.prim_path == "/World/envs/env_[^/]+/Cube"
    assert shape_cfg.prim_path == "/World/envs/env_[^/]+/Shape"
    assert world_prototypes is weights is None

    scene.cloner_cfg.clone_combinations = [cloner.InclusionSet(assets=["objects"])]
    _, world_prototypes, weights = scene._collect_asset_cfgs()
    assert world_prototypes == ((0, 1), (0, 2))
    np.testing.assert_array_equal(weights, [0.5, 0.5])
