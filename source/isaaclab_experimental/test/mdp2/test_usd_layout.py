# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for USD layouts as MDP2 task parts."""

import importlib.util

import numpy as np
import pytest
import torch
from isaaclab_experimental.mdp2 import mdp, usd_layout
from isaaclab_experimental.mdp2.config import scene_entities

from pxr import Gf, Usd, UsdGeom, UsdPhysics

MASS = "/Layout/DomainRandomization/Operators/prop_mass/Distribution"


def author_layout(path, contract: bool) -> str:
    """Write a table with its top at z = 0 and two 5 cm props on it, one nested; optionally a contract that places,
    settles and checks them, and draws their masses."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Layout").GetPrim())
    table = UsdGeom.Cube.Define(stage, "/Layout/Table")
    table.AddTranslateOp().Set(Gf.Vec3d(0.6, 0.0, -0.025))
    table.AddScaleOp().Set(Gf.Vec3f(0.4, 0.5, 0.025))
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    UsdGeom.Xform.Define(stage, "/Layout/Shelf").AddTranslateOp().Set(Gf.Vec3d(0.0, 0.1, 0.0))
    props = ["/Layout/Shelf/Box", "/Layout/Target"]
    for prop_path, x in zip(props, (0.75, 0.55)):
        prop = UsdGeom.Cube.Define(stage, prop_path)
        prop.CreateSizeAttr(0.05)
        prop.AddTranslateOp().Set(Gf.Vec3d(x, -0.1, 0.025))
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI, UsdPhysics.MassAPI):
            api.Apply(prop.GetPrim())
    if contract:
        from usd_randomizer import contract as rc

        w = rc.author(stage)
        bounds = {"minimum": [-0.15, -0.1, -180], "maximum": [0.15, 0.1, 180]}
        pose = w.inline("uniform", component_names=["x", "y", "yaw"], values_per="target", **bounds)
        w.operators.placement("place_props", "/Layout/Table", distribution=pose, targets=props)
        w.operators.settle("settle", targets=props, reset_step=1, time=0.5)
        w.conditions.stable("props_stay", targets=props, reset_step=1, time=0.5)
        mass = w.inline("uniform", minimum=0.05, maximum=0.5, values_per="target")
        w.operators.attribute("prop_mass", mass, "physics:mass", targets=props)
    stage.Save()
    return str(path)


def test_layout_without_contract_resets_to_authored_poses(tmp_path):
    usd_path = author_layout(tmp_path / "layout.usda", contract=False)
    entities = scene_entities(usd_layout.usd_layout(usd_path))
    assert list(entities) == ["layout_file", "Shelf_Box", "Target"]
    assert entities["Shelf_Box"].prim_path == "{ENV_REGEX_NS}/Layout/Shelf/Box"
    expected = [[[0.75, 0.0, 0.025, 0, 0, 0, 1], [0.55, -0.1, 0.025, 0, 0, 0, 1]]]
    np.testing.assert_allclose(usd_layout.SolvedLayouts(usd_path).poses(), expected, atol=1e-6)

    stage = Usd.Stage.Open(usd_path)
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/Layout/Shelf_Box").GetPrim())
    stage.Save()
    with pytest.raises(ValueError, match="both name the entity 'Shelf_Box'"):
        usd_layout.usd_layout(usd_path)


def test_layouts_are_cached_until_the_contract_changes(tmp_path, monkeypatch):
    pytest.importorskip("usd_randomizer")
    usd_path = author_layout(tmp_path / "layout.usda", contract=True)
    solves = []

    def solve(*args):
        solves.append(args)
        return np.full((3, 2, 7), len(solves)), {}

    monkeypatch.setattr(usd_layout, "_solve", solve)
    source = usd_layout.SolvedLayouts(usd_path, num_layouts=3, cache_dir=str(tmp_path))
    assert source.poses()[0, 0, 0] == source.poses()[0, 0, 0] == 1

    stage = Usd.Stage.Open(usd_path)
    stage.GetPrimAtPath(MASS).GetAttribute("randomization:maximum").Set(0.4)
    stage.Save()
    assert source.poses()[0, 0, 0] == 2


@pytest.mark.skipif(
    importlib.util.find_spec("usd_randomizer") is None or not torch.cuda.is_available(),
    reason="Needs usd-randomizer and a GPU",
)
def test_worlds_start_from_solved_layouts_with_contract_masses(tmp_path):
    from isaaclab_experimental.envs import MDP2Env, MDP2EnvCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    from usd_randomizer import contract as rc

    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg

    usd_path = author_layout(tmp_path / "layout.usda", contract=True)
    source = usd_layout.SolvedLayouts(usd_path, num_layouts=2, cache_dir=str(tmp_path))
    cfg = MDP2EnvCfg(
        sim=SimulationCfg(dt=1 / 120, device="cuda:0", physics=NewtonCfg(solver_cfg=MJWarpSolverCfg())),
        scene=InteractiveSceneCfg(num_envs=2, env_spacing=2.0),
        task=usd_layout.usd_layout(usd_path, num_layouts=2, cache_dir=str(tmp_path)),
        decimation=2,
    )
    env = MDP2Env(cfg)
    try:
        env.reset()
        rows = mdp.get_reset_states(env.state, "events.layout").started_from.cpu()
        stage = Usd.Stage.Open(usd_path)
        (contract,) = rc.read(stage, context=rc.Context("/Layout"))
        draws = rc.Sampler(contract, stage, context=rc.Context("/Layout"), envs=2).draw(rc.Request(seed=0))
        bodies = {"Shelf_Box": "Shelf/Box", "Target": "Target"}
        start = {}
        for k, (name, identity) in enumerate(bodies.items()):
            body = env.scene[name]
            masses = torch.tensor([draws.value(MASS, identity, world) for world in range(2)])
            torch.testing.assert_close(body.data.body_mass.torch[:, 0].cpu(), masses, check_dtype=False)
            start[name] = body.data.root_link_pose_w.torch.cpu().clone()
            start[name][:, :3] -= env.scene.env_origins.cpu()
            torch.testing.assert_close(start[name], torch.from_numpy(source.poses()[rows, k]), atol=1e-5, rtol=0)
        for _ in range(10):
            env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        for name, pose in start.items():  # Resting upright on the table top, and staying there
            assert torch.allclose(pose[:, 2], torch.tensor(0.025), atol=3e-3) and (pose[:, 3:5].abs() < 0.02).all()
            moved = env.scene[name].data.root_link_pose_w.torch.cpu()[:, :3] - env.scene.env_origins.cpu() - pose[:, :3]
            assert (moved.norm(dim=-1) < 5e-3).all()
    finally:
        env.close()
