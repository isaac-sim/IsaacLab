# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD layouts in MDP2: a file's rigid bodies as entities, reset to layouts that its contract's solver solves."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from isaaclab_experimental.mdp2 import mdp, usd_layout
from isaaclab_experimental.mdp2.config import scene_entities

from pxr import Gf, Usd, UsdGeom, UsdPhysics

PROPS = {"Target": 0.55, "Shelf/Box": 0.75}  # Prop, by its path below the default prim, and its x [m]


def author_layout(path: Path, contract: bool) -> str:
    """Write a static table whose top is at z = 0 and two 5 cm rigid props on it, one inside an Xform; with
    ``contract``, a contract that places them on the table, settles them, checks that they stay put, and draws their
    masses."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Layout").GetPrim())
    table = UsdGeom.Cube.Define(stage, "/Layout/Table")
    table.CreateSizeAttr(1.0)
    table.AddTranslateOp().Set(Gf.Vec3d(0.6, 0.0, -0.025))
    table.AddScaleOp().Set(Gf.Vec3f(0.8, 1.0, 0.05))
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    UsdGeom.Xform.Define(stage, "/Layout/Shelf").AddTranslateOp().Set(Gf.Vec3d(0.0, 0.1, 0.0))
    props = []
    for name, x in PROPS.items():
        prop = UsdGeom.Cube.Define(stage, f"/Layout/{name}")
        prop.CreateSizeAttr(0.05)
        prop.AddTranslateOp().Set(Gf.Vec3d(x, -0.1, 0.025))
        prop.AddOrientOp().Set(Gf.Quatf(1.0))
        UsdPhysics.RigidBodyAPI.Apply(prop.GetPrim())
        UsdPhysics.CollisionAPI.Apply(prop.GetPrim())
        UsdPhysics.MassAPI.Apply(prop.GetPrim()).CreateMassAttr(0.2)
        props.append(f"/Layout/{name}")
    if contract:
        from usd_randomizer import contract as rc

        w = rc.author(stage)
        pose = w.inline(
            "uniform",
            component_names=["x", "y", "yaw"],
            minimum=[-0.15, -0.1, -180],
            maximum=[0.15, 0.1, 180],
            values_per="target",
        )
        w.operators.placement("place_props", "/Layout/Table", distribution=pose, targets=props)
        w.operators.settle("settle", targets=props, reset_step=1, time=0.5)
        w.conditions.stable("props_stay", targets=props, reset_step=1, time=0.5)
        w.operators.attribute(
            "prop_mass",
            w.inline("uniform", minimum=0.05, maximum=0.5, values_per="target"),
            "physics:mass",
            targets=props,
        )
    stage.Save()
    return str(path)


def test_layout_brings_its_rigid_bodies(tmp_path):
    """A layout brings the file and an entity per rigid body, named by its path, which reset to their authored poses
    when the file has no contract."""
    usd_path = author_layout(tmp_path / "layout.usda", contract=False)
    task = usd_layout.usd_layout(usd_path)

    entities = scene_entities(task)
    assert list(entities) == ["layout_file", "Shelf_Box", "Target"]  # In the stage's order
    assert entities["Shelf_Box"].prim_path == "{ENV_REGEX_NS}/Layout/Shelf/Box"
    assert set(task.events["layout"].outputs) == {
        f"{name}_{field}" for name in ("Target", "Shelf_Box") for field in ("pose", "velocity")
    }

    poses = usd_layout.SolvedLayouts(usd_path).poses()
    expected = [[0.75, 0.0, 0.025, 0.0, 0.0, 0.0, 1.0], [0.55, -0.1, 0.025, 0.0, 0.0, 0.0, 1.0]]
    np.testing.assert_allclose(poses, [expected], atol=1e-6)


def test_layout_is_solved_again_when_its_contract_changes(tmp_path, monkeypatch):
    """Solved layouts are cached by the contract: a second environment reuses them, and an edited contract solves
    again."""
    pytest.importorskip("usd_randomizer.contract")
    usd_path = author_layout(tmp_path / "layout.usda", contract=True)
    solves = []

    def solve(usd_path, num_layouts, seed, attempts):
        solves.append(num_layouts)
        poses = np.full((num_layouts, len(PROPS), 7), float(len(solves)), dtype=np.float32)
        return poses, np.arange(num_layouts), {}

    monkeypatch.setattr(usd_layout, "_solve", solve)
    source = usd_layout.SolvedLayouts(usd_path, num_layouts=3, cache_dir=str(tmp_path / "cache"))
    assert source.poses().shape == (3, 2, 7) and source.poses()[0, 0, 0] == 1.0
    assert len(solves) == 1

    stage = Usd.Stage.Open(usd_path)
    stage.GetPrimAtPath("/Layout/DomainRandomization/Operators/place_props/Distribution").GetAttribute(
        "randomization:maximum"
    ).Set([0.1, 0.1, 180.0])
    stage.Save()
    assert source.poses()[0, 0, 0] == 2.0


@pytest.mark.skipif(
    importlib.util.find_spec("usd_randomizer") is None or not torch.cuda.is_available(),
    reason="Needs usd-randomizer with its solver, and a GPU for Newton",
)
def test_worlds_start_from_solved_layouts_with_contract_draws(tmp_path):
    """Each world's bodies start at the solved layout that its reset drew, plus its origin, and each body's mass is
    the contract's draw for the world's environment."""
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2Env, MDP2EnvCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    from usd_randomizer import contract as rc

    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg

    usd_path = author_layout(tmp_path / "layout.usda", contract=True)
    task = usd_layout.usd_layout(usd_path, num_layouts=4, cache_dir=str(tmp_path / "cache"))
    cfg = MDP2EnvCfg(
        sim=SimulationCfg(dt=1 / 120, device="cuda:0", physics=NewtonCfg(solver_cfg=MJWarpSolverCfg())),
        scene=InteractiveSceneCfg(num_envs=4, env_spacing=2.0),
        task=mdp2.compose(task),
        decimation=2,
        seed=0,
    )
    env = MDP2Env(cfg)
    try:
        env.reset()
        poses = torch.from_numpy(
            usd_layout.SolvedLayouts(usd_path, num_layouts=4, cache_dir=str(tmp_path / "cache")).poses()
        )
        rows = mdp.get_reset_states(env.state, "events.layout").started_from.cpu()

        stage = Usd.Stage.Open(usd_path)
        (contract,) = rc.read(stage, context=rc.Context("/Layout"))
        sampler = rc.Sampler(contract, stage, context=rc.Context("/Layout"), envs=4)
        draws = sampler.draw(rc.Request(seed=0))
        distribution = "/Layout/DomainRandomization/Operators/prop_mass/Distribution"
        for k, name in enumerate(sorted(PROPS)):  # Shelf/Box, then Target, in the stage's order
            body = env.scene[name.replace("/", "_")]
            masses = [draws.value(distribution, name, world) for world in range(4)]
            torch.testing.assert_close(body.data.body_mass.torch[:, 0].cpu(), torch.tensor(masses), check_dtype=False)
            pose = body.data.root_link_pose_w.torch.cpu().clone()
            pose[:, :3] -= env.scene.env_origins.cpu()
            torch.testing.assert_close(pose, poses[rows, k], atol=1e-5, rtol=0.0)

        # Independently of the solver: the props rest upright on the table top, at z = 0, and stay put.
        start = {name: env.scene[name].data.root_link_pose_w.torch.clone() for name in ("Shelf_Box", "Target")}
        for _ in range(30):
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)
        for name, pose in start.items():
            assert torch.allclose(pose[:, 2], torch.full_like(pose[:, 2], 0.025), atol=3e-3), name
            assert (pose[:, 3:5].abs() < 0.02).all(), f"{name} is tilted"
            moved = env.scene[name].data.root_link_pose_w.torch[:, :3] - pose[:, :3]
            assert (moved.norm(dim=-1) < 5e-3).all(), f"{name} moved after its reset"
    finally:
        env.close()
