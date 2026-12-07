# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Focused reset and material tests for the shoelace task."""

from types import SimpleNamespace
from typing import ClassVar

import newton
import numpy as np
import pytest
import torch

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from isaaclab_tasks.contrib.shoelace.mdp.events import install_settled_default_state, reset_shoe_position
from isaaclab_tasks.contrib.shoelace.shoelace_env_cfg import ShoelaceEnvCfg
from isaaclab_tasks.contrib.shoelace.shoelace_physics import configure_shoelace_builder


@pytest.mark.parametrize("env_ids", [slice(1, 4, 2), torch.tensor([3, 1])])
def test_shoe_reset_accepts_slices_and_preserves_unselected_poses(env_ids: torch.Tensor | slice) -> None:
    """Apply the same translation to selected shoe and cable poses without expanding slices."""
    defaults = torch.zeros(4, 7)
    defaults[:, 6] = 1.0
    origins = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    shoe_pose = defaults.clone()
    cable_poses = [defaults[:, None].expand(-1, 3, -1).clone() for _ in range(2)]
    cable_poses[1][..., 1] = 0.5
    initial_cable_poses = [pose.clone() for pose in cable_poses]
    shoe = SimpleNamespace(
        data=SimpleNamespace(default_root_pose=SimpleNamespace(torch=defaults)),
        write_root_pose_to_sim_index=lambda *, root_pose, env_ids: shoe_pose.__setitem__(env_ids, root_pose),
    )
    cables = [
        SimpleNamespace(
            data=SimpleNamespace(default_segment_pose_w=SimpleNamespace(torch=pose.clone())),
            write_segment_pose_to_sim_index=lambda *, segment_pose, env_ids, buffer=pose: buffer.__setitem__(
                env_ids, segment_pose
            ),
        )
        for pose in cable_poses
    ]

    class Scene(dict):
        env_origins = origins

    env = SimpleNamespace(device="cpu", scene=Scene(shoe=shoe, shoelace_left=cables[0], shoelace_right=cables[1]))
    reset_shoe_position(env, env_ids, {"x": (0.1, 0.1), "y": (-0.2, -0.2)})
    expected_shoe = defaults.clone()
    offset = torch.tensor([0.1, -0.2, 0.0])
    expected_shoe[env_ids, :3] += origins[env_ids] + offset
    torch.testing.assert_close(shoe_pose, expected_shoe)
    for actual, expected in zip(cable_poses, initial_cable_poses, strict=True):
        expected[env_ids, :, :3] += offset
        torch.testing.assert_close(actual, expected)


@pytest.mark.kitless
@pytest.mark.parametrize("source_origin_on_stage", [False, True])
def test_settled_defaults_are_placed_at_each_environment_origin(source_origin_on_stage: bool) -> None:
    """Place settled cables at origin + local pose whether or not the stage carries the source environment's origin."""
    origins = torch.tensor([[0.75, -0.75, 0.0], [0.75, 0.75, 0.0], [-0.75, -0.75, 0.0]])
    local = np.array([(0.0, 0.0, 0.1), (0.01, 0.0, 0.1), (0.02, 0.0, 0.1)])
    scene_offset = (0.1, 0.2, 0.0)
    stage = Usd.Stage.CreateInMemory()
    source = UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    # Stage replication (under Kit) authors the origin on the environment prim; physics-only replication does not.
    if source_origin_on_stage:
        source.AddTranslateOp().Set(Gf.Vec3d(*origins[0].tolist()))
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/ShoelaceScene").AddTranslateOp().Set(Gf.Vec3d(*scene_offset))
    written = {}

    class Scene(dict):
        env_origins: ClassVar[torch.Tensor] = origins
        env_prim_paths: ClassVar[list[str]] = [f"/World/envs/env_{index}" for index in range(len(origins))]

    scene = Scene()
    for name, side in (("shoelace_left", "Left"), ("shoelace_right", "Right")):
        path = f"/World/envs/env_0/ShoelaceScene/Shoelace{side}/geometry/mesh"
        curve = UsdGeom.BasisCurves.Define(stage, path).GetPrim()
        curve.CreateAttribute("shoelace:settledPositions", Sdf.ValueTypeNames.Float3Array).Set(local.tolist())
        curve.CreateAttribute("shoelace:settledOrientations", Sdf.ValueTypeNames.Float4Array).Set(
            [(0.0, 0.0, 0.0, 1.0)] * len(local)
        )
        scene[name] = SimpleNamespace(
            num_segments=len(local),
            data=SimpleNamespace(
                default_segment_pose_w=SimpleNamespace(torch=torch.zeros(len(origins), len(local), 7)),
                default_segment_velocity_w=SimpleNamespace(torch=torch.ones(len(origins), len(local), 6)),
            ),
            write_segment_pose_to_sim_index=lambda *, segment_pose, name=name: written.__setitem__(name, segment_pose),
            write_segment_velocity_to_sim_index=lambda *, segment_velocity: None,
        )

    install_settled_default_state(SimpleNamespace(scene=scene, sim=SimpleNamespace(stage=stage)), None)
    expected = origins[:, None] + torch.tensor(local, dtype=torch.float32) + torch.tensor(scene_offset)
    for name in ("shoelace_left", "shoelace_right"):
        torch.testing.assert_close(written[name][..., :3], expected)
        torch.testing.assert_close(written[name][..., 3:], torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(3, 3, 4))
        assert not scene[name].data.default_segment_velocity_w.torch.any()


def test_cable_friction_uses_each_bound_usd_material() -> None:
    """Preserve distinct authored cable friction through model construction without external assets."""
    stage = Usd.Stage.CreateInMemory()
    builder = newton.ModelBuilder()
    builder.begin_world()
    cfg = ShoelaceEnvCfg()
    cfg.scene.clone_cfg.clone_template = "/Lab/Cells/Cell{}"
    expected = {}
    for side, friction in (("Left", 0.23), ("Right", 0.37)):
        path = f"/Lab/Cells/Cell0/ShoelaceScene/Shoelace{side}/geometry/mesh"
        curve = UsdGeom.BasisCurves.Define(stage, path).GetPrim()
        points = np.array([(0.0, 0.0, 0.0), (0.01, 0.0, 0.0), (0.02, 0.0, 0.0)])
        segment_length = np.linalg.norm(np.diff(points, axis=0), axis=1).mean()
        for name in ("referenceSegmentLength", "segmentLength"):
            curve.CreateAttribute(f"shoelace:{name}", Sdf.ValueTypeNames.Double).Set(segment_length)
        material = UsdShade.Material.Define(stage, f"{path}/ContactMaterial")
        UsdPhysics.MaterialAPI.Apply(material.GetPrim()).CreateDynamicFrictionAttr(friction)
        UsdShade.MaterialBindingAPI.Apply(curve).Bind(material, materialPurpose="physics")
        bodies, _ = builder.add_rod(rod=newton.Rod(points, radius=0.001), label=path)
        for body in bodies:
            expected.update({shape: friction for shape in builder.body_shapes[body]})
    builder.end_world()

    configure_shoelace_builder(builder, stage, 0, np.array([0.0, 0.0, 0.0, 1.0]), cfg)
    model = builder.finalize(device="cpu")
    for shape, friction in expected.items():
        assert model.shape_material_mu.numpy()[shape] == pytest.approx(friction)
