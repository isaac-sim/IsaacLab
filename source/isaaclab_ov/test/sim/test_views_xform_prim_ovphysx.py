# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real-backend tests for the OVPhysX FrameView.

Run via ``./scripts/run_ovphysx.sh -m pytest`` (kitless, no the Kit launcher).
"""

from __future__ import annotations

import numpy as np
import pytest

# The OVPhysX runtime wheel is optional. Skip gracefully when it is not installed;
# CI jobs that need OVPhysX coverage install it explicitly.
pytest.importorskip("ovphysx.types", reason="ovphysx wheel not installed")

from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab import cloner  # noqa: E402
from isaaclab.assets import AssetBaseCfg
from isaaclab.sim import SimulationCfg, build_simulation_context  # noqa: E402
from isaaclab.sim.views import FrameView  # noqa: E402

pytestmark = pytest.mark.ov

OVPHYSX_SIM_CFG = SimulationCfg(physics=OvPhysxCfg())


def test_view_raises_before_physics_ready():
    """A view constructed before PHYSICS_READY raises a clear error on pose-method calls."""
    device = "cpu"
    OVPHYSX_SIM_CFG.device = device
    with build_simulation_context(device=device, sim_cfg=OVPHYSX_SIM_CFG, add_ground_plane=False):
        stage = sim_utils.get_current_stage()
        prim = stage.DefinePrim("/World/marker_pre", "Xform")
        sim_utils.standardize_xform_ops(prim)
        view = FrameView("/World/marker_pre", device=device)
        # Nothing has played the simulation yet, so the view must still be uninitialized.
        assert not hasattr(view, "_site_body")
        with pytest.raises(RuntimeError, match="used before initialization"):
            view.get_world_poses()
        assert view.world_pose_version is None


def test_frame_pose_version_changes_with_each_pose_write():
    """The poses of frames without a rigid body change only through the view's writes, so each write is a new
    version and a read is not."""
    device = "cpu"
    OVPHYSX_SIM_CFG.device = device
    with build_simulation_context(device=device, sim_cfg=OVPHYSX_SIM_CFG, add_ground_plane=False) as sim:
        stage = sim_utils.get_current_stage()
        prim = stage.DefinePrim("/World/marker", "Xform")
        sim_utils.standardize_xform_ops(prim)
        sim.reset()
        view = FrameView("/World/marker", device=device)
        for read, writer in (
            (view.get_world_poses, view.xform_world_space_writer),
            (view.get_local_poses, view.xform_local_space_writer),
        ):
            version = view.world_pose_version
            positions, orientations = read()
            assert version is not None and view.world_pose_version == version
            with writer() as write:
                write.set_poses(positions.warp, orientations.warp)
            assert view.world_pose_version != version
        view.close()


@pytest.mark.parametrize(
    "repeated, source_name, expression",
    [
        (False, "WorldCamera", "WorldCamera"),
        (True, "WorldCamera", "WorldCamera"),
        (True, "Geometry/link/WorldCamera", "(Geometry/.*/)?WorldCamera"),
    ],
)
def test_world_attached_source_prim_expands_from_clone_plan(repeated, source_name, expression):
    """Nested frames resolve variants, repeated names, and regex sources without cloned USD."""
    from isaaclab_ov.sim.views import OvPhysxFrameView

    device = "cpu"
    OVPHYSX_SIM_CFG.device = device
    with build_simulation_context(
        device=device, sim_cfg=OVPHYSX_SIM_CFG, auto_add_lighting=False, add_ground_plane=False
    ) as sim:
        sim._app_control_on_stop_handle = None
        scene = InteractiveScene(InteractiveSceneCfg(num_envs=12, env_spacing=2.0), sim)
        target_env_ids = tuple(range(scene.num_envs))
        path = f"/World/envs/env_[^/]+/{expression}"
        positions = np.zeros((scene.num_envs, 3), dtype=np.float32)
        positions[:, 0] = np.arange(scene.num_envs) * 3 + 2
        assets = (
            AssetBaseCfg(prim_path=path),
            AssetBaseCfg(prim_path=path),
            AssetBaseCfg(prim_path=path + "/Frame", spawn=sim_utils.SpawnerCfg()),
        )
        worlds = ((0, 0), (1, 1)) if repeated else ((0,), (1,))
        plan = cloner.make_clone_plan(assets, worlds, scene.num_envs, weights=(10, 2), positions=positions)
        sim.set_clone_plan(plan)
        stage = sim_utils.get_current_stage()
        for env_id, offset in ((0, 0.25), (10, 0.5)):
            root = stage.DefinePrim(f"/World/envs/env_{env_id}", "Xform")
            sim_utils.standardize_xform_ops(root, translation=tuple(map(float, positions[env_id])))
            stage.DefinePrim(f"/World/envs/env_{env_id}/{source_name}", "Xform")
            prim = stage.DefinePrim(f"/World/envs/env_{env_id}/{source_name}/Frame", "Xform")
            sim_utils.standardize_xform_ops(prim, translation=(offset, -0.5, 1.0))
        sim.reset()

        name = f"{expression}{'_1' if repeated else ''}/Frame"
        destination_name = f"{source_name}{'_1' if repeated else ''}/Frame"
        view = FrameView(f"/World/envs/env_[^/]+/{name}", device=device)
        if not repeated:
            # the environment roots do not depend on the nested asset's repetition
            roots = FrameView("/World/envs/env_[^/]+", device=device)
            assert roots.count == scene.num_envs
            torch.testing.assert_close(roots.get_world_poses()[0].torch, scene.env_origins)

        assert isinstance(view, OvPhysxFrameView)
        assert not stage.GetPrimAtPath(f"/World/envs/env_{target_env_ids[1]}").IsValid()
        assert not stage.GetPrimAtPath(f"/World/envs/env_{target_env_ids[1]}/{source_name}").IsValid()
        assert view.count == scene.num_envs
        assert len(view.prims) == scene.num_envs
        assert {prim.GetPath().pathString for prim in view.prims} == {
            f"/World/envs/env_{index}/{source_name}/Frame" for index in (0, 10)
        }
        assert view.prim_paths == [f"/World/envs/env_{i}/{destination_name}" for i in target_env_ids]
        positions, _ = view.get_world_poses()
        expected_positions = scene.env_origins + torch.tensor([0.25, -0.5, 1.0], device=device)
        expected_positions[10:, 0] += 0.25
        for world_expr, indices in (("11", [11]), ("[19]", [1, 9]), ("1[01]", [10, 11])):
            selected = FrameView(f"/World/envs/env_{world_expr}/{name}", device=device)
            assert selected.count == len(indices)
            assert selected.prim_paths == [f"/World/envs/env_{index}/{destination_name}" for index in indices]
            torch.testing.assert_close(selected.get_world_poses()[0].torch, expected_positions[indices])
            selected.close()
    torch.testing.assert_close(positions.torch, expected_positions)


# ==================================================================
# Shared FrameView contract suite
# ==================================================================

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "isaaclab" / "test" / "sim"))

import torch  # noqa: E402
from frame_view_contract_utils import *  # noqa: F401, F403, E402 -- import all contract tests
from frame_view_contract_utils import CHILD_OFFSET, ViewBundle  # noqa: E402

from pxr import Gf  # noqa: E402

from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402


@configclass
class _OvPhysxFrameViewSceneCfg(InteractiveSceneCfg):
    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
    )


def test_body_frame_reads_native_pose():
    """Body views follow native writes; only the asset API may move the physics body."""
    with build_simulation_context(device="cpu", sim_cfg=OVPHYSX_SIM_CFG) as sim:
        cfg = _OvPhysxFrameViewSceneCfg(num_envs=2, env_spacing=2.0)
        cfg.clone_cfg.clone_template = "/Lab/Cells/Cell{}"
        cfg.cube.prim_path = "{ENV_REGEX_NS}"
        scene = InteractiveScene(cfg, sim)
        sim.reset()
        view = FrameView(scene.env_regex_ns, device="cpu")
        pose = scene["cube"].data.root_link_pose_w.torch.clone()
        torch.testing.assert_close(view.get_world_transforms().torch, pose)
        torch.testing.assert_close(view.get_world_poses()[0].torch, pose[:, :3])
        # Physics moves the bodies without a write through the view.
        assert view.world_pose_version is None
        pose[:, 0] += 0.75
        scene["cube"].write_root_pose_to_sim_index(root_pose=pose)
        torch.testing.assert_close(view.get_world_poses()[0].torch, pose[:, :3])
        torch.testing.assert_close(view.get_world_transforms().torch, pose)
        # Both bodies have the same untransformed parent /Lab/Cells.
        torch.testing.assert_close(view.get_local_poses()[0].torch, pose[:, :3])
        for writer in (view.xform_world_space_writer, view.xform_local_space_writer):
            with pytest.raises(ValueError, match="asset API"):
                writer()
        view.close()


@pytest.fixture
def view_factory():
    """CameraMount frames follow parent poses written through the real asset API."""
    from isaaclab_ov.sim.views import OvPhysxFrameView  # noqa: PLC0415

    contexts: list = []

    def _build(num_envs: int, device: str) -> ViewBundle:
        OVPHYSX_SIM_CFG.device = device
        ctx = build_simulation_context(device=device, sim_cfg=OVPHYSX_SIM_CFG, add_ground_plane=True)
        sim = ctx.__enter__()
        sim._app_control_on_stop_handle = None
        contexts.append(ctx)

        scene = InteractiveScene(_OvPhysxFrameViewSceneCfg(num_envs=num_envs, env_spacing=2.0), sim)

        stage = sim_utils.get_current_stage()
        for i in range(num_envs):
            prim = stage.DefinePrim(f"/World/envs/env_{i}/Cube/CameraMount", "Xform")
            sim_utils.standardize_xform_ops(prim)
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*CHILD_OFFSET))
            prim.GetAttribute("xformOp:orient").Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))

        sim.reset()
        view = OvPhysxFrameView("/World/envs/env_[^/]+/Cube/CameraMount", device=device)

        cube = scene["cube"]

        def _get_parent_pos(n: int, dev: str) -> torch.Tensor:
            return cube.data.root_link_pos_w.torch.to(dev).clone()

        def _set_parent_pos(positions: torch.Tensor, n: int) -> None:
            pose = cube.data.root_link_pose_w.torch.clone()
            pose[:, :3] = positions
            cube.write_root_pose_to_sim_index(root_pose=pose)

        return ViewBundle(
            view=view,
            get_parent_pos=_get_parent_pos,
            set_parent_pos=_set_parent_pos,
            teardown=lambda: None,
        )

    yield _build

    for cm in contexts:
        cm.__exit__(None, None, None)
