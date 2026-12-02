# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# pyright: reportPrivateUsage=none

"""Real-backend tests for the OVPhysX FrameTransformer.

Mirrors :mod:`isaaclab_isaacsim.test.sensors.test_frame_transformer` 1-to-1 for the
test cases that already exist in PhysX. One additional case exercises the
OVPhysX-specific multi-binding gather path that combines an articulation link
target and a standalone RigidObject target.

Run via ``uv run python -m pytest`` (the standard Kit Python entrypoint).
"""

from __future__ import annotations

import math

import pytest
import scipy.spatial.transform as tf
import torch
import warp as wp

pytestmark = pytest.mark.ov

# OVRTX-only CI jobs collect the consolidated isaaclab_ov test suite without
# the optional ovphysx wheel. Skip the OVPhysX tests gracefully in that case.
pytest.importorskip("ovphysx.types", reason="ovphysx wheel not installed")
_TT_module = pytest.importorskip(
    "isaaclab_ov.tensor_types",
    reason="isaaclab_ov.tensor_types not importable",
)
if not hasattr(_TT_module, "RIGID_BODY_POSE"):
    pytest.skip(
        "ovphysx wheel does not yet expose RIGID_BODY_POSE",
        allow_module_level=True,
    )

from isaaclab_isaacsim.sim.schemas import PhysxRigidBodyCfg  # noqa: E402
from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import (  # noqa: E402
    BaseFrameTransformer,
    ContactSensorCfg,
    FrameTransformerCfg,
    ImuCfg,
    OffsetCfg,
    PvaCfg,
)
from isaaclab.sim import SimulationCfg, build_simulation_context  # noqa: E402
from isaaclab.sim.views import FrameView  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.test.utils import DeviceScope, test_devices  # noqa: E402
from isaaclab.utils import configclass, instantiate, replace  # noqa: E402

from isaaclab_assets.robots.anymal import ANYMAL_C_CFG  # noqa: E402
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG  # noqa: E402

wp.init()


# ---------------------------------------------------------------------------
# Simulation context helper                                                  #
# ---------------------------------------------------------------------------


def _ovphysx_sim_context(device: str, **kwargs):
    """Wrapper around :func:`build_simulation_context` that injects OVPhysX cfg.

    OVPhysX needs ``physics=OvPhysxCfg()`` set on the cfg so the
    :class:`~isaaclab.sim.SimulationContext` dispatches to OVPhysX rather than
    PhysX. ``add_ground_plane``, ``auto_add_lighting``, etc. flow through to
    :func:`build_simulation_context` unchanged.
    """
    dt = kwargs.pop("dt", 0.005)
    gravity_enabled = kwargs.pop("gravity_enabled", True)
    gravity = (0.0, 0.0, -9.81) if gravity_enabled else (0.0, 0.0, 0.0)
    sim_cfg = SimulationCfg(physics=OvPhysxCfg(), device=device, dt=dt, gravity=gravity)
    return build_simulation_context(device=device, sim_cfg=sim_cfg, **kwargs)


# ---------------------------------------------------------------------------
# Helper functions (verbatim from PhysX test)                               #
# ---------------------------------------------------------------------------


def quat_from_euler_rpy(roll, pitch, yaw, degrees=False):
    """Converts Euler XYZ to Quaternion (x, y, z, w)."""
    quat = tf.Rotation.from_euler("xyz", (roll, pitch, yaw), degrees=degrees).as_quat()
    return tuple(quat.tolist())  # scipy already returns xyzw


def euler_rpy_apply(rpy, xyz, degrees=False):
    """Applies rotation from Euler XYZ on position vector."""
    rot = tf.Rotation.from_euler("xyz", rpy, degrees=degrees)
    return tuple(rot.apply(xyz).tolist())


# ---------------------------------------------------------------------------
# Scene configuration                                                        #
# ---------------------------------------------------------------------------


@configclass
class _SceneCfg(InteractiveSceneCfg):
    """Scene cfg shared across FrameTransformer tests; ``frame_transformer`` is filled per-test."""

    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane")
    robot = replace(ANYMAL_C_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    frame_transformer: FrameTransformerCfg = None  # filled per-test

    # block
    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=PhysxRigidBodyCfg(max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassCfg(mass=1.0),
            physics_material=sim_utils.RigidBodyMaterialBaseCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.0, 0.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 0.0, 5)),
    )


# ---------------------------------------------------------------------------
# Tests                                                                      #
# ---------------------------------------------------------------------------


# The guard runs before any device work, so the CPU pass covers it.
@pytest.mark.parametrize("device", ["cpu"])
def test_frame_transformer_debug_vis_callback_noops_before_init(device):
    """Test debug visualization callback is safe before physics initialization."""
    with _ovphysx_sim_context(device=device) as sim:
        sim._app_control_on_stop_handle = None
        scene_cfg = _SceneCfg(num_envs=1, env_spacing=2.0, lazy_sensor_update=False)
        scene_cfg.frame_transformer = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            target_frames=[FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/LF_SHANK")],
        )
        scene = InteractiveScene(scene_cfg)

        scene.sensors["frame_transformer"]._debug_vis_callback(None)


@pytest.mark.parametrize("device", [pytest.param("cpu", marks=pytest.mark.nightly), "cuda:0"])
def test_frame_transformer_feet_wrt_base(device):
    """Test frame transforms for articulation, rigid-object, and offset targets in one shared scene.

    The scene hosts one sensor per source/target combination:

    * ``frame_transformer``: feet (articulation links with offsets) w.r.t. the robot base.
    * ``ft_thigh``: feet w.r.t. a non-root link (``LF_THIGH``), checking target-name order.
    * ``ft_cube``: an external RigidObject target w.r.t. the robot base (multi-binding gather).
    * ``ft_cube_offsets``: a RigidObject source with offset targets on itself.
    * ``ft_all``: every robot body via a regex target, checking the target reordering.
    """
    with _ovphysx_sim_context(device=device) as sim:
        sim._app_control_on_stop_handle = None
        # Spawn things into stage
        scene_cfg = _SceneCfg(num_envs=2, env_spacing=5.0, lazy_sensor_update=False)
        lf_foot = FrameTransformerCfg.FrameCfg(
            name="LF_FOOT_USER",
            prim_path="{ENV_REGEX_NS}/Robot/LF_SHANK",
            offset=OffsetCfg(
                pos=euler_rpy_apply(rpy=(0, 0, -math.pi / 2), xyz=(0.08795, 0.01305, -0.33797)),
                rot=quat_from_euler_rpy(0, 0, -math.pi / 2),
            ),
        )
        rf_foot = FrameTransformerCfg.FrameCfg(
            name="RF_FOOT_USER",
            prim_path="{ENV_REGEX_NS}/Robot/RF_SHANK",
            offset=OffsetCfg(
                pos=euler_rpy_apply(rpy=(0, 0, math.pi / 2), xyz=(0.08795, -0.01305, -0.33797)),
                rot=quat_from_euler_rpy(0, 0, math.pi / 2),
            ),
        )
        scene_cfg.frame_transformer = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            target_frames=[
                lf_foot,
                rf_foot,
                FrameTransformerCfg.FrameCfg(
                    name="LH_FOOT_USER",
                    prim_path="{ENV_REGEX_NS}/Robot/LH_SHANK",
                    offset=OffsetCfg(
                        pos=euler_rpy_apply(rpy=(0, 0, -math.pi / 2), xyz=(-0.08795, 0.01305, -0.33797)),
                        rot=quat_from_euler_rpy(0, 0, -math.pi / 2),
                    ),
                ),
                FrameTransformerCfg.FrameCfg(
                    name="RH_FOOT_USER",
                    prim_path="{ENV_REGEX_NS}/Robot/RH_SHANK",
                    offset=OffsetCfg(
                        pos=euler_rpy_apply(rpy=(0, 0, math.pi / 2), xyz=(-0.08795, -0.01305, -0.33797)),
                        rot=quat_from_euler_rpy(0, 0, math.pi / 2),
                    ),
                ),
            ],
        )
        scene_cfg.ft_thigh = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/LF_THIGH", target_frames=[replace(lf_foot), replace(rf_foot)]
        )
        scene_cfg.ft_cube = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            target_frames=[FrameTransformerCfg.FrameCfg(name="CUBE_USER", prim_path="{ENV_REGEX_NS}/cube")],
        )
        scene_cfg.ft_cube_offsets = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/cube",
            target_frames=[
                FrameTransformerCfg.FrameCfg(name="CUBE_CENTER", prim_path="{ENV_REGEX_NS}/cube"),
                FrameTransformerCfg.FrameCfg(
                    name="CUBE_TOP",
                    prim_path="{ENV_REGEX_NS}/cube",
                    offset=OffsetCfg(pos=(0.0, 0.0, 0.1), rot=(0.0, 0.0, 0.0, 1.0)),
                ),
                FrameTransformerCfg.FrameCfg(
                    name="CUBE_BOTTOM",
                    prim_path="{ENV_REGEX_NS}/cube",
                    offset=OffsetCfg(pos=(0.0, 0.0, -0.1), rot=(0.0, 0.0, 0.0, 1.0)),
                ),
            ],
        )
        scene_cfg.ft_all = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            target_frames=[FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/[^/]*")],
        )
        scene = InteractiveScene(scene_cfg)

        # Play the simulator
        sim.reset()

        robot = scene.articulations["robot"]
        cube = scene.rigid_objects["cube"]
        ft_base = scene.sensors["frame_transformer"]
        ft_thigh = scene.sensors["ft_thigh"]
        ft_cube = scene.sensors["ft_cube"]
        ft_cube_offsets = scene.sensors["ft_cube_offsets"]
        ft_all = scene.sensors["ft_all"]

        # The factory resolves to the OVPhysX backend.
        assert isinstance(ft_base, BaseFrameTransformer)
        assert ft_base.__backend_name__ == "ovphysx"
        assert "FrameTransformer @" in str(ft_all)

        # Acquire the index of ground truth bodies
        feet_indices, feet_names = robot.find_bodies(["LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT"])

        target_frame_names = ft_base.data.target_frame_names

        # Reorder the feet indices to match the order of the target frames with _USER suffix removed
        target_frame_names = [name.split("_USER")[0] for name in target_frame_names]

        # Find the indices of the feet in the order of the target frames
        reordering_indices = [feet_names.index(name) for name in target_frame_names]
        feet_indices = [feet_indices[i] for i in reordering_indices]

        # -- thigh source: names are parsed in the same order
        thigh_index = robot.find_bodies("LF_THIGH")[0][0]
        front_feet_indices, front_feet_names = robot.find_bodies(["LF_FOOT", "RF_FOOT"])
        user_feet_names = [f"{name}_USER" for name in front_feet_names]
        assert ft_thigh.data.target_frame_names == user_feet_names

        # -- all bodies: reorder regex targets to the articulation body order
        articulation_body_names = robot.data.body_names
        all_reordering_indices = [ft_all.data.target_frame_names.index(name) for name in articulation_body_names]

        # default joint targets
        default_actions = robot.data.default_joint_pos.torch.clone()
        # Define simulation stepping
        sim_dt = sim.get_physics_dt()
        # Simulate physics
        for count in range(30):
            # # reset
            if count % 10 == 0:
                # reset root state
                root_state = torch.cat(
                    (robot.data.default_root_pose.torch, robot.data.default_root_vel.torch), dim=-1
                ).clone()
                root_state[:, :3] += scene.env_origins
                # -- robot
                robot.write_root_pose_to_sim_index(root_pose=root_state[:, :7])
                robot.write_root_velocity_to_sim_index(root_velocity=root_state[:, 7:])
                robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch)
                robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch)
                # -- cube
                cube_state = torch.cat(
                    (cube.data.default_root_pose.torch, cube.data.default_root_vel.torch), dim=-1
                ).clone()
                cube_state[:, :3] += scene.env_origins
                cube.write_root_pose_to_sim_index(root_pose=cube_state[:, :7])
                cube.write_root_velocity_to_sim_index(root_velocity=cube_state[:, 7:])
                # reset buffers
                scene.reset()

            # set joint targets
            robot_actions = default_actions + 0.5 * torch.randn_like(default_actions)
            robot.set_joint_position_target_index(target=robot_actions)
            # write data to sim
            scene.write_data_to_sim()
            # perform step
            sim.step()
            # read data from sim
            scene.update(sim_dt)

            # -- ground-truth
            root_pose_w = robot.data.root_pose_w.torch
            cube_pos_w_gt = cube.data.root_pos_w.torch
            cube_quat_w_gt = cube.data.root_quat_w.torch

            # feet w.r.t. base: absolute frame transforms in world frame
            feet_pos_w_gt = robot.data.body_pos_w.torch[:, feet_indices]
            feet_quat_w_gt = robot.data.body_quat_w.torch[:, feet_indices]
            feet_pos_w_tf = ft_base.data.target_pos_w.torch
            feet_quat_w_tf = ft_base.data.target_quat_w.torch
            torch.testing.assert_close(root_pose_w[:, :3], ft_base.data.source_pos_w.torch)
            torch.testing.assert_close(root_pose_w[:, 3:], ft_base.data.source_quat_w.torch)
            torch.testing.assert_close(feet_pos_w_gt, feet_pos_w_tf)
            torch.testing.assert_close(feet_quat_w_gt, feet_quat_w_tf)
            # relative transforms
            feet_pos_source_tf = ft_base.data.target_pos_source.torch
            feet_quat_source_tf = ft_base.data.target_quat_source.torch
            for index in range(len(feet_indices)):
                foot_pos_b, foot_quat_b = math_utils.subtract_frame_transforms(
                    root_pose_w[:, :3], root_pose_w[:, 3:], feet_pos_w_tf[:, index], feet_quat_w_tf[:, index]
                )
                torch.testing.assert_close(feet_pos_source_tf[:, index], foot_pos_b)
                torch.testing.assert_close(feet_quat_source_tf[:, index], foot_quat_b)

            # feet w.r.t. thigh
            source_pose_w_gt = robot.data.body_state_w.torch[:, thigh_index, :7]
            front_feet_pos_w_gt = robot.data.body_pos_w.torch[:, front_feet_indices]
            front_feet_quat_w_gt = robot.data.body_quat_w.torch[:, front_feet_indices]
            front_feet_pos_w_tf = ft_thigh.data.target_pos_w.torch
            front_feet_quat_w_tf = ft_thigh.data.target_quat_w.torch
            torch.testing.assert_close(source_pose_w_gt[:, :3], ft_thigh.data.source_pos_w.torch)
            torch.testing.assert_close(source_pose_w_gt[:, 3:], ft_thigh.data.source_quat_w.torch)
            torch.testing.assert_close(front_feet_pos_w_gt, front_feet_pos_w_tf)
            torch.testing.assert_close(front_feet_quat_w_gt, front_feet_quat_w_tf)
            front_feet_pos_source_tf = ft_thigh.data.target_pos_source.torch
            front_feet_quat_source_tf = ft_thigh.data.target_quat_source.torch
            for index in range(len(front_feet_indices)):
                foot_pos_b, foot_quat_b = math_utils.subtract_frame_transforms(
                    source_pose_w_gt[:, :3],
                    source_pose_w_gt[:, 3:],
                    front_feet_pos_w_tf[:, index],
                    front_feet_quat_w_tf[:, index],
                )
                torch.testing.assert_close(front_feet_pos_source_tf[:, index], foot_pos_b)
                torch.testing.assert_close(front_feet_quat_source_tf[:, index], foot_quat_b)

            # external cube w.r.t. base
            cube_pos_w_tf = ft_cube.data.target_pos_w.torch.squeeze()
            cube_quat_w_tf = ft_cube.data.target_quat_w.torch.squeeze()
            torch.testing.assert_close(root_pose_w[:, :3], ft_cube.data.source_pos_w.torch)
            torch.testing.assert_close(root_pose_w[:, 3:], ft_cube.data.source_quat_w.torch)
            torch.testing.assert_close(cube_pos_w_gt, cube_pos_w_tf)
            torch.testing.assert_close(cube_quat_w_gt, cube_quat_w_tf)
            cube_pos_b, cube_quat_b = math_utils.subtract_frame_transforms(
                root_pose_w[:, :3], root_pose_w[:, 3:], cube_pos_w_tf, cube_quat_w_tf
            )
            torch.testing.assert_close(ft_cube.data.target_pos_source.torch[:, 0], cube_pos_b)
            torch.testing.assert_close(ft_cube.data.target_quat_source.torch[:, 0], cube_quat_b)

            # offset frames on the cube
            target_pos_w_tf = ft_cube_offsets.data.target_pos_w.torch.squeeze()
            target_quat_w_tf = ft_cube_offsets.data.target_quat_w.torch.squeeze()
            offset_frame_names = ft_cube_offsets.data.target_frame_names
            cube_center_idx = offset_frame_names.index("CUBE_CENTER")
            cube_bottom_idx = offset_frame_names.index("CUBE_BOTTOM")
            cube_top_idx = offset_frame_names.index("CUBE_TOP")
            torch.testing.assert_close(cube_pos_w_gt, ft_cube_offsets.data.source_pos_w.torch)
            torch.testing.assert_close(cube_quat_w_gt, ft_cube_offsets.data.source_quat_w.torch)
            torch.testing.assert_close(cube_pos_w_gt, target_pos_w_tf[:, cube_center_idx])
            torch.testing.assert_close(cube_quat_w_gt, target_quat_w_tf[:, cube_center_idx])
            # -- cube top
            torch.testing.assert_close(
                target_pos_w_tf[:, cube_top_idx], cube_pos_w_gt + torch.tensor([0.0, 0.0, 0.1], device=device)
            )
            torch.testing.assert_close(target_quat_w_tf[:, cube_top_idx], cube_quat_w_gt)
            # -- cube bottom
            torch.testing.assert_close(
                target_pos_w_tf[:, cube_bottom_idx], cube_pos_w_gt + torch.tensor([0.0, 0.0, -0.1], device=device)
            )
            torch.testing.assert_close(target_quat_w_tf[:, cube_bottom_idx], cube_quat_w_gt)

            # all bodies w.r.t. base
            bodies_pos_w_tf = ft_all.data.target_pos_w.torch
            bodies_quat_w_tf = ft_all.data.target_quat_w.torch
            torch.testing.assert_close(root_pose_w[:, :3], ft_all.data.source_pos_w.torch)
            torch.testing.assert_close(root_pose_w[:, 3:], ft_all.data.source_quat_w.torch)
            torch.testing.assert_close(robot.data.body_pos_w.torch, bodies_pos_w_tf[:, all_reordering_indices])
            torch.testing.assert_close(robot.data.body_quat_w.torch, bodies_quat_w_tf[:, all_reordering_indices])
            bodies_pos_source_tf = ft_all.data.target_pos_source.torch
            bodies_quat_source_tf = ft_all.data.target_quat_source.torch
            for index in range(len(articulation_body_names)):
                body_pos_b, body_quat_b = math_utils.subtract_frame_transforms(
                    root_pose_w[:, :3], root_pose_w[:, 3:], bodies_pos_w_tf[:, index], bodies_quat_w_tf[:, index]
                )
                torch.testing.assert_close(bodies_pos_source_tf[:, index], body_pos_b)
                torch.testing.assert_close(bodies_quat_source_tf[:, index], body_quat_b)


# Neither axis selects a branch the other depends on, so each value is covered once.
@pytest.mark.parametrize(
    ("device", "source_robot", "path_prefix"),
    [("cpu", "Robot", "{ENV_REGEX_NS}"), ("cuda:0", "Robot_1", "/World")],
)
def test_frame_transformer_duplicate_body_names(device, source_robot, path_prefix):
    """Test tracking bodies with same leaf name at different hierarchy levels.

    This test verifies that bodies with the same leaf name but different paths
    (e.g., Robot/LF_SHANK vs Robot_1/LF_SHANK, or arm/link vs leg/link) are tracked
    separately using their full relative paths internally.

    The test uses 4 target frames to cover both scenarios:

    Explicit frame names (recommended when bodies share the same leaf name):
        User provides unique names like "Robot_LF_SHANK" and "Robot_1_LF_SHANK" to
        distinguish between bodies at different hierarchy levels. This makes it
        easy to identify which transform belongs to which body.

    Implicit frame names (backward compatibility):
        When no name is provided, it defaults to the leaf body name (e.g., "RF_SHANK").
        This preserves backward compatibility for users who may have existing code like
        `idx = target_frame_names.index("RF_SHANK")`. However, when multiple bodies share
        the same leaf name, this results in duplicate frame names. The transforms are
        still distinct because internal body tracking uses full relative paths.

    Args:
        device: The device to use for the simulation.
        source_robot: The robot to use as the source frame ("Robot" or "Robot_1").
                      This tests that both source frames work correctly when there are
                      duplicate body names.
        path_prefix: The path prefix to use ("{ENV_REGEX_NS}" for env patterns or "/World" for direct paths).
    """
    with _ovphysx_sim_context(device=device) as sim:
        sim._app_control_on_stop_handle = None

        # Create a custom scene config with two robots
        @configclass
        class MultiRobotSceneCfg(InteractiveSceneCfg):
            """Scene with two robots having bodies with same names."""

            terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane")

            # Frame transformer will be set after config creation (needs source_robot parameter)
            frame_transformer: FrameTransformerCfg = None  # type: ignore

        # Use multiple envs for env patterns, single env for direct paths
        num_envs = 2 if path_prefix == "{ENV_REGEX_NS}" else 1
        env_spacing = 10.0 if path_prefix == "{ENV_REGEX_NS}" else 0.0

        # Create scene config with appropriate prim paths
        scene_cfg = MultiRobotSceneCfg(num_envs=num_envs, env_spacing=env_spacing, lazy_sensor_update=False)
        scene_cfg.robot = replace(ANYMAL_C_CFG, prim_path=f"{path_prefix}/Robot")
        scene_cfg.robot_1 = replace(
            ANYMAL_C_CFG,
            prim_path=f"{path_prefix}/Robot_1",
            init_state=replace(ANYMAL_C_CFG.init_state, pos=(2.0, 0.0, 0.6)),
        )

        # Frame transformer tracking same-named bodies from both robots
        # Source frame is parametrized to test both Robot/base and Robot_1/base
        scene_cfg.frame_transformer = FrameTransformerCfg(
            prim_path=f"{path_prefix}/{source_robot}/base",
            target_frames=[
                # Explicit frame names (recommended when bodies share the same leaf name)
                FrameTransformerCfg.FrameCfg(
                    name="Robot_LF_SHANK",
                    prim_path=f"{path_prefix}/Robot/LF_SHANK",
                ),
                FrameTransformerCfg.FrameCfg(
                    name="Robot_1_LF_SHANK",
                    prim_path=f"{path_prefix}/Robot_1/LF_SHANK",
                ),
                # Implicit frame names (backward compatibility)
                FrameTransformerCfg.FrameCfg(
                    prim_path=f"{path_prefix}/Robot/RF_SHANK",
                    offset=OffsetCfg(pos=(0.1, 0.0, 0.0)),
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path=f"{path_prefix}/Robot_1/RF_SHANK",
                    offset=OffsetCfg(pos=(0.0, 0.2, 0.0)),
                ),
            ],
        )
        scene = InteractiveScene(scene_cfg)

        # Play the simulator
        sim.reset()

        # Get target frame names
        target_frame_names = scene.sensors["frame_transformer"].data.target_frame_names

        # Verify explicit frame names are present
        assert "Robot_LF_SHANK" in target_frame_names, f"Expected 'Robot_LF_SHANK', got {target_frame_names}"
        assert "Robot_1_LF_SHANK" in target_frame_names, f"Expected 'Robot_1_LF_SHANK', got {target_frame_names}"

        # Without explicit names, both RF_SHANK frames default to same name "RF_SHANK"
        # This results in duplicate frame names (expected behavior for backwards compatibility)
        rf_shank_count = target_frame_names.count("RF_SHANK")
        assert rf_shank_count == 2, f"Expected 2 'RF_SHANK' entries (name collision), got {rf_shank_count}"

        # Get indices for explicit named frames
        robot_lf_idx = target_frame_names.index("Robot_LF_SHANK")
        robot_1_lf_idx = target_frame_names.index("Robot_1_LF_SHANK")

        # Get indices for implicit named frames (both named "RF_SHANK")
        rf_shank_indices = [i for i, name in enumerate(target_frame_names) if name == "RF_SHANK"]
        assert len(rf_shank_indices) == 2, f"Expected 2 RF_SHANK indices, got {rf_shank_indices}"

        # Acquire ground truth body indices
        robot_base_body_idx = scene.articulations["robot"].find_bodies("base")[0][0]
        robot_1_base_body_idx = scene.articulations["robot_1"].find_bodies("base")[0][0]
        robot_lf_shank_body_idx = scene.articulations["robot"].find_bodies("LF_SHANK")[0][0]
        robot_1_lf_shank_body_idx = scene.articulations["robot_1"].find_bodies("LF_SHANK")[0][0]
        robot_rf_shank_body_idx = scene.articulations["robot"].find_bodies("RF_SHANK")[0][0]
        robot_1_rf_shank_body_idx = scene.articulations["robot_1"].find_bodies("RF_SHANK")[0][0]

        # Determine expected source frame based on parameter
        expected_source_robot = "robot" if source_robot == "Robot" else "robot_1"
        expected_source_base_body_idx = robot_base_body_idx if source_robot == "Robot" else robot_1_base_body_idx

        # Define simulation stepping
        sim_dt = sim.get_physics_dt()

        # Simulate physics
        for count in range(20):
            # Reset periodically
            if count % 10 == 0:
                # Reset robot
                root_state = torch.cat(
                    (
                        scene.articulations["robot"].data.default_root_pose.torch,
                        scene.articulations["robot"].data.default_root_vel.torch,
                    ),
                    dim=-1,
                ).clone()
                root_state[:, :3] += scene.env_origins
                scene.articulations["robot"].write_root_pose_to_sim_index(root_pose=root_state[:, :7])
                scene.articulations["robot"].write_root_velocity_to_sim_index(root_velocity=root_state[:, 7:])
                scene.articulations["robot"].write_joint_position_to_sim_index(
                    position=scene.articulations["robot"].data.default_joint_pos.torch
                )
                scene.articulations["robot"].write_joint_velocity_to_sim_index(
                    velocity=scene.articulations["robot"].data.default_joint_vel.torch
                )
                # Reset robot_1
                root_state_1 = torch.cat(
                    (
                        scene.articulations["robot_1"].data.default_root_pose.torch,
                        scene.articulations["robot_1"].data.default_root_vel.torch,
                    ),
                    dim=-1,
                ).clone()
                root_state_1[:, :3] += scene.env_origins
                scene.articulations["robot_1"].write_root_pose_to_sim_index(root_pose=root_state_1[:, :7])
                scene.articulations["robot_1"].write_root_velocity_to_sim_index(root_velocity=root_state_1[:, 7:])
                scene.articulations["robot_1"].write_joint_position_to_sim_index(
                    position=scene.articulations["robot_1"].data.default_joint_pos.torch
                )
                scene.articulations["robot_1"].write_joint_velocity_to_sim_index(
                    velocity=scene.articulations["robot_1"].data.default_joint_vel.torch
                )
                scene.reset()

            # Write data to sim
            scene.write_data_to_sim()
            # Perform step
            sim.step()
            # Read data from sim
            scene.update(sim_dt)

            # Get frame transformer data
            frame_transformer_data = scene.sensors["frame_transformer"].data
            source_pos_w = frame_transformer_data.source_pos_w.torch
            source_quat_w = frame_transformer_data.source_quat_w.torch
            target_pos_w = frame_transformer_data.target_pos_w.torch

            # Get ground truth positions and orientations (after scene.update() so they're current)
            robot_lf_pos_w = scene.articulations["robot"].data.body_pos_w.torch[:, robot_lf_shank_body_idx]
            robot_1_lf_pos_w = scene.articulations["robot_1"].data.body_pos_w.torch[:, robot_1_lf_shank_body_idx]
            robot_rf_pos_w = scene.articulations["robot"].data.body_pos_w.torch[:, robot_rf_shank_body_idx]
            robot_1_rf_pos_w = scene.articulations["robot_1"].data.body_pos_w.torch[:, robot_1_rf_shank_body_idx]
            robot_rf_quat_w = scene.articulations["robot"].data.body_quat_w.torch[:, robot_rf_shank_body_idx]
            robot_1_rf_quat_w = scene.articulations["robot_1"].data.body_quat_w.torch[:, robot_1_rf_shank_body_idx]

            # Get expected source frame positions and orientations (after scene.update() so they're current)
            expected_source_base_pos_w = scene.articulations[expected_source_robot].data.body_pos_w.torch[
                :, expected_source_base_body_idx
            ]
            expected_source_base_quat_w = scene.articulations[expected_source_robot].data.body_quat_w.torch[
                :, expected_source_base_body_idx
            ]

            # TEST 1: Verify source frame is correctly resolved
            # The source_pos_w should match the expected source robot's base world position
            torch.testing.assert_close(source_pos_w, expected_source_base_pos_w, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(source_quat_w, expected_source_base_quat_w, rtol=1e-5, atol=1e-5)

            # TEST 2: Explicit named frames (LF_SHANK) should have DIFFERENT world positions
            lf_pos_difference = torch.linalg.norm(
                target_pos_w[:, robot_lf_idx] - target_pos_w[:, robot_1_lf_idx], dim=-1
            )
            assert torch.all(lf_pos_difference > 1.0), (
                f"Robot_LF_SHANK and Robot_1_LF_SHANK should have different positions (got diff={lf_pos_difference}). "
                "This indicates body name collision bug."
            )

            # Verify explicit named frames match correct robot bodies
            torch.testing.assert_close(target_pos_w[:, robot_lf_idx], robot_lf_pos_w)
            torch.testing.assert_close(target_pos_w[:, robot_1_lf_idx], robot_1_lf_pos_w)

            # TEST 3: Implicit named frames (RF_SHANK) should also have DIFFERENT world positions
            # Even though they have the same frame name, internal body tracking uses full paths
            rf_pos_difference = torch.linalg.norm(
                target_pos_w[:, rf_shank_indices[0]] - target_pos_w[:, rf_shank_indices[1]], dim=-1
            )
            assert torch.all(rf_pos_difference > 1.0), (
                f"The two RF_SHANK frames should have different positions (got diff={rf_pos_difference}). "
                "This indicates body name collision bug in internal body tracking."
            )

            # Verify implicit named frames preserve the offset configured for each body.
            robot_rf_expected_pos_w, _ = math_utils.combine_frame_transforms(
                robot_rf_pos_w,
                robot_rf_quat_w,
                torch.tensor((0.1, 0.0, 0.0), device=robot_rf_pos_w.device).expand_as(robot_rf_pos_w),
            )
            robot_1_rf_expected_pos_w, _ = math_utils.combine_frame_transforms(
                robot_1_rf_pos_w,
                robot_1_rf_quat_w,
                torch.tensor((0.0, 0.2, 0.0), device=robot_1_rf_pos_w.device).expand_as(robot_1_rf_pos_w),
            )
            expected_rf_positions = [robot_rf_expected_pos_w, robot_1_rf_expected_pos_w]

            # Note: Order depends on internal processing, so we check both match one of the expected transforms.
            rf_positions = [target_pos_w[:, rf_shank_indices[0]], target_pos_w[:, rf_shank_indices[1]]]
            for rf_pos in rf_positions:
                assert any(torch.allclose(rf_pos, expected, atol=1e-5) for expected in expected_rf_positions), (
                    f"RF_SHANK position {rf_pos} doesn't match either configured body offset"
                )


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_frame_transformer_nested_rigid_bodies(device):
    """Nested link selection and sensor-first reads honor articulation state writes."""
    with _ovphysx_sim_context(device=device) as sim:
        sim._app_control_on_stop_handle = None
        scene_cfg = _SceneCfg(num_envs=2, env_spacing=5.0, lazy_sensor_update=False)
        scene_cfg.clone_cfg.clone_template = "/Lab/Cells/Cell{}"
        scene_cfg.robot = replace(FRANKA_PANDA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        scene_cfg.robot.spawn.activate_contact_sensors = True
        scene_cfg.frame_transformer = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/(Geometry/)?panda_link0",
            target_frames=[
                FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/(Geometry/.*/)?panda_(hand|.*finger)"),
            ],
        )
        scene = InteractiveScene(scene_cfg)
        hand_prim, hand_path = sim_utils.resolve_matching_prims_from_source(
            f"{scene.env_regex_ns}/Robot/(Geometry/.*/)?panda_hand"
        )[0]
        sim_utils.create_prim(f"{hand_prim.GetPath()}/SensorFrame", translation=(0.1, 0.0, 0.0))
        scene.sensors["pva"] = instantiate(PvaCfg(prim_path=hand_path))
        scene.sensors["imu"] = instantiate(ImuCfg(prim_path=hand_path))
        scene.sensors["contact"] = instantiate(ContactSensorCfg(prim_path=hand_path, track_pose=True))

        sim.reset()
        scene.update(sim.get_physics_dt())

        robot = scene.articulations["robot"]
        source_id = robot.find_bodies("panda_link0")[0][0]
        target_ids = robot.find_bodies(["panda_hand", "panda_leftfinger", "panda_rightfinger"])[0]
        frame_data = scene.sensors["frame_transformer"].data

        assert frame_data.target_frame_names == ["panda_hand", "panda_leftfinger", "panda_rightfinger"]
        torch.testing.assert_close(frame_data.source_pos_w.torch, robot.data.body_pos_w.torch[:, source_id])
        torch.testing.assert_close(frame_data.source_quat_w.torch, robot.data.body_quat_w.torch[:, source_id])
        torch.testing.assert_close(frame_data.target_pos_w.torch, robot.data.body_pos_w.torch[:, target_ids])
        torch.testing.assert_close(frame_data.target_quat_w.torch, robot.data.body_quat_w.torch[:, target_ids])

        hand_id = robot.find_bodies("panda_hand")[0][0]
        view = FrameView(f"{hand_path}/SensorFrame", device=device)
        for index, name in enumerate(("frame_transformer", "pva", "imu", "contact", "view"), start=1):
            # Each reader gets its own dirty state; asset getters run only after the reader under test.
            joint_pos = robot.data.default_joint_pos.torch.clone()
            joint_pos[:, 0] += 0.3 * index
            joint_vel = torch.zeros_like(joint_pos)
            joint_vel[:, 0] = 0.4 * index
            robot.write_joint_position_to_sim_index(position=joint_pos)
            robot.write_joint_velocity_to_sim_index(velocity=joint_vel)
            if name == "view":
                positions, orientations = view.get_world_poses()
                offset = torch.tensor([[0.1, 0.0, 0.0]], device=device).repeat(scene.num_envs, 1)
                expected = robot.data.body_pos_w.torch[:, hand_id] + math_utils.quat_apply(
                    robot.data.body_quat_w.torch[:, hand_id], offset
                )
                torch.testing.assert_close(positions.torch, expected)
                torch.testing.assert_close(orientations.torch, robot.data.body_quat_w.torch[:, hand_id])
                continue
            sensor = scene.sensors[name]
            sensor.update(sim.get_physics_dt())
            data = sensor.data
            if name == "frame_transformer":
                torch.testing.assert_close(data.target_pos_w.torch, robot.data.body_pos_w.torch[:, target_ids])
                torch.testing.assert_close(data.target_quat_w.torch, robot.data.body_quat_w.torch[:, target_ids])
            elif name == "pva":
                torch.testing.assert_close(data.pos_w.torch, robot.data.body_pos_w.torch[:, hand_id])
                torch.testing.assert_close(data.quat_w.torch, robot.data.body_quat_w.torch[:, hand_id])
                for measured, expected in (
                    (data.lin_vel_b, robot.data.body_link_lin_vel_w),
                    (data.ang_vel_b, robot.data.body_link_ang_vel_w),
                ):
                    expected_b = math_utils.quat_apply_inverse(
                        robot.data.body_quat_w.torch[:, hand_id], expected.torch[:, hand_id]
                    )
                    torch.testing.assert_close(measured.torch, expected_b)
            elif name == "imu":
                expected = math_utils.quat_apply_inverse(
                    robot.data.body_quat_w.torch[:, hand_id], robot.data.body_ang_vel_w.torch[:, hand_id]
                )
                torch.testing.assert_close(data.ang_vel_b.torch, expected)
            else:
                torch.testing.assert_close(data.pos_w.torch[:, 0], robot.data.body_pos_w.torch[:, hand_id])
                torch.testing.assert_close(data.quat_w.torch[:, 0], robot.data.body_quat_w.torch[:, hand_id])
        view.close()
