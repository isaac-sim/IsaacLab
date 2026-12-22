# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scan-only warehouse navigation with OvPhysX and OvRTX."""

from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import OVRTXLidarCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import ActionTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

from . import mdp
from .warehouse import spawn_base, spawn_warehouse


@configclass
class WarehouseSceneCfg(InteractiveSceneCfg):
    """A static aisle, a kinematic mobile base and a horizontal scanner above its roof."""

    # The visual mesh is cloned by the renderer. OvPhysX only needs the moving body.
    warehouse = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Warehouse", spawn=sim_utils.SpawnerCfg(func=spawn_warehouse), cloning_contexts=()
    )
    robot = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Base",
        spawn=sim_utils.CuboidCfg(
            func=spawn_base,
            size=(0.6, 0.46, 0.24),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=10.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.64, 0.56)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.15)),
    )
    lidar = OVRTXLidarCfg(
        prim_path="{ENV_REGEX_NS}/Base/Lidar",
        # Rotate the prim's -Z beam onto the base's +X axis.
        offset=OVRTXLidarCfg.OffsetCfg(pos=(0.0, 0.0, 0.32), rot=(0.5, -0.5, -0.5, 0.5)),
        scan_type="solidState",
        azimuth_deg=[float(i) for i in range(360)],
        elevation_deg=[0.0] * 360,
        fire_time_ns=[0] * 360,
        channel_id=list(range(360)),
        instant_lidar=True,
        tiled_subsampling=1,
        max_returns=1,
        far_range_m=8.0,
    )


@configclass
class ActionsCfg:
    """Commands for the mobile base."""

    drive = ActionTermCfg(class_type=mdp.PlanarDrive, asset_name="robot")


@configclass
class ObservationsCfg:
    """The policy receives only the 360 lidar ranges, in azimuth order."""

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        ranges = ObservationTermCfg(func=mdp.ScanRanges)

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """Reward progress and clean arrivals, and penalize stalling, leaving the aisle or hitting an obstacle."""

    progress = RewardTermCfg(func=mdp.progress, weight=1.0)
    stall = RewardTermCfg(func=mdp.stall, weight=-0.2)
    failure = RewardTermCfg(func=mdp.failure_count, weight=-300.0)
    arrival = RewardTermCfg(func=mdp.arrival_bonus, weight=10.0)


@configclass
class TerminationsCfg:
    """End at an obstacle or the loading bay, with a separate time limit."""

    collision = TerminationTermCfg(func=mdp.FootprintOverlap)
    left_aisle = TerminationTermCfg(func=mdp.left_aisle)
    reached_bay = TerminationTermCfg(func=mdp.reached_bay)
    time_out = TerminationTermCfg(func=base_mdp.time_out, time_out=True)


@configclass
class NavigationLidarEnvCfg(ManagerBasedRLEnvCfg):
    """Drive through the warehouse without clipping a rack or a blocker."""

    scene: WarehouseSceneCfg = WarehouseSceneCfg(num_envs=1024, env_spacing=40.0)
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        physics=OvPhysxCfg(),
        dt=1 / 30,
        visualizer_cfgs=VisualizerCfg(
            enable_live_plots=False,
            eye=(4.0, -17.0, 17.0),
            lookat=(11.0, 0.0, 0.0),
            cameras=[
                TrackingCameraCfg(
                    track_path="robot",
                    eye=(-2.1, -0.22, 4.35),
                    lookat=(1.15, 0.0, 0.0),
                    focal_length=17.0,
                    follow_heading=True,
                    heading_smoothing_time_constant=0.35,
                )
            ],
        ),
    )
    decimation: int = 1
    seed: int = 0
    episode_length_s: float = 30.0
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def validate_config(self) -> None:
        """Require the sensor-frame scan consumed by both the controller and PPO checkpoints."""
        lidar = self.scene.lidar
        if lidar.output_frame_of_reference != "SENSOR":
            raise ValueError("Warehouse navigation requires lidar.output_frame_of_reference='SENSOR'.")
        if (
            lidar.scan_type != "solidState"
            or lidar.max_returns != 1
            or lidar.tiled_subsampling not in (0, 1)
            or lidar.azimuth_deg != list(range(360))
            or lidar.elevation_deg != [0.0] * 360
            or len(lidar.fire_time_ns) != 360
            or len(lidar.channel_id) != 360
        ):
            raise ValueError(
                "Warehouse navigation requires 360 horizontal solid-state rays in azimuth order (0° to 359°),"
                " with one return per ray and no subsampling."
            )
        if not lidar.instant_lidar:
            raise ValueError("Warehouse navigation requires instant_lidar=True for complete scans at each step.")
        step_dt = self.sim.dt * self.decimation
        if not 0.0 <= lidar.update_period <= step_dt:
            raise ValueError(f"Warehouse lidar update_period must be between 0 and one control step ({step_dt:g} s).")
