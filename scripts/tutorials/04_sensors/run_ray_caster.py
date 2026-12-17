# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
This script demonstrates how to use the ray-caster sensor.

.. code-block:: bash

    # Usage
    uv run --extra ov python scripts/tutorials/04_sensors/run_ray_caster.py --viz newton_rtx

"""

"""Parse the command-line arguments first."""

import argparse
from types import SimpleNamespace
from typing import TYPE_CHECKING

from isaaclab_ov.physics import OvPhysxCfg

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

# add argparse arguments
parser = argparse.ArgumentParser(description="Ray Caster Test Script")
# append simulation launcher cli args
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_rtx"])
# parse the arguments
args_cli = parser.parse_args()

"""Rest everything follows."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.ray_caster import RayCasterCfg, patterns
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.timer import Timer

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene
    from isaaclab.sensors.ray_caster import RayCaster


def define_sensor(sim: sim_utils.SimulationContext) -> "RayCaster":
    """Defines the ray-caster sensor to add to the scene."""
    # Keep the origin wildcard within one path segment so descendants are not counted as environments.
    ray_caster_cfg = RayCasterCfg(
        prim_path="/World/Origin[^/]+/ball",
        mesh_prim_paths=["/World/ground"],
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(2.0, 2.0)),
        ray_alignment="yaw",
        # draw the ray hits only when a visualizer is requested
        debug_vis=bool(args_cli.visualizer),
    )
    ray_caster = instantiate(ray_caster_cfg, sim)

    return ray_caster


def design_scene(sim: sim_utils.SimulationContext) -> dict:
    """Design the scene."""
    # Populate scene
    # -- Rough terrain
    cfg = sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Environments/Terrains/rough_plane.usd")
    cfg.func("/World/ground", cfg)
    # -- Light
    cfg = sim_utils.DistantLightCfg(intensity=2000)
    cfg.func("/World/light", cfg)

    # Create separate groups called "Origin1", "Origin2", "Origin3"
    # Each group will have a robot in it
    origins = [[0.25, 0.25, 0.0], [-0.25, 0.25, 0.0], [0.25, -0.25, 0.0], [-0.25, -0.25, 0.0]]
    for i, origin in enumerate(origins):
        sim_utils.create_prim(f"/World/Origin{i}", "Xform", translation=origin)
    # -- Balls
    cfg = RigidObjectCfg(
        prim_path="/World/Origin[^/]+/ball",
        spawn=sim_utils.SphereCfg(
            radius=0.25,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.5),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
        ),
    )
    balls = RigidObject(cfg, sim)
    # -- Sensors
    ray_caster = define_sensor(sim)

    # return the scene information
    scene_entities = {"balls": balls, "ray_caster": ray_caster}
    return scene_entities


def run_simulator(sim: sim_utils.SimulationContext, scene_entities: dict, scene: "InteractiveScene") -> None:
    """Run the simulator."""
    # Extract scene_entities for simplified notation
    ray_caster: RayCaster = scene_entities["ray_caster"]
    balls: RigidObject = scene_entities["balls"]

    # define an initial position of the sensor
    ball_default_pose = balls.data.default_root_pose.torch.clone()
    ball_default_pose[:, :3] = torch.rand_like(ball_default_pose[:, :3]) * 10
    ball_default_vel = balls.data.default_root_vel.torch.clone()

    # Define simulation stepping
    sim_dt = sim.get_physics_dt()
    # Create a counter for resetting the scene
    step_count = 0
    # Simulate physics
    while sim.is_running():
        # Reset the scene
        if step_count % 250 == 0:
            # reset the balls
            balls.write_root_pose_to_sim_index(root_pose=ball_default_pose)
            balls.write_root_velocity_to_sim_index(root_velocity=ball_default_vel)
            # reset the sensor
            ray_caster.reset()
            # reset the counter
            step_count = 0
        # Step simulation
        sim.step()
        # Update the ray-caster
        with Timer(
            f"Ray-caster update with {4} x {ray_caster.num_rays} rays with max height of"
            f" {torch.max(ray_caster.data.pos_w.torch).item():.2f}",
            synchronize="both",
            device=sim.device,
        ):
            ray_caster.update(dt=sim_dt, force_recompute=True)
        # Update the scene's sensors, such as the RTX camera that the newton_rtx viewer displays
        scene.update(sim_dt)
        # Update counter
        step_count += 1


def main():
    """Main function."""
    # Configure the simulation
    sim_cfg = sim_utils.SimulationCfg(
        physics=OvPhysxCfg(),
    )
    # Launch the simulator runtime that the configuration needs
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
    scene_cfg.world = AssetBaseCfg(prim_path="/World")
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        # Initialize the simulation context
        sim = sim_utils.SimulationContext(sim_cfg)
        # Set main camera
        sim.set_camera_view([0.0, 15.0, 15.0], [0.0, 0.0, -2.5])
        # Design scene
        scene_entities = design_scene(sim)
        # Play simulator
        scene = instantiate(scene_cfg, sim)
        sim.reset()
        # Now we are ready!
        print("[INFO]: Setup complete...")
        # Run simulator
        run_simulator(sim=sim, scene_entities=scene_entities, scene=scene)
        del scene


if __name__ == "__main__":
    # run the main function
    main()
