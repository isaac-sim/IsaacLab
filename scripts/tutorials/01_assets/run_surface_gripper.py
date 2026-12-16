# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""This script demonstrates how to spawn a pick-and-place robot equipped with a surface gripper and interact with it.

.. code-block:: bash

    # Usage
    uv run python scripts/tutorials/01_assets/run_surface_gripper.py

"""

"""Parse the command-line arguments first."""

import argparse
from contextlib import closing
from types import SimpleNamespace

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import clone

# add argparse arguments
parser = argparse.ArgumentParser(description="Tutorial on spawning and interacting with a Surface Gripper.")
# append simulation launcher cli args
add_launcher_args(parser)
# tutorials should open the Newton visualizer by default
parser.set_defaults(visualizer=["newton"])
# parse the arguments
args_cli = parser.parse_args()

"""Rest everything follows."""

import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, AssetBaseCfg, RigidObject, RigidObjectCfg, SurfaceGripper, SurfaceGripperCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext

##
# Pre-defined configs
##
from isaaclab_assets import PICK_AND_PLACE_CFG  # isort:skip


def design_scene() -> InteractiveSceneCfg:
    """Designs the scene."""
    # Clone two environments, each with its own robot, 5.5 m apart
    scene_cfg = InteractiveSceneCfg(num_envs=2, env_spacing=5.5)
    # Ground-plane
    scene_cfg.ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    # Lights
    scene_cfg.light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    # Articulation: First we define the robot config
    scene_cfg.robot = clone(PICK_AND_PLACE_CFG)
    # Park the gripper over a box beside the robot's center wall, and let it rest on the box
    scene_cfg.robot.init_state.joint_pos = {"x_axis": 0.0, "y_axis": -1.0, "z_axis": -0.8}
    # A box below each gripper for its suction cups to grab
    scene_cfg.cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.4, 0.4, 0.4),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.2),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.0, 0.8)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -1.0, 0.2)),
    )

    # Surface Gripper: Next we define the surface gripper config
    surface_gripper_cfg = SurfaceGripperCfg()
    # We need to tell the gripper which surface-gripper prim of the robot to use
    surface_gripper_cfg.prim_path = "{ENV_REGEX_NS}/Robot/picker_head/SurfaceGripper"
    # We can then restrict which bodies the gripper may grab; by default it grabs any single-box body
    surface_gripper_cfg.target_prim_path = "{ENV_REGEX_NS}/Cube"
    scene_cfg.surface_gripper = surface_gripper_cfg
    return scene_cfg


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    """Runs the simulation loop."""
    # Extract scene entities
    robot: Articulation = scene["robot"]
    cube: RigidObject = scene["cube"]
    surface_gripper: SurfaceGripper = scene["surface_gripper"]

    # Define simulation stepping
    sim_dt = sim.get_physics_dt()
    count = 0
    # Simulation loop
    while sim.is_running():
        # Reset
        if count % 500 == 0:
            # reset counter
            count = 0
            # reset the scene entities
            # root state
            # we offset the root state by the origin since the states are written in simulation world frame
            # if this is not done, then the robots will be spawned at the (0, 0, 0) of the simulation world
            root_pose = robot.data.default_root_pose.torch.clone()
            root_pose[:, :3] += scene.env_origins
            robot.write_root_pose_to_sim_index(root_pose=root_pose)
            root_vel = robot.data.default_root_vel.torch.clone()
            robot.write_root_velocity_to_sim_index(root_velocity=root_vel)
            # set joint positions with some noise
            joint_pos, joint_vel = (
                robot.data.default_joint_pos.torch.clone(),
                robot.data.default_joint_vel.torch.clone(),
            )
            joint_pos += torch.rand_like(joint_pos) * 0.1
            robot.write_joint_position_to_sim_index(position=joint_pos)
            robot.write_joint_velocity_to_sim_index(velocity=joint_vel)
            # clear internal buffers
            robot.reset()
            print("[INFO]: Resetting robot state...")
            # Opens the gripper and makes sure the gripper is in the open state
            surface_gripper.reset()
            print("[INFO]: Resetting gripper state...")
            # put the released cube back under the gripper
            cube_pose = cube.data.default_root_pose.torch.clone()
            cube_pose[:, :3] += scene.env_origins
            cube.write_root_pose_to_sim_index(root_pose=cube_pose)
            cube.write_root_velocity_to_sim_index(root_velocity=cube.data.default_root_vel.torch.clone())
            cube.reset()

        # Sample a random command between -1 and 1.
        gripper_commands = torch.rand(surface_gripper.num_instances, device=sim.device) * 2.0 - 1.0
        # The gripper behavior is as follows:
        # -1 < command < -0.3 --> Gripper is Opening
        # -0.3 < command < 0.3 --> Gripper is Idle
        # 0.3 < command < 1 --> Gripper is Closing
        print(f"[INFO]: Gripper commands: {gripper_commands}")
        mapped_commands = [
            "Opening" if command < -0.3 else "Closing" if command > 0.3 else "Idle" for command in gripper_commands
        ]
        print(f"[INFO]: Mapped commands: {mapped_commands}")
        # Set the gripper command
        surface_gripper.set_grippers_command(gripper_commands)
        # Write data to sim
        surface_gripper.write_data_to_sim()
        # Perform step
        sim.step()
        # Increment counter
        count += 1
        # Read the gripper state from the simulation
        scene.update(sim_dt)
        # Read the gripper state from the buffer
        surface_gripper_state = surface_gripper.state
        # The gripper state is a list of integers that can be mapped to the following:
        # -1 --> Open
        # 0 --> Closing
        # 1 --> Closed
        # Print the gripper state
        print(f"[INFO]: Gripper state: {surface_gripper_state}")
        mapped_commands = [
            "Open" if state == -1 else "Closing" if state == 0 else "Closed"
            for state in wp.to_torch(surface_gripper_state).tolist()
        ]
        print(f"[INFO]: Mapped commands: {mapped_commands}")


def main():
    """Main function."""
    # Configure the simulation
    sim_cfg = sim_utils.SimulationCfg()
    scene_cfg = design_scene()
    # Launch the simulator runtime that the configuration needs
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        # Initialize the simulation context
        sim = SimulationContext(sim_cfg)
        # Set main camera
        sim.set_camera_view([2.75, 7.5, 10.0], [2.75, 0.0, 0.0])
        # Design scene; closing it releases the gripper before the simulation is destroyed
        with closing(InteractiveScene(scene_cfg, sim)) as scene:
            # Play the simulator
            sim.reset()
            # Now we are ready!
            print("[INFO]: Setup complete...")
            # Run the simulator
            run_simulator(sim, scene)


if __name__ == "__main__":
    # run the main function
    main()
