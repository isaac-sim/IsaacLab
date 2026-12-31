# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import MISSING

from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR


@configclass
class CuroboPlannerCfg:
    """Robot and world inputs shared by one SkillGen generation job."""

    class_type: str = "{DIR}.curobo_planner:create_motion_planners"

    robot_config_file: str = MISSING
    """Robot YAML path, absolute or relative to cuRobo's robot configuration directory."""

    urdf_path: str | None = None
    """Override the URDF from the robot YAML with a local or remote asset."""

    table_height_offset: float | None = None
    """Vertical adjustment for the stacking table, in meters. None keeps the original world."""

    robot_name: str = ""
    """Robot name for visualization and identification."""

    ee_link_name: str | None = None
    """End-effector link name (auto-detected from robot config if None)."""

    # Gripper configuration
    gripper_joint_names: list[str] = []
    """Names of gripper joints."""

    gripper_open_positions: dict[str, float] = {}
    """Open gripper positions for cuRobo to update spheres"""

    gripper_closed_positions: dict[str, float] = {}
    """Closed gripper positions for cuRobo to update spheres"""

    # Hand link configuration (for contact planning)
    hand_link_names: list[str] = []
    """Names of hand/finger links to disable during contact planning."""

    # Attachment configuration
    attached_object_link_name: str = "attached_object"
    """Name of the link used for attaching objects."""

    # World configuration
    world_config_file: str = "collision_table.yml"
    """CuRobo world configuration file (without path)."""

    # Static objects to not update in the world model
    static_objects: list[str] = []
    """Names of static objects to not update in the world model."""

    # Optional prim path configuration
    robot_prim_path: str | None = None
    """Absolute USD prim path to the robot root for world extraction; None derives it from environment root."""

    world_ignore_substrings: list[str] | None = None
    """List of substring patterns to ignore when extracting world obstacles
    (e.g., default ground plane, debug prims).
    """

    # Motion planning parameters
    collision_checker_type: str = "MESH"
    """Type of collision checker to use."""

    num_trajopt_seeds: int = 12
    """Number of seeds for trajectory optimization."""

    num_graph_seeds: int = 12
    """Number of seeds for graph search."""

    interpolation_dt: float = 0.05
    """Time step for interpolating waypoints."""

    collision_cache_size: dict[str, int] = {"obb": 150, "mesh": 150}
    """Cache sizes for different collision types."""

    trajopt_tsteps: int = 32
    """Number of trajectory optimization time steps."""

    collision_activation_distance: float = 0.0
    """Distance at which collision constraints are activated."""

    approach_distance: float = 0.05
    """Distance to approach at the end of the plan."""

    retreat_distance: float = 0.05
    """Distance to retreat at the start of the plan."""

    grasp_gripper_open_val: float = 0.04
    """Gripper joint value when considered open for grasp detection."""

    # Planning configuration
    enable_graph: bool = True
    """Whether to enable graph-based planning."""

    enable_graph_attempt: int = 5
    """Number of graph planning attempts."""

    max_planning_attempts: int = 15
    """Maximum number of planning attempts."""

    enable_finetune_trajopt: bool = True
    """Whether to enable trajectory optimization fine-tuning."""

    time_dilation_factor: float = 1.0
    """Time dilation factor for planning."""

    surface_sphere_radius: float = 0.005
    """Radius of surface spheres for collision checking."""

    # Debug and visualization
    n_repeat: int | None = None
    """Number of times to repeat final waypoint for stabilization. If None, no repetition."""

    motion_step_size: float | None = None
    """Step size (in radians) for retiming motion plans. If None, no retiming."""

    visualize_spheres: bool = False
    """Visualize robot collision spheres. Note: only works for env 0."""

    visualize_plan: bool = False
    """Visualize motion plan in Rerun. Note: only works for env 0."""

    debug_planner: bool = False
    """Enable detailed motion planning debug information."""

    sphere_update_freq: int = 5
    """Frequency to update sphere visualization, specified in number of frames."""

    motion_noise_scale: float = 0.0
    """Scale of Gaussian noise to add to the planned waypoints. Defaults to 0.0 (no noise)."""

    # Collision sphere configuration
    collision_spheres_file: str | None = None
    """Collision spheres configuration file (auto-detected if None)."""

    extra_collision_spheres: dict[str, int] = {"attached_object": 100}
    """Extra collision spheres for attached objects."""

    position_threshold: float = 0.005
    """Position threshold for motion planning."""

    rotation_threshold: float = 0.05
    """Rotation threshold for motion planning."""

    cuda_device: int | None = 0
    """Preferred CUDA device index; None uses torch.cuda.current_device() (respects CUDA_VISIBLE_DEVICES)."""


FRANKA_PLANNER = CuroboPlannerCfg(
    robot_config_file="franka.yml",
    urdf_path=f"{ISAACLAB_NUCLEUS_DIR}/Controllers/SkillGenAssets/FrankaPanda/franka_panda.urdf",
    robot_name="franka",
    gripper_joint_names=["panda_finger_joint1", "panda_finger_joint2"],
    gripper_open_positions={"panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04},
    gripper_closed_positions={"panda_finger_joint1": 0.023, "panda_finger_joint2": 0.023},
    hand_link_names=["panda_leftfinger", "panda_rightfinger", "panda_hand"],
    collision_spheres_file="spheres/franka_mesh.yml",
    approach_distance=0.0,
    retreat_distance=0.0,
    max_planning_attempts=1,
    time_dilation_factor=0.6,
    motion_noise_scale=0.02,
    world_ignore_substrings=["/World/defaultGroundPlane", "/curobo"],
)

FRANKA_STACK_PLANNER = replace(
    FRANKA_PLANNER,
    static_objects=["table"],
    table_height_offset=-0.02,
    collision_activation_distance=0.01,
    approach_distance=0.05,
    retreat_distance=0.05,
    surface_sphere_radius=0.01,
)
