# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SO-101 bindings for the shared state-based lift task."""

from isaaclab_isaacsim.sim.spawners.materials import PhysxRigidBodyMaterialCfg
from isaaclab_newton.physics import KaminoPADMMSolverCfg, NewtonCfg
from isaaclab_newton.sim.schemas import MujocoCollisionCfg, NewtonCollisionCfg

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.physics import PhysxAutoCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import MassCfg, UsdPhysicsCollisionCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.utils import PresetCfg, preset

from isaaclab_assets.robots.so101 import SO101_CFG

from ... import lift_env_cfg as lift
from ... import mdp

FINGERTIP_LIST = ["gripper", "moving_jaw_so101_v1"]
"""Static and moving finger bodies of the SO-101 gripper."""

THUMB_SENSOR = "gripper_object_s"
"""Object contact with the static finger."""

FINGER_SENSORS = ["moving_jaw_so101_v1_object_s"]
"""Object contact with the moving finger."""

GRASP_CENTER_OFFSET = (0.0071, -0.0002, -0.110)
"""Center of the cube held between the jaws, in the ``gripper`` body frame [m].

Measured in simulation; the asset's ``gripperframe`` prim lies on the static jaw face, 1.5 cm off this center.
"""

PREGRASP_OFFSET = (0.0101, -0.0002, -0.110)
"""Cube center of a pre-grasp in the ``gripper`` body frame [m]: the grasp center, 3 mm clear of the static jaw."""

PREGRASP_JAW_OPENING = 0.26
"""Jaw angle of a pre-grasp [rad], just wider than the cube, which the closed jaw holds at about 0.2 rad."""

ARM_JOINTS = ["shoulder_.*", "elbow_flex", "wrist_.*"]
"""The five arm joints, excluding the gripper jaw."""

CUBE_CFG = replace(
    lift.ObjectCfg().cube,
    size=(0.03, 0.03, 0.03),
    mass_props=MassCfg(mass=0.05),
    activate_contact_sensors=True,
    # The shared cube's 2.5 kN/m compliant contact lets a gripping jaw sink 1-2 cm into this 3 cm cube, and the
    # rotating jaw then squeezes it out. Newton reads this stiffness as the shape's contact ``ke`` as well.
    physics_material=PhysxRigidBodyMaterialCfg(
        static_friction=0.5, compliant_contact_stiffness=1.0e5, compliant_contact_damping=100.0
    ),
    collision_props=[
        UsdPhysicsCollisionCfg(),
        MujocoCollisionCfg(priority=1, solref=(0.01, 1.0)),
    ],
)
"""The 3 cm, 50 g cube, with contact stiff enough for the jaw to hold it."""


@configclass
class SO101PhysicsCfg(PresetCfg):
    """Lift physics presets for the SO-101: Newton MJWarp, Steel and Kamino, and OvPhysX."""

    # Isaac Sim PhysX is not offered: omni.physx.tensors resolves the contact filter
    # ``env_*/Robot/gripper`` to both the gripper link and the ``/Robot/joints/gripper`` joint,
    # so the static-jaw contact sensor cannot be created. OvPhysX does not have this defect.

    ovphysx = lift.PhysicsCfg().ovphysx
    # Pyramidal friction cones at unit impedance ratio let a held cube slip out of the rotating jaw.
    newton_mjwarp = replace(
        lift.PhysicsCfg().newton_mjwarp,
        solver_cfg=replace(lift.PhysicsCfg().newton_mjwarp.solver_cfg, cone="elliptic", impratio=100.0),
    )
    # The rotating jaw pinches the cube between non-parallel faces, whose depenetration pushes the
    # cube along the faces; point friction lets it slide out, persistent friction patches hold it.
    # The jaw colliders yield more contact rows than the Franka hand, overflowing 192 in training.
    newton_steel = replace(
        lift.PhysicsCfg().newton_steel,
        solver_cfg=replace(
            lift.PhysicsCfg().newton_steel.solver_cfg, friction_anchor_beta=0.2, articulation_constraint_max=256
        ),
    )
    newton_kamino = NewtonCfg(solver_cfg=KaminoPADMMSolverCfg(max_contacts_per_world=64))
    physx = PhysxAutoCfg(ovphysx=ovphysx)
    default = newton_mjwarp


@configclass
class SO101SceneCfg(lift.SceneCfg):
    """Table-mounted SO-101 and a 3 cm, 50 g cube within its grasp envelope."""

    robot: ArticulationCfg = replace(
        SO101_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=replace(
            SO101_CFG.spawn,
            # The jaw collision override below edits colliders that are instance proxies otherwise.
            make_uninstanceable=True,
            collision_props={
                "/(gripper|moving_jaw_so101_v1)/collisions/.*": [NewtonCollisionCfg(contact_margin=0.0015)],
            },
            variants={
                "Robot": "robot",
                "Sensor": "sensors",
                "Physics": preset(default="physics", physx="physx", ovphysx="physx"),
            },
        ),
        # The USD drive saturates the jaw at its 3.35 N m effort limit on a 0.03 rad error and squeezes the
        # cube out; a softer jaw drive holds it. The arm keeps the system-identified USD gains.
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=ARM_JOINTS, stiffness=None, damping=None),
            "gripper": ImplicitActuatorCfg(joint_names_expr=["gripper"], stiffness=20.0, damping=1.0),
        },
        init_state=replace(
            SO101_CFG.init_state,
            # The clamp foot sits 3.008 cm above the asset root, so the foot rests on the z=0.255 m tabletop.
            pos=(-0.16, 0.2, 0.22492),
            rot=(0.0, 0.0, -0.70710678, 0.70710678),
        ),
    )
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=CUBE_CFG,
        # Two millimeters of table clearance before settling.
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.43, 0.2, 0.272)),
    )

    def __post_init__(self):
        super().__post_init__()
        for link_name in FINGERTIP_LIST:
            # Object-side filtering supports the static and moving jaws on both PhysX and Newton.
            setattr(
                self,
                f"{link_name}_object_s",
                ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Object",
                    filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Robot/{link_name}"],
                ),
            )


@configclass
class StateObservationCfg(lift.ObservationsCfg):
    """Shared root-frame state, contact forces and object point clouds with history."""

    def __post_init__(self):
        super().__post_init__()
        self.proprio.contact = ObsTerm(
            func=mdp.fingers_contact_force_b,
            params={"contact_sensor_names": [THUMB_SENSOR, *FINGER_SENSORS]},
            # Sensors measure force on the object; report the opposing force on each finger.
            scale=-1.0,
            clip=(-20.0, 20.0),
        )
        self.proprio.hand_tips_state_b.params["body_asset_cfg"].body_names = FINGERTIP_LIST


@configclass
class SO101RelJointPosActionCfg:
    """Relative position targets for the five arm joints and the moving jaw."""

    action = mdp.RelativeJointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.1)


@configclass
class SO101RewardCfg(lift.RewardsCfg):
    """Shared lift rewards gated by contact with both SO-101 fingers."""

    good_finger_contact = RewTerm(
        func=mdp.contacts,
        weight=0.75,
        params={"threshold": 0.01, "thumb_name": THUMB_SENSOR, "finger_names": FINGER_SENSORS},
    )
    contact_count = RewTerm(
        func=mdp.contact_count,
        weight=0.1,
        params={"threshold": 0.01, "sensor_names": [THUMB_SENSOR, *FINGER_SENSORS]},
    )

    def __post_init__(self):
        super().__post_init__()
        # Both jaw body origins sit 8-10 cm from the grasp point, so reaching is measured from the
        # gripper's grasp point instead, with a kernel scaled to the SO-101's 0.1-0.2 m reach distances.
        self.fingers_to_object.params["asset_cfg"] = SceneEntityCfg("robot", body_names="gripper")
        self.fingers_to_object.params["body_offsets"] = [GRASP_CENTER_OFFSET]
        self.fingers_to_object.params["std"] = 0.1
        # The small jaws rarely touch the cube under random actions, so reaching is paid in full before
        # contact and weighted to outweigh the action penalty while the policy is still exploring.
        self.fingers_to_object.params["no_contact_scale"] = 1.0
        self.fingers_to_object.weight = 0.5
        for term in (self.fingers_to_object, self.position_tracking, self.orientation_tracking, self.success):
            if term is not None:
                term.params["thumb_name"] = THUMB_SENSOR
                term.params["finger_names"] = FINGER_SENSORS


@configclass
class SO101EventCfg(lift.EventCfg):
    """Shared randomization and reset bank adapted to the small arm and cube."""

    def __post_init__(self):
        super().__post_init__()
        # Scale the small cube's own inertia instead of adding an absolute inertia for larger objects.
        self.object_physics_inertia.params["inertia_distribution_params"] = (0.8, 1.2)
        self.object_physics_inertia.params["operation"] = "scale"
        reset = self.conditional_reset.params
        terms = reset["terms"]
        terms["reset_robot_joints"].params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=["shoulder_.*", "elbow_flex", "wrist_flex", "gripper"]
        )
        terms["reset_robot_wrist_joint"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names="wrist_roll")
        terms["reset_robot_wrist_joint"].params["position_range"] = (-0.5, 0.5)
        terms["reset_object"].params["pose_range"] = {
            "x": (-0.025, 0.025),
            "y": (-0.025, 0.025),
            "z": (0.0, 0.10),
            "yaw": (-0.785398, 0.785398),
        }
        # As in the Franka lift, most episodes start with the cube between open jaws: random exploration
        # rarely closes the small jaw on the cube. The term must stay last; it reads the posed gripper.
        pregrasp = terms.pop("reset_object_to_target")
        terms["reset_object_to_target"] = pregrasp
        pregrasp.func = mdp.reset_to_grasp
        pregrasp.params.pop("velocity_range")
        pregrasp.params.update(
            probability=0.75,
            target_cfg=SceneEntityCfg("robot", body_names="gripper"),
            gripper_cfg=SceneEntityCfg("robot", joint_names="gripper"),
            pose_range={axis: (center - 0.002, center + 0.002) for axis, center in zip("xyz", PREGRASP_OFFSET)},
            grasp_configs=[(CUBE_CFG, PREGRASP_JAW_OPENING, (0.0, 0.0, 0.0, 1.0))],
        )
        # Farthest-point thinning discards valid near-grasp starts.
        reset["diversity_feature"] = None
        table_clearance = reset["valid_criteria"]["robot_table_clearance"]
        # The clamp/base is mounted on the table and is excluded from moving-link clearance.
        table_clearance.body_names = ["shoulder", "upper_arm", "lower_arm", "wrist", *FINGERTIP_LIST]
        # The shared 2 cm margin is sized for larger arms; the SO-101 grasps a 3 cm cube near the table.
        table_clearance.min_clearance = 0.001


@configclass
class SO101MixinCfg:
    """Robot-specific bindings for the shared lift environment."""

    scene: SO101SceneCfg = SO101SceneCfg(num_envs=4096, env_spacing=2.0)
    observations: StateObservationCfg = StateObservationCfg()
    actions: SO101RelJointPosActionCfg = SO101RelJointPosActionCfg()
    rewards: SO101RewardCfg = SO101RewardCfg()
    events: SO101EventCfg = SO101EventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.sim.physics = SO101PhysicsCfg()
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(-0.8, -0.25, 0.6), lookat=(-0.29, 0.2, 0.33))
        self.commands.object_pose.ranges.pos_x = (-0.025, 0.025)
        self.commands.object_pose.ranges.pos_y = (-0.295, -0.245)
        self.commands.object_pose.ranges.pos_z = (0.15, 0.20)
        # Resets place the cube on the 0.255 m tabletop, so the floor stays below it at every difficulty:
        # the shared out-of-bound curriculum, which starts above the tabletop, is disabled.
        self.terminations.object_out_of_bound.params["in_bound_range"] = {
            "x": (-0.65, 0.25),
            "y": (-0.25, 0.65),
            "z": (0.20, 0.75),
        }
        if self.curriculum is not None:
            self.curriculum.oob_adr = None
        # Jaw velocity spikes on contact are expected; reserve the abnormal-state termination for the arm.
        self.terminations.abnormal_robot.func = mdp.abnormal_robot_state
        self.terminations.abnormal_robot.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=ARM_JOINTS)


@configclass
class SO101LiftEnvCfg(SO101MixinCfg, lift.LiftEnvCfg):
    """Lift a small cube using the shared state observations, reset bank and gravity ADR.

    The reset bank rejects intersecting robot/object/table proposals. Before rejection and bank
    sampling, 75% of object proposals are aligned pre-grasps between the open jaws; the remainder
    occupy a 5 cm tabletop square with up to 10 cm of vertical offset. Evaluation uses this mixed
    bank, rather than measuring tabletop-only picks. Set
    ``events.conditional_reset.params.terms.reset_object_to_target.params.probability=0`` and
    ``events.conditional_reset.params.terms.reset_object.params.pose_range.z=[0,0]`` before
    initialization for tabletop-only evaluation proposals.

    Both finger contacts gate the shared position-progress and success rewards. The sticky
    success flag records reaching at least one command during an episode; it does not establish
    success at every resampled command.

    Physics backends: Newton MJWarp (default), Steel and Kamino, and OvPhysX. Isaac Sim PhysX is not
    offered, see :class:`SO101PhysicsCfg`.
    """
