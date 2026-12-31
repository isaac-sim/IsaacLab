# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ALOHA over a cluttered table: two arms and 20 loose props with convex-decomposed colliders, seen by an RGB camera.

The scene is the ``aloha_clutter`` benchmark of MuJoCo Warp. It measures contact-rich physics and rendering, so the
task has no rewards.
"""

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.renderers import NewtonOptixRendererCfg, NewtonWarpRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ExposureCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from isaaclab_tasks.utils import PresetCfg
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

IMAGE_SIZE = 64
TABLE_HEIGHT = 0.75


def arm(side: str) -> ArticulationCfg:
    return ArticulationCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Aloha/Geometry/{side}_base_link",
        spawn=None,
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                ".*_shoulder": -0.96,
                ".*_elbow": 1.16,
                ".*_wrist_angle": -0.3,
                ".*_finger": 0.0084,
                ".*_(waist|forearm_roll|wrist_rotate)": 0.0,
            }
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=[".*_(waist|shoulder|elbow|forearm_roll|wrist_angle|wrist_rotate)"],
                stiffness={
                    ".*_waist": 43.0,
                    ".*_shoulder": 265.0,
                    ".*_elbow": 227.0,
                    ".*_forearm_roll": 78.0,
                    ".*_wrist_angle": 37.0,
                    ".*_wrist_rotate": 10.4,
                },
                damping=0.0,
            ),
            "gripper": ImplicitActuatorCfg(joint_names_expr=[f"{side}_left_finger"], stiffness=2000.0, damping=124.0),
            # An equality constraint moves the other finger.
            "passive_finger": ImplicitActuatorCfg(
                joint_names_expr=[f"{side}_right_finger"], stiffness=0.0, damping=0.0
            ),
        },
    )


def prop(name: str, pos: tuple[float, float, float], rot: tuple[float, float, float, float]) -> RigidObjectCfg:
    """A prop at a settled pose [m] relative to the table top."""
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Aloha/Geometry/{name}",
        spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(pos[0], pos[1], pos[2] + TABLE_HEIGHT), rot=rot),
    )


@configclass
class AlohaClutterSceneCfg(InteractiveSceneCfg):
    aloha = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Aloha",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Environments/AlohaClutter/aloha_clutter.usda",
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, TABLE_HEIGHT)),
    )
    left_arm: ArticulationCfg = arm("left")
    right_arm: ArticulationCfg = arm("right")
    banana_0 = prop("banana_0", (-0.10414, 0.06497, 0.02176), (-0.00814, -0.19006, 0.00197, 0.98174))
    usb_drive_0 = prop("usb_drive_0", (-0.34534, 0.10959, 0.03984), (-0.47766, -0.18706, -0.76916, 0.38111))
    mug_0 = prop("mug_0", (0.2624, 0.20471, 0.00235), (0.00031, -0.00196, 0.19304, 0.98119))
    scissors_0 = prop("scissors_0", (0.37193, 0.24071, 0.0055), (0.00217, -0.12681, 0.02629, 0.99158))
    screwdriver_0 = prop("screwdriver_0", (-0.39408, 0.14051, 0.03086), (0.54659, 0.67207, 0.36899, 0.33677))
    plate_0 = prop("plate_0", (-0.11986, 0.04665, 0.00627), (-0.00019, -0.00104, 0.0479, 0.99885))
    bowl_0 = prop("bowl_0", (0.1442, 0.0999, 0.01731), (0.18636, -0.16209, -0.42709, -0.86982))
    magnifying_glass_0 = prop("magnifying_glass_0", (0.20002, 0.20192, 0.08996), (-0.43203, 0.16639, -0.88063, 0.10076))
    mug_1 = prop("mug_1", (-0.31074, 0.10539, 0.00235), (-0.00024, -0.00182, -0.0328, 0.99946))
    banana_1 = prop("banana_1", (0.01542, -0.29878, 0.08804), (-0.0596, 0.61104, -0.06063, 0.78702))
    usb_drive_1 = prop("usb_drive_1", (0.10793, 0.29526, 0.0014), (-0.00517, 0.00327, 0.11025, 0.99389))
    plate_1 = prop("plate_1", (0.18821, 0.04975, 0.00624), (0.00017, -0.00103, 0.35689, 0.93415))
    magnifying_glass_1 = prop("magnifying_glass_1", (-0.30916, -0.2263, 0.00113), (-0.00102, 0.00547, -5e-05, 0.99999))
    banana_2 = prop("banana_2", (-0.10974, -0.2478, 0.00267), (-0.00085, -0.00259, 0.1873, 0.9823))
    screwdriver_1 = prop("screwdriver_1", (0.28168, 0.16592, 0.16017), (-0.55501, -0.63958, 0.51741, -0.12328))
    mug_2 = prop("mug_2", (0.01305, -0.25817, 0.00235), (-0.0014, -0.00047, -0.81964, 0.57288))
    scissors_1 = prop("scissors_1", (-0.07502, 0.27468, 0.00351), (0.02151, 0.00361, -0.84974, -0.52675))
    bowl_1 = prop("bowl_1", (0.14172, 0.00641, 0.01195), (-0.33808, 0.16715, 0.17976, 0.90854))
    banana_3 = prop("banana_3", (-0.16124, 0.02231, 0.01668), (0.04557, 0.08146, -0.21438, -0.97228))
    usb_drive_2 = prop("usb_drive_2", (-0.31612, 0.12335, 0.04492), (-0.48403, 0.66724, -0.07105, -0.56166))
    camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        # Looks at the table from the front, 33 degrees down.
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, -1.25, 1.6), rot=(-0.20189, 0.20189, 0.67767, 0.67767), convention="world"
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.05, 10.0)),
        width=IMAGE_SIZE,
        height=IMAGE_SIZE,
        background_color=(0.93, 0.93, 0.93),
        exposure=ExposureCfg(mode="neutral"),
        renderer_cfg=MultiBackendRendererCfg(
            newton_warp=NewtonWarpRendererCfg(enable_shadows=True),
            newton_optix=NewtonOptixRendererCfg(enable_shadows=True),
            default=NewtonWarpRendererCfg(enable_shadows=True),
        ),
    )
    dome_light = AssetBaseCfg(prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(intensity=0.5))
    distant_light = AssetBaseCfg(
        prim_path="/World/DistantLight",
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.3251, 0.3251, 0.0, 0.8881)),
        spawn=sim_utils.DistantLightCfg(intensity=1.5),
    )


@configclass
class AlohaClutterPhysicsCfg(PresetCfg):
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            integrator="implicitfast",
            cone="elliptic",
            impratio=10.0,
            njmax=640,
            nconmax=448,
        ),
    )
    default: NewtonCfg = newton_mjwarp


scene = mdp2.Entity("scene")
camera = mdp2.Entity("camera")
ARMS = {side: mdp2.Entity(f"{side}_arm") for side in ("left", "right")}
PROPS = [name for name, value in vars(AlohaClutterSceneCfg()).items() if isinstance(value, RigidObjectCfg)]


def reset_prop(name: str) -> mdp2.Event:
    entity = mdp2.Entity(name)
    return mdp2.Event(
        mdp.reset_root_state_uniform,
        inputs={
            "default_root_pose": entity.default_root_pose,
            "default_root_vel": entity.default_root_vel,
            "env_origins": scene.env_origins,
        },
        outputs={"root_link_pose_w": entity.root_link_pose_w, "root_com_vel_w": entity.root_com_vel_w},
        params={"pose_range": ((0.0, 0.0),) * 6, "velocity_range": ((0.0, 0.0),) * 6},
    )


def arm_action(side: str) -> mdp2.DirectAction:
    entity = ARMS[side]
    joints = entity.joints(f"{side}_(waist|shoulder|elbow|forearm_roll|wrist_angle|wrist_rotate)")
    return mdp2.DirectAction(entity.joint_pos_target, subset=joints, scale=0.5, offset=entity.default_joint_pos)


def gripper_action(side: str) -> mdp2.DirectAction:
    """From closed at -1 to open at 1."""
    entity = ARMS[side]
    joints = entity.joints(f"{side}_left_finger")
    return mdp2.DirectAction(entity.joint_pos_target, subset=joints, scale=0.0175, offset=0.0195, clip=(0.002, 0.037))


@configclass
class ActionsCfg:
    left_arm = arm_action("left")
    left_gripper = gripper_action("left")
    right_arm = arm_action("right")
    right_gripper = gripper_action("right")


@configclass
class PolicyCfg:
    left_joint_pos = mdp.joint_pos_rel(ARMS["left"])
    left_joint_vel = mdp.joint_vel_rel(ARMS["left"])
    right_joint_pos = mdp.joint_pos_rel(ARMS["right"])
    right_joint_vel = mdp.joint_vel_rel(ARMS["right"])


@configclass
class ImageCfg(mdp2.ObservationGroup):
    rgb = mdp2.Observation(mdp.image_rgb, inputs={"image": camera.rgb}, params={"mean": (0.5, 0.5, 0.5)})
    shape = (3, IMAGE_SIZE, IMAGE_SIZE)


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()
    image: ImageCfg = ImageCfg()


@configclass
class TerminationsCfg:
    time_out = mdp2.TimeLimit(episode_length_s=10.0)


@configclass
class AlohaClutterTaskCfg(mdp2.TaskCfg):
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: dict[str, mdp2.Event] = {
        **{f"reset_{side}_arm": mdp.reset_joints(entity) for side, entity in ARMS.items()},
        **{f"reset_{name}": reset_prop(name) for name in PROPS},
    }


@configclass
class AlohaClutterEnvCfg(MDP2RLEnvCfg):
    """Two ALOHA arms and 20 props at 50 Hz control and 500 Hz physics."""

    scene: AlohaClutterSceneCfg = AlohaClutterSceneCfg(num_envs=2048, env_spacing=3.0)
    task: AlohaClutterTaskCfg = AlohaClutterTaskCfg()
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=1 / 500, render_interval=10, physics=AlohaClutterPhysicsCfg()
    )
    decimation: int = 10
