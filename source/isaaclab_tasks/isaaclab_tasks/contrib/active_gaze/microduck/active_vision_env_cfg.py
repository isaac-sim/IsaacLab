# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What the MicroDuck active-vision tasks share: a robot that is told which household object to reach, sees through
a foveated camera on its head, and decides where to walk and where to look.

The policy has five actions: a (vx, vy, wz) velocity command to the frozen walking policy of
``IsaacContrib-Velocity-Flat-MicroDuck``, and a (tilt, pan) step of the camera's gaze. The gaze is hybrid: the retina
turns at once and the head follows. The retina's image reaches the policy as the patch tokens of a frozen foveated
DINOv3. An episode ends when the robot touches any object, and pays only for the one it was told to reach. Nothing
rewards where the robot looks.

A task adds the scene's surroundings, the reset event that places the objects, and a reward for approaching the
target.
"""

import math
from dataclasses import MISSING

from isaaclab_fovi import mdp as fovi_mdp
from isaaclab_fovi.sensors import FoveatedCameraCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.contrib.microduck.flat_env_cfg import EventsCfg as WalkerEventsCfg
from isaaclab_tasks.contrib.microduck.flat_env_cfg import MicroDuckSceneCfg, MicroDuckVelocityFlatEnvCfg
from isaaclab_tasks.contrib.microduck.flat_env_cfg import TerminationsCfg as WalkerTerminationsCfg
from isaaclab_tasks.utils import preset

from . import mdp

HEAD_BODY_PATH = "{ENV_REGEX_NS}/Robot/Geometry/trunk_base/neck/neck_pitch_1/yaw_roll_motion/jaw_soft"
"""Prim path of the head body that carries the camera."""

LENS_POS = (0.0155, -0.0000914, -0.0823)
"""Front centre of the head's lens in the head body's frame [m]."""

LENS_ROT = (0.0, 2**-0.5, 0.0, 2**-0.5)
"""Head-relative (x, y, z, w) camera rotation, world convention: the camera looks along the head body's -z."""

CAMERA_HORIZONTAL_FOV_DEG = 82.0
"""Horizontal field of view of the head camera [deg]. A placeholder: the real lens has not been measured."""

CAMERA_ASPECT = 16 / 9
"""Width over height of the head camera's image, as the robot's camera stream."""

RETINA_RES = 128
"""Retina samples across: the size of image the frozen DINOv3 encoder was trained on."""

ENCODER_EXIT_BLOCK = 5
"""Transformer block of the frozen DINOv3 whose tokens the policy reads, counted from 1, of 12."""

_HORIZONTAL_APERTURE = 20.955
_FOCAL_LENGTH = _HORIZONTAL_APERTURE / (2.0 * math.tan(math.radians(CAMERA_HORIZONTAL_FOV_DEG / 2.0)))

RETINA_FIELD_RADIUS_DEG = math.degrees(math.atan(_HORIZONTAL_APERTURE / CAMERA_ASPECT / (2.0 * _FOCAL_LENGTH)))
"""Radius of the retina's circular field [deg]: half the image's height, 26 deg, so the whole field is inside the
image when the gaze is on the camera's axis."""

WALKER_STEPS_PER_DECISION = 5
"""Steps of the walking policy, 20 ms each, in one step of the environment: the task policy decides at 10 Hz."""

GAZE_STEP_DEG = 1.64
"""Angle the gaze turns in one step of the walker at a full action [deg]: 8.2 deg per decision, 82 deg/s. The body
turns at up to 57 deg/s, so the eye can lead it."""

ROBOT_RADIUS = 0.07
"""Radius of the disc the robot is taken for when asking whether it touches an object [m]: the standing robot is
0.14 m long and 0.14 m wide. An episode ends when the disc touches an object's bounding box."""

DISTANCE_EDGES = (0.5, 1.1, 1.7, 2.3, 2.9, 3.5)
"""Edges of the five ranges of distance from the robot at which a reset state puts its object [m]."""

EPISODE_LENGTH_S = 30.0
"""Time a robot has [s]."""

START_SAMPLING = {
    # "uniform" draws every target kind and reset state alike: what an evaluation does.
    "sampling": "sgs",
    "history": 100,
    "target_success": 0.5,
    "concentration": 1.0,
    "temperature": 2.0,
}
"""How a reset event draws the starts of episodes; see
:class:`~isaaclab_tasks.contrib.active_gaze.microduck.mdp.ObjectResets`."""

APPROACH_WEIGHT = preset(default=5.0, sparse=0.0)
"""Weight of a task's ``approach`` reward. ``presets=sparse`` turns the term off, which leaves only the payments at
an episode's end."""

_HEAD_JOINTS = SceneEntityCfg("robot", joint_names=["head_yaw", "head_pitch"], preserve_order=True)


@configclass
class ActiveVisionSceneCfg(MicroDuckSceneCfg):
    """The walking task's scene with a sun that casts shadows, the foveated head camera, and the household objects."""

    # The Newton renderer takes a light's intensity as linear radiance, so 1 lights a white surface fully. The
    # walking task's dome light of 750 would wash the camera's image out to white.
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=0.3, color=(0.9, 0.95, 1.0))
    )
    sun = AssetBaseCfg(
        prim_path="/World/sun",
        spawn=sim_utils.DistantLightCfg(intensity=0.8, color=(1.0, 0.98, 0.95)),
        # Tilted 45 degrees from straight down.
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.2706, 0.2706, 0.0, 0.9239)),
    )
    head_camera = FoveatedCameraCfg(
        prim_path=f"{HEAD_BODY_PATH}/Eye",
        offset=FoveatedCameraCfg.OffsetCfg(pos=LENS_POS, rot=LENS_ROT, convention="world"),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=_FOCAL_LENGTH,
            horizontal_aperture=_HORIZONTAL_APERTURE,
            vertical_aperture=_HORIZONTAL_APERTURE / CAMERA_ASPECT,
            clipping_range=(0.01, 20.0),
        ),
        renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True),
        data_types=["rgb"],
        foveated_res=RETINA_RES,
        # Strong foveation: samples at an eccentricity of r deg are (1 + r) times as far apart as at the fixation.
        cmf_a_deg=1.0,
        # The retina's field is a circle that fits the image's short side. Samples that the gaze carries past the
        # image's edge see nothing.
        mask_to_sensor_fov=True,
    )
    # One of each kind in every environment. A reset event stands an episode's objects on the floor; the others
    # wait under it.
    objects = RigidObjectCollectionCfg(
        rigid_objects={
            name: RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/" + name,
                spawn=spawn,
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -5.0)),
            )
            for name, spawn in mdp.HOUSEHOLD_OBJECTS.items()
        }
    )


@configclass
class ActionsCfg:
    """Five actions: the walking policy's (vx, vy, wz) command, then the gaze's (tilt, pan) step."""

    walker = mdp.WalkerActionCfg()
    # The gaze must be the last action term. The retina may go nearly to the edge of the field before the head has
    # followed.
    gaze = mdp.HeadFollowGazeActionCfg(
        asset_name="head_camera", step_size=GAZE_STEP_DEG / RETINA_FIELD_RADIUS_DEG, gaze_limit=0.9
    )


@configclass
class ProprioceptionCfg(ObsGroup):
    """What the body senses: the IMU, the head's encoders, the robot's own last actions, and its gaze."""

    angular_velocity = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.05, n_max=0.05))
    gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.02, n_max=0.02))
    head = ObsTerm(func=mdp.head_angles, params={"asset_cfg": _HEAD_JOINTS})
    actions = ObsTerm(func=mdp.last_action)
    # The episode ends at its time limit for good, so the robot is told how much of it is left.
    time_left = ObsTerm(func=mdp.time_left)
    gaze = ObsTerm(func=fovi_mdp.gaze_state)
    retina_offset = ObsTerm(func=mdp.retina_offset)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class InstructionCfg(ObsGroup):
    """Which kind of object the robot is to reach, on its own: the policy's readout of the tokens takes it from
    here."""

    target = ObsTerm(func=mdp.target_kind)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class TokensCfg(ObsGroup):
    """The retina's image as the first blocks of a frozen foveated DINOv3 see it: an 8 x 8 map of patch tokens."""

    tokens = ObsTerm(
        func=fovi_mdp.fovi_dinov3_tokens,
        params={"sensor_cfg": SceneEntityCfg("head_camera"), "exit_block": ENCODER_EXIT_BLOCK},
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class PrivilegedCfg(ObsGroup):
    """For the critic only: the robot's true motion, the task, and where the episode's objects are."""

    linear_velocity = ObsTerm(func=mdp.base_lin_vel)
    angular_velocity = ObsTerm(func=mdp.base_ang_vel)
    gravity = ObsTerm(func=mdp.projected_gravity)
    head = ObsTerm(func=mdp.head_angles, params={"asset_cfg": _HEAD_JOINTS})
    actions = ObsTerm(func=mdp.last_action)
    time_left = ObsTerm(func=mdp.time_left)
    gaze = ObsTerm(func=fovi_mdp.gaze_state)
    retina_offset = ObsTerm(func=mdp.retina_offset)
    target = ObsTerm(func=mdp.target_kind)
    objects = ObsTerm(func=mdp.objects_in_trunk_frame)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    """The body's senses, the instruction apart from them, the frozen encoder's tokens, and the critic's view."""

    policy: ProprioceptionCfg = ProprioceptionCfg()
    instruction: InstructionCfg = InstructionCfg()
    retina: TokensCfg = TokensCfg()
    critic: PrivilegedCfg = PrivilegedCfg()


@configclass
class RewardsCfg:
    """Each way an episode can end pays once. A task adds ``approach``, which pays for closing on the target as it
    happens: it knows which object is the target, and says nothing about where to look. Its weight is
    :data:`APPROACH_WEIGHT`, so ``presets=sparse`` leaves the reward to the ends alone."""

    approach: RewTerm = MISSING
    target_reached = RewTerm(func=mdp.ended_by, weight=10.0, params={"term_name": "target_reached"})
    distractor_reached = RewTerm(func=mdp.ended_by, weight=-5.0, params={"term_name": "distractor_reached"})
    timed_out = RewTerm(func=mdp.ended_by, weight=-2.0, params={"term_name": "time_out"})
    fell_over = RewTerm(func=mdp.ended_by, weight=-5.0, params={"term_name": "fell_over"})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg(WalkerTerminationsCfg):
    """The walking task's ends, and the robot and an object touching."""

    target_reached = DoneTerm(func=mdp.reached_target, params={"robot_radius": ROBOT_RADIUS})
    distractor_reached = DoneTerm(func=mdp.reached_distractor, params={"robot_radius": ROBOT_RADIUS})


@configclass
class EventsCfg(WalkerEventsCfg):
    """The walking task's start-up randomization, then the objects and the robot placed by a task's ``objects``."""

    # Reset events run in the order they are declared: the robot is moved after the walking task has reset it.
    objects: EventTerm = MISSING

    def __post_init__(self):
        # The encoder bias is drawn into the walker's joint action.
        self.encoder_bias.params["action_name"] = "walker"
        self.push_robot = None
        self.reset_base.params["pose_range"] = {"yaw": (-math.pi, math.pi)}
        # The walking task redraws these physical properties at every reset, which costs time each time an episode
        # ends. They vary the walker's body, not what the tasks are about.
        self.randomize_com = None
        self.randomize_head_com = None
        self.randomize_joint_friction = None
        self.randomize_armature = None


@configclass
class CurriculumCfg:
    """Nothing is changed here: the term reports what the sampler of starts is doing to the training log."""

    resets = CurrTerm(func=mdp.reset_sampling_summary)


@configclass
class EmptyCfg:
    """A manager with no terms."""


@configclass
class MicroDuckActiveVisionEnvCfg(MicroDuckVelocityFlatEnvCfg):
    """MicroDuck steered by velocity commands, with a foveated head camera under hybrid gaze, among household
    objects of which it is told one to reach."""

    is_finite_horizon: bool = True
    """The time limit ends the task: its penalty is final, and no value is carried past it."""

    # Every environment at the origin: they share the place, and each camera sees its own environment only.
    scene: ActiveVisionSceneCfg = ActiveVisionSceneCfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: EmptyCfg = EmptyCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # The task policy decides at 10 Hz. The walking policy runs within each of its steps, at the rate it was
        # trained at (:attr:`~isaaclab.managers.ActionTerm.apply_period`).
        self.decimation = self.actions.walker.decimation * WALKER_STEPS_PER_DECISION
        # A viewer shows every step of the walking policy, as in the walking task. The policy's camera is rendered
        # when its image is read, once per decision, whatever this interval.
        self.sim.render_interval = self.actions.walker.decimation
        self.episode_length_s = EPISODE_LENGTH_S
        # The walking task sizes its solver for a robot alone on a plane; each object is a kinematic body, which
        # costs the solver six constraint rows.
        self.sim.physics.solver_cfg.nconmax = 64
        self.sim.physics.solver_cfg.njmax = 512
