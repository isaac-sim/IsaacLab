# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based counterpart of the Shadow Hand camera reorientation task."""

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import JointWrenchSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from isaaclab_tasks.utils import preset

from isaaclab_assets.robots.shadow_hand import FINGERTIP_NAMES

from ... import mdp
from ...reorient_manager_env_cfg import ReorientFullStateObsCfg, ReorientRobotObsCfg
from ...utils import CAMERA_VISUALIZER_CFG
from .feature_extractor import FeatureExtractorCfg
from .shadow_hand_direct_camera_env_cfg import (
    ShadowHandTiledCameraCfg,
    validate_shadow_hand_camera_settings,
)
from .shadow_hand_manager_env_cfg import (
    ShadowHandManagerEnvCfg,
    ShadowHandManagerSceneCfg,
)

_PRETRAINED_CHECKPOINT_DIR = f"{ISAACLAB_NUCLEUS_DIR}/PretrainedCheckpoints/rsl_rl"
_MANAGER_NEWTON_FEATURE_EXTRACTOR_CHECKPOINT = (
    f"{_PRETRAINED_CHECKPOINT_DIR}/Isaac-Reorient-Cube-Shadow-Camera_newtonmjwarp_newton_rsl_rl_feature_extractor.pth"
)
_MANAGER_PHYSX_FEATURE_EXTRACTOR_CHECKPOINT = (
    f"{_PRETRAINED_CHECKPOINT_DIR}/Isaac-Reorient-Cube-Shadow-Camera_physx_rtx_rsl_rl_feature_extractor.pth"
)


def step_camera(env: ManagerBasedRLEnv, action: torch.Tensor) -> VecEnvStepReturn:
    """Advance the task, then learn once from the prediction returned to the policy."""
    result = ManagerBasedRLEnv.step(env, action)
    extractor = env.observation_manager.cfg.policy.camera_features.func.feature_extractor
    body = env.scene["object"].data
    pose = torch.cat((body.root_pos_w.torch - env.scene.env_origins, body.root_quat_w.torch), dim=-1)
    env.extras.setdefault("log", {}).update(
        extractor.update(env._shadow_hand_camera_embeddings, pose, env.scene["tiled_camera"].data.output)
    )
    return result


@configclass
class ShadowHandCameraManagerSceneCfg(ShadowHandManagerSceneCfg):
    """State Manager scene augmented with camera and fingertip-wrench sensors."""

    num_envs = 1225
    env_spacing = 2.0

    # no ground plane, matching the Direct camera scene
    ground = None
    tiled_camera: ShadowHandTiledCameraCfg = ShadowHandTiledCameraCfg()
    joint_wrench = JointWrenchSensorCfg(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class ShadowHandCameraObservationsCfg:
    """Camera actor and asymmetric critic observation groups."""

    @configclass
    class CameraPolicyCfg(ReorientRobotObsCfg):
        """Direct-compatible camera actor observation.

        Builds on the robot half only: the object half is inferred from pixels, so the
        privileged object and goal-difference terms belong to the critic alone.
        """

        goal_pose = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        # no action_name: omitting it returns the whole action vector, whereas naming a term returns
        # only that term's raw actions. This hand's twenty motors are split across a joint term and a
        # tendon term, so naming either would feed the policy half of its own last action.
        last_action = ObsTerm(func=mdp.last_action)
        camera_features = ObsTerm(
            func=mdp.ShadowHandCameraFeatures,
            params={
                "feature_extractor_cfg": FeatureExtractorCfg(),
                "sensor_cfg": SceneEntityCfg("tiled_camera"),
            },
        )
        goal_keypoints = ObsTerm(func=mdp.shadow_hand_goal_keypoints, params={"command_name": "object_pose"})

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class CameraCriticCfg(ReorientFullStateObsCfg):
        """Direct-compatible 214-dimensional asymmetric camera critic state."""

        fingertip_wrench = ObsTerm(
            func=mdp.body_incoming_wrench,
            scale=10.0,
            params={"sensor_cfg": SceneEntityCfg("joint_wrench", body_names=FINGERTIP_NAMES)},
        )
        # No action_name: this hand splits its motors across a joint term and a tendon term.
        last_action = ObsTerm(func=mdp.last_action)
        camera_features = ObsTerm(func=mdp.shadow_hand_camera_cached_features)

    policy: CameraPolicyCfg = CameraPolicyCfg()
    critic: CameraCriticCfg = CameraCriticCfg()


@configclass
class ShadowHandCameraManagerEnvCfg(ShadowHandManagerEnvCfg):
    """Manager-based camera task with exact Direct dynamics and observations."""

    # only the fields that differ from ShadowHandManagerEnvCfg are overridden
    step_fn = step_camera
    scene: ShadowHandCameraManagerSceneCfg = ShadowHandCameraManagerSceneCfg()
    observations: ShadowHandCameraObservationsCfg = ShadowHandCameraObservationsCfg()
    feature_extractor: FeatureExtractorCfg = FeatureExtractorCfg(
        pretrained_checkpoint=preset(  # type: ignore[arg-type]
            default=_MANAGER_NEWTON_FEATURE_EXTRACTOR_CHECKPOINT,
            newton_mjwarp=_MANAGER_NEWTON_FEATURE_EXTRACTOR_CHECKPOINT,
            isaacsim_physx=_MANAGER_PHYSX_FEATURE_EXTRACTOR_CHECKPOINT,
            ovphysx=_MANAGER_PHYSX_FEATURE_EXTRACTOR_CHECKPOINT,
            physx=_MANAGER_PHYSX_FEATURE_EXTRACTOR_CHECKPOINT,
        )
    )

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.camera_features.params["feature_extractor_cfg"] = self.feature_extractor

    def validate_config(self):
        """Check the camera pipeline against the feature extractor it feeds."""
        validate_shadow_hand_camera_settings(self.scene.tiled_camera, self.feature_extractor)

    def play_mode(self):
        super().play_mode()
        # the tiled camera needs more environments than the shared play default
        self.scene.num_envs = 64
        viewers = self.sim.visualizer_cfgs
        for viewer in viewers if isinstance(viewers, list) else [viewers]:
            viewer.eye = CAMERA_VISUALIZER_CFG.eye
            viewer.lookat = CAMERA_VISUALIZER_CFG.lookat
            viewer.focal_length = CAMERA_VISUALIZER_CFG.focal_length
            viewer.cameras = [camera.replace() for camera in CAMERA_VISUALIZER_CFG.cameras]
        # mutate rather than replace: subclasses may have disabled the CNN
        self.feature_extractor.train = False
        self.feature_extractor.load_checkpoint = True
        self.observations.policy.camera_features.params["feature_extractor_cfg"] = self.feature_extractor
