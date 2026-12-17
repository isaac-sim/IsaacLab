# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO task for retrieving a hanging RJ45 plug and seating it in the rack."""

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.envs.reset import BetaSamplingScoreCfg, ResetStateSamplerCfg
from isaaclab.managers import ActionTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from . import pickup_env
from .env_cfg import GB300SharpaInsertionEnvCfg


@configclass
class PickupEnvCfg(GB300SharpaInsertionEnvCfg, ManagerBasedRLEnvCfg):
    """Train from simulated starts and play from an open hand at the hanging plug."""

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        state = ObservationTermCfg(func=pickup_env.policy_state)
        enable_corruption = False

    @configclass
    class ActionsCfg:
        pickup = ActionTermCfg(class_type=pickup_env.PickupAction, asset_name="robot")

    class_type: type | str = "{DIR}.pickup_env:PickupEnv"
    actions = ActionsCfg()
    observations = {"policy": PolicyCfg()}
    # RewardManager integrates over dt. Preserve per-action bonuses at 30 Hz.
    rewards = {"pickup": RewardTermCfg(func=pickup_env.pickup_reward, weight=30.0)}
    terminations = {
        "success": TerminationTermCfg(func=pickup_env.inserted),
        "dropped": TerminationTermCfg(func=pickup_env.dropped),
        "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
    }
    episode_length_s = 32.0
    is_finite_horizon = True
    # Use every other 13.98 mm port so the 18 mm collision proxies do not overlap.
    socket_offsets = (0.0, 0.02796, 0.05592)
    bend_twist_scales = (0.8, 0.9, 1.0, 1.2)
    cable_feedback = True
    full_start: bool = False
    sampler = ResetStateSamplerCfg(
        history_length=50, scores=[BetaSamplingScoreCfg(target=0.3, kappa=2.0, weight=1.0)], uniform_weight=0.15
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = len(self.socket_offsets) * len(self.bend_twist_scales)
        # Newton isolates worlds. Keep targets in the same frame as the IK prototype.
        self.scene.env_spacing = 0.0
        self.sim.physics.num_substeps = 16
        collision = self.sim.physics.collision_cfg
        collision.contact_matching = "disabled"
        hydro = collision.sdf_hydroelastic_config
        hydro.output_contact_surface = False
        hydro.buffer_fraction = 0.15
        hydro.buffer_mult_broad = 10

    def play_mode(self) -> None:
        """Start every episode with the plug hanging freely."""
        super().play_mode()
        self.full_start = True
        self.scene.num_envs = 1
