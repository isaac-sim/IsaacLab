# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Feed-forward G1 distillation with paired original and mirrored rollout samples."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch
from rsl_rl.algorithms import Distillation
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict
from torch import nn

if TYPE_CHECKING:
    from rsl_rl.env import VecEnv


class MirrorDistillation(Distillation):
    """Train a feed-forward student on original and sagittally reflected teacher targets.

    Each rollout batch is augmented by its symmetry configuration during the update; stored transitions remain
    unchanged. Gradients accumulate over ``gradient_length`` batches before each optimizer step.
    """

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> MirrorDistillation:
        """Construct the RSL-RL algorithm with the augmentation function of its symmetry configuration.

        Args:
            obs: Initial observations used to determine model input shapes.
            env: Wrapped G1 environment.
            cfg: RSL-RL runner configuration selecting this algorithm class. Its symmetry configuration is the one the
                runner resolved, None for a runner that only loads a policy.
            device: Device for models and rollout storage.

        Returns:
            Configured distillation algorithm.

        Raises:
            ValueError: If the symmetry configuration does not ask for data augmentation alone, or a model is
                recurrent.
        """
        # RSL-RL's Distillation rejects the symmetry configuration, which this class applies itself
        symmetry = cfg["algorithm"].pop("symmetry_cfg")
        if symmetry is not None and (symmetry["use_mirror_loss"] or not symmetry["use_data_augmentation"]):
            raise ValueError("MirrorDistillation trains on symmetry data augmentation, without the mirror loss.")
        alg = Distillation.construct_algorithm(obs, env, cfg, device)
        if alg.student.is_recurrent or alg.teacher.is_recurrent:
            raise ValueError("MirrorDistillation needs feed-forward student and teacher models.")
        # a runner that only loads a policy passes no symmetry, and never updates
        alg.mirror = (
            None if symmetry is None else functools.partial(resolve_callable(symmetry["data_augmentation_func"]), env)
        )
        return alg

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Record the transition and update normalization with the augmented observations.

        Args:
            obs: Observations after the environment step.
            rewards: Per-environment rewards.
            dones: Per-environment termination flags.
            extras: Additional environment information passed to RSL-RL.

        Returns:
            Per-environment values that RSL-RL's logger sums over each episode.
        """
        augmented, _ = self.mirror(obs=obs.select("proprio_history"))
        self.student.update_normalization(augmented)
        return super().process_env_step(obs, rewards, dones, extras)

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        """Load a distillation checkpoint, or only the teacher from a PPO checkpoint.

        Args:
            loaded_dict: Serialized model, optimizer, and iteration state.
            load_cfg: RSL-RL component selection, overridden for PPO actor checkpoints.
            strict: Whether model state keys must match exactly.

        Returns:
            Whether the runner should restore the checkpoint's iteration counter.
        """
        if "actor_state_dict" in loaded_dict:
            load_cfg = {"teacher": True, "student": False, "optimizer": False, "iteration": False}
        return super().load(loaded_dict, load_cfg, strict)

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        """Optimize augmented rollout samples, then clear storage.

        Returns:
            Mean behavior-cloning loss across rollout steps and learning epochs, and optimizer and policy statistics.
        """
        self.num_updates += 1
        mean_loss = 0.0
        loss = 0.0
        count = 0
        for _ in range(self.num_learning_epochs):
            for batch in self.storage.generator():
                observations, targets = self.mirror(obs=batch.observations, actions=batch.privileged_actions)
                behavior_loss = self.loss_fn(self.student(observations), targets)
                loss = loss + behavior_loss
                mean_loss += behavior_loss.item()
                count += 1
                if count % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    loss = 0.0
        self.storage.clear()
        stats = {"Optimizer/learning_rate": self.learning_rate}
        if self.student.distribution is not None:
            stats["Model/mean_policy_std"] = self.student.output_std.mean().item()
        return {"behavior": mean_loss / count}, stats
