# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Inverse kinematics on an interactive scene, using Lab's existing controller implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils import clone, instantiate

from ..config import Action, Entity
from ..terms import Implementation, Term

if TYPE_CHECKING:
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
    from isaaclab.envs.mdp.actions.pink_actions_cfg import PinkInverseKinematicsActionCfg

    from ..eager import TermContext


def _init_ik(ctx: TermContext, *, cfg, width: int) -> None:
    from ...envs.mdp2_scene_data import InteractiveSceneData

    if not isinstance(ctx.scene_data, InteractiveSceneData):
        raise TypeError("Inverse kinematics needs an interactive scene with an articulation.")
    # Both Lab actions need the scene, simulation, device and batch size. No manager is involved.
    # Pink resolves joint names into its config, so each state needs a private copy.
    controller = instantiate(clone(cfg), ctx.scene_data)
    if controller.action_dim != width:
        raise ValueError(f"Expected {width} IK command columns, but the controller takes {controller.action_dim}.")
    ctx.cache.update(scene=ctx.scene_data, controller=controller)


def _reset_ik(mask: torch.Tensor, cache: dict, **_) -> None:
    # Some controllers retain target history (e.g. slew-limited hands). Only reset the worlds that ended.
    ids = mask.nonzero(as_tuple=True)[0]
    if ids.numel():
        cache["controller"].reset(ids)


def _apply_ik(action: torch.Tensor, mask: torch.Tensor | None, cache: dict, **_) -> None:
    if mask is not None:
        raise ValueError("IK controls a whole articulation batch. Bind it to the root task without a condition.")
    controller = cache["controller"]
    # Process once per control step. Reprocessing a relative command on every physics step
    # would move its target. Solve again at each substep using the latest joint state.
    if cache["scene"].substep == 0:
        controller.process_actions(action)
    # The articulation setters write the same target buffers bound as MDP2 outputs.
    controller.apply_actions()


def _ik(cfg, width: int, *, gravity_compensation: bool = False) -> Action:
    robot = Entity(cfg.asset_name)
    outputs = {"joint_pos_target": robot.joint_pos_target}
    if gravity_compensation:
        outputs["joint_effort_target"] = robot.joint_effort_target
    return Action(
        Term(
            init=_init_ik,
            torch=Implementation(compute=_apply_ik, reset=_reset_ik),
            shape=("worlds", width),
            capturable=False,
        ),
        outputs=outputs,
        params={"cfg": cfg, "width": width},
    )


def differential_ik(cfg: DifferentialInverseKinematicsActionCfg) -> Action:
    """Control an arm with Lab's differential IK on the root task of an interactive scene.

    Takes a 3D position, a 6D pose delta or a 7D absolute pose according to the controller config.
    Runs outside CUDA graphs to read the articulation Jacobian at each physics step.
    """
    if cfg.controller.command_type == "position":
        return _ik(cfg, 3)
    return _ik(cfg, 6 if cfg.controller.use_relative_mode else 7)


def pink_ik(cfg: PinkInverseKinematicsActionCfg) -> Action:
    """Control end effectors and hands with Pink on the root task of an interactive scene.

    Takes a pose per controlled frame followed by the configured hand joints. The optional Pink solver
    runs on the host. Robot-specific subclasses retain their target limits and reset behavior.
    """
    width = 7 * len(cfg.target_eef_link_names) + cfg.controller.num_hand_joints
    return _ik(cfg, width, gravity_compensation=cfg.enable_gravity_compensation)
