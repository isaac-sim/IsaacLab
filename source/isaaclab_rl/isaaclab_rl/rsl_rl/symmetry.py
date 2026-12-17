# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Symmetry data augmentation compiled from the data patterns of observation and action terms.

A reflection takes every feature from a source feature, negated or not, so each combination of reflections is one
gather per observation group, built once from the environment's term layout.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from isaaclab.utils.leapp.leapp_semantics import select_element_names

from .symmetry_cfg import RslRlSymmetryCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

POLAR = ("x", "y", "z", "fx", "fy", "fz")
"""Components of polar vectors, such as positions, velocities, and forces, which flip along the plane normal."""

AXIAL = ("angular_x", "angular_y", "angular_z", "qx", "qy", "qz", "tx", "ty", "tz")
"""Components of axial vectors, such as angular velocities, rotations, and torques, which flip across the normal."""

TWIST = POLAR[:3] + AXIAL[:3]
"""Components of a twist, such as a joint's screw axis, ordered as linear then angular velocity."""

TOLERANCE = 1e-3
"""Largest difference [m or rad] between a joint's screw axis or default position and its mirror joint's reflection."""


def compile_symmetry(cfg: RslRlSymmetryCfg, env: ManagerBasedRLEnv, device: str) -> Callable:
    """Compile the reflections of ``cfg`` into an RSL-RL data augmentation function for ``env`` on ``device``.

    The pattern of each observation and action term is one of:

    * Components named as by LEAPP: polar ``"x"`` and ``"fx"``, axial ``"angular_x"``, ``"qx"`` and ``"tx"``, the
      unchanged ``"qw"``, or a fixed sign ``1.0`` or ``-1.0``.
    * ``("joints",)``: the joints of the observation term's ``asset_cfg`` or the action term's ``action_names``,
      swapped with their mirror joints and signed by whether the reflection of a joint's screw axis, read from the
      asset's USD joint frames, runs along or against its mirror joint's. The
      reflection must carry each joint's screw axis and default position onto its mirror joint's.
    * ``("bodies", *components)``: the components of each body of the term's sensor, or else of its asset, swapped with
      their mirror bodies.
    * ``("last_action",)``: the last action of the term's ``action_name``, or of every action term.
    * ``("rays",)``: the rays of the term's ray caster, swapped with their reflected rays.
    * ``("image",)``: an image, flipped along the width given by the term's ``channel_first``.

    Histories repeat the pattern of one sample.

    Args:
        cfg: Reflection planes and the data patterns of the environment's terms.
        env: Manager-based environment whose observations and actions are reflected.
        device: Device of the observations and actions to augment, the learner's.

    Returns:
        A function ``(env, obs, actions)`` returning the observations and actions followed by their reflections under
        every combination of planes, the first plane varying fastest.

    Raises:
        ValueError: If a term has no pattern, its pattern does not describe the term's data, or a reflection is not its
            own inverse.
    """
    env = env.unwrapped
    combinations = []
    for normal in cfg.reflections:
        plane = _reflection(cfg, env, normal)
        combinations += [plane, *(_compose(first, plane) for first in combinations)]

    def prepare(index: torch.Tensor, negate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        return index.to(device), negate.to(device) if negate.any() else None

    group_maps = {
        group: [(groups[group][0], *prepare(*groups[group][1:])) for groups, _ in combinations]
        for group in env.observation_manager.active_terms
    }
    action_maps = [prepare(*actions) for _, actions in combinations]

    def reflect(data: torch.Tensor, index: torch.Tensor, negate: torch.Tensor | None) -> torch.Tensor:
        mirrored = data.flatten(1)[:, index]
        return mirrored if negate is None else torch.where(negate, -mirrored, mirrored)

    def augmented(obs: TensorDict, group: str) -> torch.Tensor:
        return torch.cat([obs[group], *(reflect(obs[src], *m).view_as(obs[group]) for src, *m in group_maps[group])])

    @torch.no_grad()
    def augment(env=None, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
        if obs is not None:
            batch_size = [obs.batch_size[0] * (len(combinations) + 1)]
            obs = TensorDict({group: augmented(obs, group) for group in obs.keys()}, batch_size=batch_size)
        if actions is not None:
            actions = torch.cat([actions, *(reflect(actions, *m) for m in action_maps)])
        return obs, actions

    return augment


def _reflection(cfg: RslRlSymmetryCfg, env: ManagerBasedRLEnv, normal: str) -> tuple[dict, tuple]:
    """Source group, and source feature and negation of every feature, of each observation group and of the actions."""
    actions = _action_maps(cfg, env, normal)
    names = list(env.observation_manager.active_terms)
    sources = {group: _mirror(cfg.reflections[normal], group) for group in names}
    if missing := [group for group, source in sources.items() if sources.get(source) != group]:
        raise ValueError(f"The mirror images of observation groups {missing} are not among {names}, or not mutual.")
    groups = {group: (sources[group], *_group_map(cfg, env, normal, group, sources[group], actions)) for group in names}
    return groups, _concatenate(list(actions.values()))


def _action_maps(cfg: RslRlSymmetryCfg, env: ManagerBasedRLEnv, normal: str) -> dict[str, tuple]:
    """Source feature and negation of every feature of each action term."""
    maps = {}
    for name in env.action_manager.active_terms:
        term = env.action_manager.get_term(name)
        where = f"Action term '{name}'"
        if name not in cfg.actions:
            raise ValueError(f"{where} has no pattern in the symmetry configuration's actions.")
        joints = None
        if cfg.actions[name][0] == "joints" and term.action_names is not None:
            joints = _joints(env.scene[term.cfg.asset_name], term.action_names)
        maps[name] = _term_map(cfg, env, normal, where, cfg.actions[name], (term.action_dim,), {}, joints)
    return maps


def _group_map(
    cfg: RslRlSymmetryCfg, env: ManagerBasedRLEnv, normal: str, group: str, source: str, actions: dict[str, tuple]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature of the ``source`` group, and negation, of every feature of an observation group, in their layouts."""
    observation_manager = env.observation_manager
    if not observation_manager.group_obs_concatenate[group]:
        raise ValueError(f"Observation group '{group}' must concatenate its terms to be reflected.")
    group_cfg = vars(observation_manager.cfg)[group]
    layouts = observation_manager.group_obs_term_layout[group]
    source_layouts = observation_manager.group_obs_term_layout[source]
    shapes = [{name: layout.shape for name, layout in terms.items()} for terms in (layouts, source_layouts)]
    if shapes[0] != shapes[1]:
        raise ValueError(f"Observation group '{group}' does not hold the same terms as its mirror image '{source}'.")
    size = sum(layout.numel() for layout in layouts.values())
    index, negate = torch.arange(size), torch.zeros(size, dtype=torch.bool)
    for name, layout in layouts.items():
        term_cfg = vars(group_cfg)[name]
        where = f"Observation term '{group}/{name}'"
        if name not in cfg.observations:
            raise ValueError(f"{where} has no pattern in the symmetry configuration's observations.")
        pattern = cfg.observations[name]
        joints = None
        if pattern[0] == "joints":
            asset = env.scene[term_cfg.params["asset_cfg"].name]
            joints = _joints(asset, select_element_names(asset.joint_names, term_cfg.params["asset_cfg"].joint_ids))
        last_action = None
        if pattern[0] == "last_action":
            action_name = term_cfg.params["action_name"]
            last_action = actions[action_name] if action_name else _concatenate(list(actions.values()))
        feature_index, feature_negate = _term_map(
            cfg, env, normal, where, pattern, tuple(layout.shape[1:]), term_cfg.params, joints, last_action
        )
        # every history sample of the term takes its values from the same sample's mirrored values in the source group
        rows = layout.flatten(1)
        index[rows], negate[rows] = source_layouts[name].flatten(1)[:, feature_index], feature_negate.expand_as(rows)
    return index, negate


def _term_map(
    cfg: RslRlSymmetryCfg,
    env: ManagerBasedRLEnv,
    normal: str,
    where: str,
    pattern: tuple,
    shape: tuple[int, ...],
    params: dict,
    joints: tuple[list[str], torch.Tensor, torch.Tensor] | None,
    last_action: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Source feature and negation of every feature of one sample of a term with ``pattern``."""
    rules = cfg.reflections[normal]
    kind = pattern[0]
    if kind == "last_action":
        index, negate = last_action
    elif kind == "joints":
        if joints is None:
            raise ValueError(f"{where}: the term names no joints for a ('joints',) pattern.")
        names, axes, defaults = joints
        index = _swap(where, names, rules)
        mirrored = axes[index] * torch.tensor([-1.0 if _negated(where, label, normal) else 1.0 for label in TWIST])
        # +1 or -1 as the reflected screw axis of each joint's mirror joint runs along or against the joint's own
        signs = torch.where((axes * mirrored).sum(-1) < 0, -1.0, 1.0)
        # a difference beyond the tolerance, or NaN, fails
        unmatched = ~((mirrored - signs[:, None] * axes).abs() <= TOLERANCE).all(-1)
        if asymmetric := [name for name, bad in zip(names, unmatched) if bad]:
            raise ValueError(f"{where}: joints {asymmetric} do not move about the reflections of their mirror joints.")
        unmatched = ~((defaults[:, index] * signs - defaults).abs() <= TOLERANCE).all(0)
        if asymmetric := [name for name, bad in zip(names, unmatched) if bad]:
            raise ValueError(
                f"{where}: the default positions of joints {asymmetric} do not reflect their mirror joints' positions."
            )
        negate = signs < 0
    elif kind == "bodies":
        entity_cfg = params.get("sensor_cfg") or params["asset_cfg"]
        names = select_element_names(env.scene[entity_cfg.name].body_names, entity_cfg.body_ids)
        components = [_negated(where, label, normal) for label in pattern[1:]] or [False]
        index, negate = _swap(where, names, rules, len(components)), torch.tensor(components * len(names))
    elif kind == "rays":
        sensor_name = params["sensor_cfg"].name
        pattern_cfg = env.scene[sensor_name].cfg.pattern_cfg
        rays = torch.cat(pattern_cfg.func(pattern_cfg, "cpu"), dim=-1)  # start points and directions
        reflected = rays * torch.tensor([-1.0 if axis == normal else 1.0 for axis in "xyz"] * 2)
        # identify each ray by its start point and direction rounded to 1e-4, and find each reflected ray's source
        _, ids = torch.unique(torch.round(torch.cat((rays, reflected)) * 1e4), dim=0, return_inverse=True)
        ray_of_id = torch.full((len(ids),), -1).index_put_((ids[: len(rays)],), torch.arange(len(rays)))
        index = ray_of_id[ids[len(rays) :]]
        if (index < 0).any() or len(index.unique()) != len(rays):
            raise ValueError(f"{where}: the rays of '{sensor_name}' are not symmetric about the {normal} plane.")
        negate = torch.zeros(len(index), dtype=torch.bool)
    elif kind == "image":
        if len(shape) < 3:
            raise ValueError(f"{where}: an image pattern needs images of three dimensions, got shape {shape}.")
        if "channel_first" not in params:
            raise ValueError(f"{where}: an image term needs a 'channel_first' parameter giving its layout.")
        width_axis = -1 if params["channel_first"] else -2
        index = torch.arange(math.prod(shape)).view(shape).flip(width_axis).flatten()
        negate = torch.zeros(len(index), dtype=torch.bool)
    else:
        index, negate = torch.arange(len(pattern)), torch.tensor([_negated(where, label, normal) for label in pattern])
    if len(index) != math.prod(shape):
        raise ValueError(f"{where}: pattern {pattern} describes {len(index)} values, the term has shape {shape}.")
    return index, negate


def _joints(asset, names: list[str]) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """Names, screw axes, and default positions in every environment of an articulation's joints ``names``."""
    ids = [asset.joint_names.index(name) for name in names]
    return names, _screw_axes(asset)[ids].cpu(), asset.data.default_joint_pos.torch[:, ids].cpu()


def _screw_axes(asset) -> torch.Tensor:
    """Unit screw axis of each joint of the articulation ``asset`` with all joints at zero, in its root body frame.

    Each row holds the linear velocity of the root body's origin and the angular velocity that a unit joint velocity
    gives the joint's child body: ``(axis, 0)`` for a prismatic joint, and ``(point x axis, axis)`` for a revolute
    joint about the line through ``point`` along ``axis``. The rows of other joints, and of joints not connected to
    the root body, are NaN. The axes come from the joint frames in the asset's USD, which every physics backend
    loads.

    Shape is (num_joints, 6), in the asset's ``joint_names`` order.
    """
    from pxr import Gf, Usd, UsdPhysics  # noqa: PLC0415

    from isaaclab.assets.articulation.ordering_resolvers import _BODY_KIND, _JOINT_KIND  # noqa: PLC0415
    from isaaclab.sim.utils.queries import resolve_matching_prims_from_source  # noqa: PLC0415

    root = resolve_matching_prims_from_source(asset.cfg.prim_path, expected_num_matches=1)[0][0]
    stage = root.GetStage()
    # every joint's frame in each of its bodies: the body's name and the frame's position and orientation in it
    frames, joints = [], {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            sides = []
            for rel, position, rotation in (
                (joint.GetBody0Rel(), joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
                (joint.GetBody1Rel(), joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr()),
            ):
                targets = rel.GetTargets()
                body = _BODY_KIND.resolve_target_name(stage.GetPrimAtPath(targets[0])) if targets else None
                sides.append((body, Gf.Vec3d(position.Get()), Gf.Quatd(rotation.Get()).GetNormalized()))
            frames.append(sides)
            joints[_JOINT_KIND.resolve_target_name(prim)] = prim, sides
    # place the bodies in the root body frame, where both frames of each joint coincide at zero
    poses = {asset.backend_body_names[0]: (Gf.Vec3d(0.0), Gf.Quatd(1.0))}
    for _ in frames:
        for sides in frames:
            for (body, position, rotation), (other, other_position, other_rotation) in (sides, sides[::-1]):
                if body in poses and other is not None and other not in poses:
                    origin, orientation = poses[body]
                    other_orientation = orientation * rotation * other_rotation.GetInverse()
                    anchor = origin + orientation.Transform(position)
                    poses[other] = anchor - other_orientation.Transform(other_position), other_orientation
    axes = torch.full((asset.num_joints, 6), torch.nan)
    for index, name in enumerate(asset.joint_names):
        prim, sides = joints.get(name, (None, ()))
        body, position, rotation = next((side for side in sides if side[0] in poses), (None, None, None))
        if body is None or not (prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint)):
            continue
        origin, orientation = poses[body]
        axis = prim.GetAttribute("physics:axis").Get()
        direction = (orientation * rotation).Transform(Gf.Vec3d(*(float(axis == label) for label in "XYZ")))
        if prim.IsA(UsdPhysics.PrismaticJoint):
            axes[index] = torch.tensor([*direction, 0.0, 0.0, 0.0])
        else:
            axes[index] = torch.tensor([*Gf.Cross(origin + orientation.Transform(position), direction), *direction])
    return axes.to(asset.device)


def _mirror(rules: dict[str, str], name: str) -> str:
    """Name of the mirror image of a joint, body, or observation group, by the first fully matching rule."""
    for key, value in rules.items():
        if match := re.fullmatch(key, name):
            return match.expand(value)
    return name


def _negated(where: str, label: str | float, normal: str) -> bool:
    """Whether the reflection across the plane normal to ``normal`` negates a component or fixed sign."""
    if label in (1.0, -1.0):
        return label < 0
    if label == "qw":
        return False
    if label not in POLAR + AXIAL:
        raise ValueError(f"{where}: unknown component {label!r}, expected one of {POLAR + AXIAL}, 'qw', 1 or -1.")
    return (label[-1] == normal) == (label in POLAR)


def _swap(where: str, names: list[str], rules: dict[str, str], width: int = 1) -> torch.Tensor:
    """Source feature of each of the ``width`` features of each named element, taken from its mirror element."""
    mirrors = {name: _mirror(rules, name) for name in names}
    if missing := [name for name, mirror in mirrors.items() if mirrors.get(mirror) != name]:
        raise ValueError(f"{where}: the mirror images of {missing} are not among {names}, or not mutual.")
    return torch.tensor([names.index(mirrors[name]) * width + c for name in names for c in range(width)])


def _compose(first: tuple[dict, tuple], second: tuple[dict, tuple]) -> tuple[dict, tuple]:
    """Reflection ``second`` applied after reflection ``first``."""

    def chain(first_map: tuple, index: torch.Tensor, negate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return first_map[0][index], first_map[1][index] ^ negate

    groups = {
        group: (first[0][src][0], *chain(first[0][src][1:], index, negate))
        for group, (src, index, negate) in second[0].items()
    }
    return groups, chain(first[1], *second[1])


def _concatenate(maps: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Source feature and negation of the concatenated features of ``maps``."""
    offsets = itertools.accumulate((len(index) for index, _ in maps), initial=0)
    return torch.cat([index + offset for (index, _), offset in zip(maps, offsets)]), torch.cat([n for _, n in maps])
