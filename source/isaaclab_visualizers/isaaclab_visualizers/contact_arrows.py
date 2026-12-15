# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contact arrows drawn from a scene's contact sensors, shared by the visualizers that draw them."""

from __future__ import annotations

import torch
import warp as wp

CONTACT_ARROW_LENGTH = 0.1
"""Length of synthesized contact arrows in meters."""


def contact_sensor_arrows(sensors, env_ids, physics_backend: str | None) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return world-space start and end points of the contact arrows, or ``None`` when nothing is in contact.

    Filtered contact points are used when a sensor has them; otherwise the arrows start at the sensor bodies' origins
    and point along their net contact forces.

    Args:
        sensors: Contact sensors of the scene.
        env_ids: Environments to draw, or ``None`` for all.
        physics_backend: Name of the physics backend, which decides how body poses are read when a sensor has none.
    """
    starts, ends = [], []
    env_ids = slice(None) if env_ids is None else env_ids
    for sensor in sensors:
        data = sensor.data
        forces = data.net_normal_forces_w.torch
        if data.contact_pos_w is not None and data.normal_force_matrix_w is not None:
            positions = data.contact_pos_w.torch[env_ids]
            contact_forces = data.normal_force_matrix_w.torch[env_ids]
            active = torch.linalg.norm(contact_forces, dim=-1) > sensor.cfg.force_threshold
            active &= torch.isfinite(positions).all(dim=-1)
            if torch.any(active):
                positions = positions[active]
                directions = torch.nn.functional.normalize(contact_forces[active], dim=-1)
                starts.append(positions)
                ends.append(positions + directions * CONTACT_ARROW_LENGTH)
                continue

        if data.pos_w is not None:
            positions = data.pos_w.torch
        elif physics_backend == "physx":
            # PhysX exposes body-major poses even when pose tracking is disabled.
            poses = wp.to_torch(sensor.body_physx_view.get_transforms())
            positions = poses.view(forces.shape[1], forces.shape[0], 7).transpose(0, 1)[..., :3]
        else:
            continue
        forces, positions = forces[env_ids], positions[env_ids]
        active = torch.linalg.norm(forces, dim=-1) > sensor.cfg.force_threshold
        positions = positions[active]
        if len(positions):
            starts.append(positions)
            directions = torch.nn.functional.normalize(forces[active], dim=-1)
            ends.append(positions + directions * CONTACT_ARROW_LENGTH)
    if not starts:
        return None
    return torch.cat(starts).to(torch.float32), torch.cat(ends).to(torch.float32)
