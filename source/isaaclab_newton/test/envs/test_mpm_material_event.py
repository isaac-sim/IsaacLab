# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The MPM material event gives every selected environment its own material sample."""

from types import SimpleNamespace

import newton
import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.assets import MPMObject
from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData
from isaaclab_newton.envs.mdp import randomize_mpm_material
from isaaclab_newton.physics import NewtonManager
from newton.solvers import SolverImplicitMPM

from isaaclab.managers import SceneEntityCfg

pytestmark = pytest.mark.kitless

ENVS, PARTICLES = 4, 3
"""Environments, and particles of the object in each; the second particle of every object is kinematic."""


@pytest.fixture
def env():
    """An environment whose scene holds an MPM object, bound to a Newton model without a simulation."""
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    for _ in range(ENVS):
        world = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(world)
        for i in range(PARTICLES):
            world.add_particle(pos=(float(i), 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.0 if i == 1 else 1.0, radius=0.05)
        builder.add_world(world)
    model = builder.finalize(device="cpu")

    manager = object.__new__(NewtonManager)
    manager.backend = SimpleNamespace(model=model, model_changes=set(), device="cpu")
    asset = object.__new__(MPMObject)
    asset._backend_manager, asset._device, asset._check_shapes = manager, "cpu", True
    asset._num_instances, asset._particles_per_object = ENVS, PARTICLES
    asset._particle_offsets = wp.array(np.arange(ENVS) * PARTICLES, dtype=wp.int32, device="cpu")
    asset._ALL_INDICES = wp.array(np.arange(ENVS), dtype=wp.int32, device="cpu")
    asset._ALL_ENV_MASK = wp.ones(ENVS, dtype=wp.bool, device="cpu")
    asset._data = MPMObjectData(asset._particle_offsets, PARTICLES, ENVS, "cpu", backend_manager=manager)
    return SimpleNamespace(scene={"sand": asset, "robot": object()}, num_envs=ENVS, device="cpu")


def test_selected_environments_get_one_sample_each(env):
    """Every selected environment gets its own value for all its particles; the others keep theirs."""
    sand = env.scene["sand"]
    friction_before = sand.data.particle_material("friction").torch.clone()
    torch.manual_seed(0)

    randomize_mpm_material(
        env,
        torch.tensor([0, 2, 3]),
        SceneEntityCfg("sand"),
        parameter_ranges={"friction": (0.3, 0.9), "density": (1000.0, 3000.0)},
    )

    friction = sand.data.particle_material("friction").torch.clone()
    density = sand.data.particle_material("density").torch.clone()
    selected = torch.tensor([0, 2, 3])
    # one value per environment, inside the bounds, and not the same value for every environment
    assert torch.all(friction[selected] == friction[selected, :1])
    assert torch.all((friction[selected] >= 0.3) & (friction[selected] <= 0.9))
    assert friction[selected, 0].unique().numel() == len(selected)
    assert torch.all((density[selected][:, [0, 2]] >= 1000.0) & (density[selected][:, [0, 2]] <= 3000.0))
    assert torch.all(density[selected, 0] == density[selected, 2])
    # kinematic particles stay without mass, and the environment that was not selected is untouched
    assert torch.all(density[:, 1] == 0.0)
    assert torch.equal(friction[1], friction_before[1])

    # None selects all environments. Half of a log-uniform sample lies below the geometric mean of its bounds;
    # of a uniform sample, 3 % would.
    samples = []
    for _ in range(50):
        randomize_mpm_material(
            env,
            None,
            SceneEntityCfg("sand"),
            parameter_ranges={"young_modulus": (1.0e6, 1.0e9)},
            distribution="log_uniform",
        )
        samples.append(sand.data.particle_material("young_modulus").torch[:, 0].clone())
    modulus = torch.cat(samples)
    assert torch.all((modulus >= 1.0e6) & (modulus <= 1.0e9))
    assert 0.3 < (modulus < 10.0**7.5).float().mean() < 0.7


def test_invalid_requests_are_rejected_before_anything_is_written(env):
    """A wrong range, distribution or asset raises and leaves the material as it was."""
    sand = env.scene["sand"]
    names = ("friction", "young_modulus", "density")
    before = {name: sand.data.particle_material(name).torch.clone() for name in names}
    requests = [
        ("sand", {"parameter_ranges": {"friction": (0.9, 0.3)}}, ValueError),
        ("sand", {"parameter_ranges": {"friction": (0.3, float("inf"))}}, ValueError),
        ("sand", {"parameter_ranges": {"density": (0.0, 2000.0)}}, ValueError),
        ("sand", {"parameter_ranges": {"young_modulus": (0.0, 1.0e9)}, "distribution": "log_uniform"}, ValueError),
        ("sand", {"parameter_ranges": {"friction": (0.3, 0.9)}, "distribution": "gaussian"}, ValueError),
        ("robot", {"parameter_ranges": {"friction": (0.3, 0.9)}}, TypeError),
    ]
    for asset, params, error in requests:
        with pytest.raises(error):
            randomize_mpm_material(env, None, SceneEntityCfg(asset), **params)
        for name in names:
            assert torch.equal(sand.data.particle_material(name).torch, before[name]), (params, name)
