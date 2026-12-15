# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Material parameters of an MPM object reach the Newton model for its own particles only."""

from types import SimpleNamespace

import newton
import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.assets import MPMObject
from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData
from isaaclab_newton.physics import NewtonManager
from newton.solvers import SolverImplicitMPM

pytestmark = pytest.mark.kitless

PARTICLES = 3
"""Particles of the object in each environment; each environment also holds one particle that is not the object's."""


@pytest.fixture
def mpm_object():
    """An MPM object over two environments, bound to a Newton model without a simulation."""
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    for _ in range(2):
        world = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(world)
        # the second particle of the object is kinematic, the last particle belongs to something else
        for i in range(PARTICLES + 1):
            world.add_particle(pos=(float(i), 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.0 if i == 1 else 1.0, radius=0.05)
        builder.add_world(world)
    model = builder.finalize(device="cpu")

    manager = object.__new__(NewtonManager)
    manager.backend = SimpleNamespace(model=model, model_changes=set(), device="cpu")
    asset = object.__new__(MPMObject)
    asset._backend_manager, asset._device, asset._check_shapes = manager, "cpu", True
    asset._num_instances, asset._particles_per_object = 2, PARTICLES
    asset._particle_offsets = wp.array([0, PARTICLES + 1], dtype=wp.int32, device="cpu")
    asset._ALL_INDICES = wp.array([0, 1], dtype=wp.int32, device="cpu")
    asset._ALL_ENV_MASK = wp.ones(2, dtype=wp.bool, device="cpu")
    asset._data = MPMObjectData(asset._particle_offsets, PARTICLES, 2, "cpu", backend_manager=manager)
    return asset


def test_material_is_written_for_the_selected_environments_only(mpm_object):
    """Index and mask writes change the object's particles of the chosen environments and notify the solver."""
    model, backend = mpm_object._backend_manager.backend.model, mpm_object._backend_manager.backend
    friction_before = model.mpm.friction.numpy().copy()

    # one value for all particles of the second environment
    mpm_object.set_material_index(material={"friction": torch.tensor([[0.9]])}, env_ids=[1])
    friction = model.mpm.friction.numpy()
    np.testing.assert_allclose(friction[4:7], 0.9)
    np.testing.assert_array_equal(friction[[0, 1, 2, 3, 7]], friction_before[[0, 1, 2, 3, 7]])
    assert backend.model_changes == {newton.ModelFlags.PARTICLE_PROPERTIES}

    # one value per particle, for the masked environment
    values = wp.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=wp.float32, device="cpu")
    mask = wp.array([True, False], dtype=wp.bool, device="cpu")
    mpm_object.set_material_mask(material={"friction": values}, env_mask=mask)
    friction = model.mpm.friction.numpy()
    np.testing.assert_allclose(friction[0:3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(friction[4:7], 0.9)
    np.testing.assert_allclose(mpm_object.data.particle_material("friction").warp.numpy(), [[0.1, 0.2, 0.3], [0.9] * 3])

    # a request with one invalid entry writes nothing, in either setter
    backend.model_changes.clear()
    friction_before = model.mpm.friction.numpy().copy()
    request = {"friction": torch.tensor([[0.7]]), "stiffness": torch.tensor([[1.0]])}
    with pytest.raises(ValueError, match="Unknown MPM material parameter"):
        mpm_object.set_material_index(material=request, env_ids=[0])
    with pytest.raises(ValueError, match="Unknown MPM material parameter"):
        mpm_object.set_material_mask(material={name: values.expand(2, 1) for name, values in request.items()})
    np.testing.assert_array_equal(model.mpm.friction.numpy(), friction_before)
    assert backend.model_changes == set()


def test_density_sets_the_masses_and_keeps_kinematic_particles(mpm_object):
    """A density becomes mass at the particle's radius; particles without mass stay kinematic."""
    model = mpm_object._backend_manager.backend.model
    volume = 8.0 * 0.05**3

    mpm_object.set_material_index(material={"density": torch.tensor([[2000.0], [3000.0]])})

    np.testing.assert_allclose(model.particle_mass.numpy()[[0, 1, 2]], [2000.0 * volume, 0.0, 2000.0 * volume])
    np.testing.assert_allclose(model.particle_mass.numpy()[[4, 5, 6]], [3000.0 * volume, 0.0, 3000.0 * volume])
    np.testing.assert_allclose(model.particle_inv_mass.numpy()[[0, 1]], [1.0 / (2000.0 * volume), 0.0])
    # the particles that are not the object's keep their mass
    np.testing.assert_array_equal(model.particle_mass.numpy()[[3, 7]], [1.0, 1.0])
    np.testing.assert_allclose(
        mpm_object.data.particle_material("density").warp.numpy(), [[2000.0, 0.0, 2000.0], [3000.0, 0.0, 3000.0]]
    )

    # a density that is not positive and finite leaves the masses as they are
    mass, inv_mass = model.particle_mass.numpy().copy(), model.particle_inv_mass.numpy().copy()
    mpm_object.set_material_index(material={"density": torch.tensor([[0.0], [float("nan")]])})
    mpm_object.set_material_mask(material={"density": torch.tensor([[-1.0], [float("inf")]])})
    np.testing.assert_array_equal(model.particle_mass.numpy(), mass)
    np.testing.assert_array_equal(model.particle_inv_mass.numpy(), inv_mass)
