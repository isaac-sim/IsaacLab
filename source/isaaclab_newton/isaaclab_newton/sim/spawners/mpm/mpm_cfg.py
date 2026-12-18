# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import MISSING
from typing import Literal

import numpy as np

from isaaclab.sim.spawners.materials.visual_materials_cfg import VisualMaterialCfg
from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.utils import configclass


@configclass
class MPMParticleMaterialCfg:
    """Per-particle material values consumed by Newton's implicit MPM solver.

    The spawner authors these values on a physics-purpose USD material carrying
    ``NewtonMPMMaterialAPI``. Density is also used when a particle generator
    derives mass.

    The defaults model a dry sand-like granular material.
    """

    density: float = 1000.0
    """Particle material density [kg/m^3] used to derive particle mass."""

    young_modulus: float = 1.0e15
    """Young's modulus [Pa]."""

    poisson_ratio: float = 0.3
    """Dimensionless Poisson's ratio for elasticity."""

    viscosity: float = 0.0
    """Plastic viscosity [Pa·s]."""

    friction: float = 0.68
    """Dimensionless particle friction coefficient."""

    damping: float = 0.0
    """Elastic damping relaxation time [s]."""

    yield_pressure: float = 1.0e12
    """Pressure at which the material yields [Pa]."""

    tensile_yield_ratio: float = 0.0
    """Dimensionless tensile-to-compressive yield ratio."""

    yield_stress: float = 0.0
    """Von Mises yield stress [Pa]."""

    hardening: float = 0.0
    """Dimensionless plastic hardening factor."""

    dilatancy: float = 0.0
    """Dimensionless granular dilatancy factor."""

    hardening_rate: float = 1.0
    """Dimensionless plastic hardening rate."""

    softening_rate: float = 1.0
    """Dimensionless plastic softening rate."""


@configclass
class ParticleSurfaceCfg:
    """Surface drawn in place of the individual particles of an MPM material.

    The surface is an isosurface of the particles' density, reconstructed on the device by
    :class:`newton.geometry.ParticleSurface` on every rendered frame.
    """

    voxel_size: float = MISSING
    """Edge length of the reconstruction grid [m]. Smaller values resolve more detail and cost more."""

    kernel_radius: float | None = None
    """Radius within which a particle contributes to the density [m]. None lets Newton choose it."""

    threshold: float = 0.25
    """Density level at which the surface is placed."""

    anisotropic: bool = False
    """Stretch each particle's kernel along its neighborhood, which sharpens thin sheets and edges."""

    field_smooth_iterations: int = 0
    """Smoothing passes over the density before the surface is extracted."""

    mesh_smooth_iterations: int = 0
    """Smoothing passes over the extracted mesh."""

    max_grid_cells: int | None = None
    """Capacity of the reconstruction grid, in cells of all environments together.

    With a capacity the reconstruction is captured as a CUDA graph. None sizes the grid on every frame, which
    reads back from the device and is slower.
    """

    color: tuple[float, float, float] = (0.7, 0.6, 0.4)
    """RGB color of the surface."""

    opacity: float = 1.0
    """Opacity of the surface, from 0 (transparent) to 1."""

    roughness: float = 0.5
    """Roughness of the surface, from 0 (mirror) to 1."""


@configclass
class MPMParticleSpawnerCfg(SpawnerCfg):
    """Base configuration for declarative Newton MPM particle generation.

    Particle geometry and material properties are authored in USD and imported
    through Newton's normal USD path during scene replication.
    """

    func: Callable | str = "{DIR}.mpm:spawn_mpm_particles"

    material: MPMParticleMaterialCfg = MPMParticleMaterialCfg()
    """Physical material values applied to generated particles."""

    visual_color: Sequence[float] = (0.7, 0.6, 0.4)
    """RGB display color for particle visualization."""

    visual_material: VisualMaterialCfg | None = None
    """Optional visual-material spawner configuration bound to each particle cloud."""

    visual_update_frequency: int = 1
    """USD-stage particle visualization update frequency in render frames."""

    visual_surface: ParticleSurfaceCfg | None = None
    """Draw the material as a surface instead of individual particles. None draws the particles.

    The Newton GL and RTX visualizers reconstruct the surface of the material's own particles on every frame
    they draw; other visualizers do not draw the material. They find the material through the scene, so its
    :class:`~isaaclab_newton.assets.MPMObject` has to be part of an :class:`~isaaclab.scene.InteractiveScene`
    that is registered with :meth:`~isaaclab.sim.SimulationContext.register_interactive_scene`, as the
    environments do for their scene.
    Each MPM material of a scene has its own surface, with its own settings. Set this on every
    MPM material of a scene or on none: these visualizers show or hide all particles together, so a material
    without a surface is not drawn when another has one. A material that is not :attr:`visible` has no surface
    either.
    """


@configclass
class MPMGridCfg(MPMParticleSpawnerCfg):
    """Generate a regular MPM particle lattice in an axis-aligned local box."""

    lower: Sequence[float] = MISSING
    """Lower local-space corner [m], shape ``(3,)``."""

    upper: Sequence[float] = MISSING
    """Upper local-space corner [m], shape ``(3,)``."""

    voxel_size: float = MISSING
    """Target MPM voxel size [m], used with :attr:`particles_per_cell` to choose lattice resolution."""

    particles_per_cell: float = 1.0
    """Particle resolution multiplier applied independently along each axis.

    For example, ``2`` doubles the lattice resolution along every axis and
    therefore creates approximately eight times as many particles in 3D.
    """

    particle_placement: Literal["boundary", "cell_center"] = "boundary"
    """Particle placement convention.

    ``"boundary"`` preserves the original behavior by emitting particles on
    both box boundaries. ``"cell_center"`` emits one equal-volume particle at
    each lattice-cell center, so derived particle masses sum to the requested
    box mass.
    """

    jitter: float = 0.0
    """Width of Isaac Lab's uniform per-axis jitter interval [m].

    Isaac Lab samples each local position component in ``[-jitter / 2, jitter / 2]``
    once with a fixed seed. USD clones share the authored local offsets.
    """

    mass: float | None = None
    """Per-particle mass [kg].

    If ``None``, mass is derived from the generated lattice-cell volume and
    :attr:`material` density.
    """

    radius: float | None = None
    """Particle radius [m].

    If ``None``, cell-centered placement uses the equal-volume radius whose
    represented cube volume matches the lattice-cell volume. Boundary placement
    uses half the largest lattice-cell size.
    """

    def get_particle_count(self) -> int:
        """Number of particles of the lattice."""
        # Imported here so that importing the configuration does not load the simulation utilities.
        from .mpm import _grid_parameters  # noqa: PLC0415

        return int(np.prod(_grid_parameters(self)[1]))

    def get_max_active_cell_count(self) -> int:
        """Estimate of the most MPM grid cells that hold particles of this box at one time.

        A cell of the MPM grid is active while it holds a particle. The estimate is the number of cells of size
        :attr:`voxel_size` in the box grown by one cell on every side, which leaves room for material that heaps
        up or slumps, and it is never more than the number of particles. Multiply it by the number of
        environments for :attr:`~isaaclab_newton.physics.MPMSolverCfg.max_active_cell_count`. Material that
        moves further than one cell out of the box, such as a column that collapses, needs more cells.
        """
        cells = self._get_box_cell_count(self.voxel_size, margin=1)
        return min(cells, self.get_particle_count())

    def get_max_surface_cell_count(self) -> int:
        """Estimate of the most cells that the drawn surface of this box needs at one time.

        Newton reconstructs the surface on a grid of :attr:`ParticleSurfaceCfg.voxel_size` that reaches the kernel
        radius plus three cells beyond the particles. The estimate is the number of cells of that grid around
        the box grown by one MPM cell on every side, as in :meth:`get_max_active_cell_count`. Multiply it by the
        number of environments for :attr:`ParticleSurfaceCfg.max_grid_cells`.
        """
        surface = self.visual_surface
        kernel_radius = 3.0 * surface.voxel_size if surface.kernel_radius is None else surface.kernel_radius
        reach = kernel_radius + 3.0 * surface.voxel_size + self.voxel_size
        return self._get_box_cell_count(surface.voxel_size, margin=int(np.ceil(reach / surface.voxel_size - 1.0e-6)))

    def _get_box_cell_count(self, voxel_size: float, margin: int) -> int:
        """Number of cells of size ``voxel_size`` [m] in the box grown by ``margin`` cells on every side."""
        extent = np.asarray(self.upper, dtype=float) - np.asarray(self.lower, dtype=float)
        # the tolerance keeps a box of a whole number of cells from gaining a cell through rounding
        cells = np.ceil(extent / voxel_size - 1.0e-6).astype(int) + 2 * margin
        return int(np.prod(cells))


@configclass
class MPMPointsCfg(MPMParticleSpawnerCfg):
    """Generate MPM particles from explicit local-space positions."""

    positions: Sequence[Sequence[float]] = MISSING
    """Local-space particle positions [m], shape ``(num_particles, 3)``."""

    velocities: Sequence[Sequence[float]] | None = None
    """Local-space particle velocities [m/s], shape ``(num_particles, 3)``.

    If ``None``, all initial velocities are zero.
    """

    mass: float | Sequence[float] = 1.0
    """Positive particle masses [kg], either scalar or one value per particle."""

    radius: float | Sequence[float] = 0.01
    """Positive particle radii [m], either scalar or one value per particle."""
