# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.assets.deformable_object.deformable_object_cfg import DeformableObjectCfg
from isaaclab.utils import configclass

from isaaclab_newton.sim.spawners.mpm import MPMParticleSpawnerCfg

if TYPE_CHECKING:
    from .mpm_object import MPMObject


@configclass
class ParticleCacheCfg:
    """Tile cache of a streaming particle pool.

    Leaving tiles are saved and restored on return; tiles visited for the first time come from a
    template settled once at startup.
    """

    simulation_capacity_multiplier: float = 2.0
    """Simulation slots divided by the particles the patch needs; at least 1."""

    max_cached_particles_per_env: int = 500_000
    """Maximum saved particle records per environment. Exhaustion raises."""

    max_visited_tiles_per_env: int = 4096
    """Maximum distinct tiles remembered per environment, including empty tiles. Exhaustion raises."""

    settle_time_s: float = 2.5
    """Duration of the one-time template settling run [s]."""

    settle_speed: float = 0.03
    """Fastest particle allowed at the end of the settling run [m/s]. Exceeding it raises."""

    cache_property: list[str] | None = None
    """Particle properties a saved tile keeps besides the particle positions; None keeps all of them.

    Any of ``"particle_qd"`` (velocity), ``"particle_qd_grad"`` (velocity gradient),
    ``"particle_elastic_strain"``, ``"particle_Jp"`` (plastic volume ratio), ``"particle_stress"`` and
    ``"particle_transform"``. A property that is left out takes no memory in the store, and sand that returns
    to the pool gets that property's default material state.
    """


@configclass
class StreamingCfg:
    """Pool of particles that follows tracked bodies over a surface.

    The terms used by these settings:

    * **Patch**: the rectangle of sand that is simulated, of size :attr:`patch_size`, centered on a tracked body.
    * **Margin**: a ring of sand of width :attr:`patch_margin` around the patch. It is held in place and
      supports the sand at the patch's edge.
    * **Pool**: the patch and its margin together, of size :attr:`pool_size`. It is all the sand that is
      loaded for one tracked body.
    * **Tile**: a square of side :attr:`tile_size`. The tiles are fixed on the ground. The patch moves by
      whole tiles, and a :attr:`particle_cache` saves and restores the sand tile by tile.
    * **Surface**: the collision shapes named by :attr:`surface_prim_path`, on which the sand lies. A pool
      stays within the extent of its surface.

    The pool never creates particles: the object's spawner must spawn the particles of the whole pool. Set
    these settings as :attr:`MPMObjectCfg.streaming`; the object creates the pool when the solver is
    initialized.
    """

    tracked_body_names: str | list[str] = "base"
    """Body (or bodies) whose XY position the patch center follows, snapped to :attr:`tile_size`."""

    surface_prim_path: str = MISSING
    """Prim path of the collision shapes on which the pool's particles are placed, as a regular expression.

    The expression is matched in full against the shape prim paths, for example
    ``"/World/envs/env_.*/TestBed/.*"`` for a test bed in every environment. Shapes that belong to the
    environments give each environment its own surface; shapes outside them give one surface shared by all.
    Shapes on a rigid body are taken at the body's initial pose and do not follow it.
    """

    patch_size: tuple[float, float] = MISSING
    """XY size of the patch [m]: the sand that is simulated. The particle layer depth comes from the spawner."""

    tile_size: float = 0.2
    """Side of the square tiles into which the ground is divided [m].

    The tiles are fixed on the ground. The patch covers a whole number of them and moves by whole tiles, and
    a tile cache saves and restores the sand tile by tile. With a tile cache, use the same value as the
    spawner's :attr:`~isaaclab_newton.sim.spawners.mpm.StreamingMPMGridCfg.tile_size`.
    """

    patch_margin: float = 0.2
    """Width of the margin around the patch [m]: sand that is loaded but held in place. The pool's size is
    ``patch_size + 2 * patch_margin``."""

    particle_cache: ParticleCacheCfg | None = None
    """How the particle states that leave the pool are kept and reused. None keeps a fixed pool whose reused
    particles get the default state; otherwise leaving tiles are saved and restored on return."""

    @property
    def pool_size(self) -> tuple[float, float]:
        """XY size of the pool [m]: the patch plus its margin on both sides."""
        return (self.patch_size[0] + 2.0 * self.patch_margin, self.patch_size[1] + 2.0 * self.patch_margin)


@configclass
class MPMObjectCfg(DeformableObjectCfg):
    """Configuration parameters for a Newton MPM particle object."""

    cloning_contexts: tuple[str | type, ...] | None = ("isaaclab_newton.cloner:NewtonReplicateContext",)
    """Physics cloning context for the MPM object: Newton replication.

    The authored simulation points are USD-clonable. A separate mutable particle
    cloud mirrors the simulated positions for renderer compatibility.
    """

    class_type: type[MPMObject] | str = "{DIR}.mpm_object:MPMObject"

    spawn: MPMParticleSpawnerCfg = MISSING
    """Particle generation configuration for this MPM object."""

    streaming: StreamingCfg | None = None
    """Makes the object's particles a pool that follows tracked bodies; None keeps every particle in place.

    The pool takes all particles of its MPM solver, so the object must be the solver's only MPM object. With
    a tile cache, spawn the particles with :class:`~isaaclab_newton.sim.spawners.mpm.StreamingMPMGridCfg`.
    """
