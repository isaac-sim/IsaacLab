.. _newton-using-mpm:

Implicit MPM
============

Newton's implicit Material Point Method (MPM) solver models particle materials
such as sand, snow, and other granular media. Isaac Lab integrates it as a
Newton solver configuration, a particle asset type, and an optional coupling
with rigid-body solvers. MPM support and rigid--MPM coupling are experimental.

Start with `Examples and tasks`_ for runnable scenes. See :ref:`newton-tuning-mpm`
for resolution, convergence, material settings, and the nearly rigid MPM limit.


Examples and tasks
------------------

These examples and demos introduce MPM construction and interaction. They
default to the Newton visualizer for interactive viewing. The simulation runs on ``cuda:0`` by
default. Pass ``--device cuda:N`` to select a different GPU.

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: Granular drop

      .. raw:: html

         <video autoplay loop muted playsinline controls preload="metadata" style="width:100%;">
           <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/physics/mpm/mpm_granular.mp4" type="video/mp4">
         </video>

      .. code-block:: bash

         uv run isaaclab example mpm-granular

   .. grid-item-card:: Two-way sphere pit

      .. raw:: html

         <video autoplay loop muted playsinline controls preload="metadata" style="width:100%;">
           <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/physics/mpm/mpm_two_way.mp4" type="video/mp4">
         </video>

      .. code-block:: bash

         uv run isaaclab example mpm-two-way-coupling

   .. grid-item-card:: Snowball smash

      .. raw:: html

         <video autoplay loop muted playsinline controls preload="metadata" style="width:100%;">
           <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/physics/mpm/mpm_snowball.mp4" type="video/mp4">
         </video>

      .. code-block:: bash

         uv run isaaclab demo snowball-smash

   .. grid-item-card:: Teapot fill

      .. raw:: html

         <video autoplay loop muted playsinline controls preload="metadata" style="width:100%;">
           <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/physics/mpm/mpm_teapot_particles.mp4" type="video/mp4">
         </video>

      .. code-block:: bash

         uv run isaaclab demo teapot-fill --fluid_render_mode particles

.. _franka-pour-reset-artifact:

Franka Pour
^^^^^^^^^^^

The ``IsaacContrib-Franka-Pour`` task restores episodes from a reset artifact
containing the connected 14-phase reset distribution. The canonical 20,000-row
artifact downloads from the standard Isaac Lab asset root on first use, so
training needs no artifact setup:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl --task IsaacContrib-Franka-Pour \
     --num_envs 2048

The checked-in generator remains the executable reference for reproducing or
customizing the distribution. It takes about two minutes on an L40S-class GPU
and writes a local artifact that can be selected explicitly:

.. code-block:: bash

   uv run python scripts/tools/generate_franka_pour_reset_dataset.py
   uv run isaaclab train --rl_library rsl_rl --task IsaacContrib-Franka-Pour \
     --num_envs 2048 \
     env.reset_dataset_path=datasets/franka_pour/reset_dataset.pt

The task validates the payload's stored content digest automatically. Setting
``ISAACSIM_ASSET_ROOT`` redirects the canonical artifact to a compatible local
or self-hosted asset tree. Digest pinning remains available for custom
reproducible experiments.

The source uses a non-colliding analytic fill volume whose height is controlled
by ``env.source_fill_level`` in ``(0, 1]``. The default ``0.70`` fills roughly
70% of the cup height; the particle count follows the requested fill level
while voxel size and particle spacing stay fixed.
``env.pour_target_frac`` independently controls the fraction of that live
payload that must reach the receiver.

Play a checkpoint with the canonical task configuration; no external
callback or particle override is required:

.. code-block:: bash

   uv run isaaclab play --rl_library rsl_rl --task IsaacContrib-Franka-Pour \
     --checkpoint /path/to/model.pt --num_envs 1 --visualizer newton


Coupling with rigid bodies
--------------------------

On its own, the MPM solver advances only particles. Rigid bodies act as
colliders whose motion comes from elsewhere, such as kinematic pose writes, and
the material does not push back on them.

Two-way interaction uses the experimental coupler in
:mod:`isaaclab_newton.physics.coupling`. A
:class:`~isaaclab_newton.physics.coupling.CouplerProxyCfg` partitions one Newton model
into named entries:

* a rigid entry, for example MJWarp, that owns the robot or object bodies;
* an MPM entry that owns the particles and must set ``in_place=True``; and
* a proxy mapping that exposes selected rigid bodies as colliders in the MPM
  entry and feeds the resulting impulses back to the rigid entry.

The ``mpm-two-way-coupling`` example, the ``snowball-smash`` demo, and the
Franka Pour task all use this pattern. See :ref:`newton-coupled-solvers` for
proxy and ADMM coupling, exchange modes, and tuning.


Data model
----------

Configuration and USD
^^^^^^^^^^^^^^^^^^^^^

An MPM material is a scene asset. :class:`~isaaclab_newton.assets.MPMObjectCfg`
extends the deformable-object configuration and takes a particle spawner:

* :class:`~isaaclab_newton.sim.spawners.mpm.MPMGridCfg` fills an axis-aligned local box with
  a particle lattice whose resolution follows ``voxel_size`` and
  ``particles_per_cell``.
* :class:`~isaaclab_newton.sim.spawners.mpm.MPMPointsCfg` places particles at explicit
  local positions, with optional velocities, masses, and radii.

Both spawners author schema-valid ``UsdGeom.Points`` simulation geometry. Grid
configurations still generate the lattice in Isaac Lab before authoring
explicit points, widths, velocities, and masses. Per-particle material values
come from :class:`~isaaclab_newton.sim.spawners.mpm.MPMParticleMaterialCfg` and are authored
with ``NewtonMPMMaterialAPI``. Damping [s] is authored as
``damping * young_modulus`` [Pa·s]. Solver-wide settings, including
``critical_fraction``, live on ``MPMSolverCfg``; the schema-representable ones
are authored with ``NewtonMPMSceneAPI`` on the physics scene prim.

MPM objects are cloned through Newton replication. Grid jitter is generated
once in asset-local coordinates with a fixed seed, so USD clones share the same
local particle distribution. Use reset events or domain randomization when each
environment needs an independent distribution.

Use the same voxel size for the solver grid and particle generator. Add the
generated object to an :class:`~isaaclab.scene.InteractiveSceneCfg` like any
other declarative asset:

.. code-block:: python

    import isaaclab.sim as sim_utils
    from isaaclab_newton.assets import MPMObjectCfg
    from isaaclab_newton.physics import MPMSolverCfg, NewtonCfg
    from isaaclab_newton.sim.spawners.mpm import MPMGridCfg

    voxel_size = 0.02

    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 100.0,
        physics=NewtonCfg(
            solver_cfg=MPMSolverCfg(
                voxel_size=voxel_size,
                max_iterations=100,
                tolerance=1.0e-4,
            ),
            num_substeps=2,
        ),
    )

    media = MPMObjectCfg(
        prim_path="{ENV_REGEX_NS}/Media",
        spawn=MPMGridCfg(
            lower=(-0.1, -0.1, 0.0),
            upper=(0.1, 0.1, 0.2),
            voxel_size=voxel_size,
            particles_per_cell=2.0,
            particle_placement="cell_center",
        ),
    )

Runtime asset
^^^^^^^^^^^^^

:class:`~isaaclab_newton.assets.MPMObject` implements Isaac Lab's
deformable-object interface, so scene reset, update, and state workflows treat
it like other deformables. Each environment instance holds the same number of
particles, reported by ``particles_per_object``.
:class:`~isaaclab_newton.assets.MPMObjectData` exposes particle positions,
velocities, and combined state in the simulation world frame through
``particle_pos_w``, ``particle_vel_w``, and ``particle_state_w``. The
deformable ``nodal_*`` properties are aliases of these. ``root_pos_w`` and
``root_vel_w`` are per-instance means over the particles. Position, velocity,
and state writers apply immediately. Deformable kinematic targets are not
supported.


Configuration reference
-----------------------

The generated :class:`~isaaclab_newton.physics.MPMSolverCfg` reference is the
source of truth for fields and defaults. The fields group as follows:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Group
     - Fields
     - Effect
   * - Resolution
     - ``voxel_size``, and ``particles_per_cell`` on the spawner
     - Background-grid and particle resolution, which set accuracy, active
       cells, and memory use.
   * - Grid storage
     - ``grid_type``, ``grid_padding``, ``max_active_cell_count``, the
       ``max_*_node_count`` limits, and ``separate_worlds``
     - Sparse, dense, or fixed grid allocation, reserved capacity, and
       whether each world uses its own local grid.
   * - Rheology solve
     - ``max_iterations``, ``tolerance``, ``solver``, and ``warmstart_mode``
     - Iteration cap, convergence tolerance, the solver or warm-start
       sequence, and warm-start source.
   * - Discretization
     - ``transfer_scheme``, ``integration_scheme``, ``velocity_basis``,
       ``strain_basis``, and ``collider_basis``
     - Particle-grid transfer, shape-function support, and the basis
       functions for each field.
   * - Material and background
     - ``critical_fraction`` and ``air_drag``
     - Solver-global yield-surface collapse and numerical drag for empty
       space.
   * - Colliders
     - ``collider_velocity_mode``, ``collider_normal_from_sdf_gradient``,
       and ``project_outside_colliders``
     - Collider velocity and normal computation, and an optional post-substep
       projection of particles out of colliders.
   * - Particle activity
     - ``sleeping``, ``sleep_velocity_threshold``, ``sleep_time``, and ``max_active_particle_count``
     - :ref:`Sleep quiet patches and bound particle evaluation <newton-mpm-sleeping>` for settled beds.
   * - Streaming
     - ``MPMObjectCfg.streaming``
     - :ref:`Follow moving bodies and retain tracks with a tile cache <newton-mpm-streaming>`.

The implicit solve already resolves collider contact. ``project_outside_colliders``
adds a hard post-step correction for particles that remain inside colliders;
use it only when that geometric correction is intentional, and not as a
substitute for valid initial states, collision geometry, or a stable timestep.

CUDA graph capture
^^^^^^^^^^^^^^^^^^

CUDA graph capture of the MPM step is available only when the grid has
capture-stable storage:

* a ``"fixed"`` grid with a positive ``max_active_cell_count``; or
* a ``"sparse"`` grid with a positive ``max_active_cell_count``,
  ``grid_padding=0``, and a ``"Q1"`` or ``"B2"`` velocity basis. The strain basis must
  start with ``"pic"`` or be one of ``"P0"``, ``"P1d"``, ``"Q1d"``, or
  ``"Q1"``. The collider basis must start with ``"pic"`` or be one of
  ``"Q1"``, ``"S2"``, or ``"S3"``.

Dense grids and unbounded grids run without capture.

.. _newton-mpm-sleeping:

Sleeping and compact evaluation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Sleeping removes quiet patches from grid transfers and holds a stationary support layer
around moving sand. A disturbance also wakes the occupied column directly above it.
Start with settled material and compare forces against full evaluation before narrowing the wake region.

.. note::

   The pinned Newton build lacks both options. Sleeping requires
   `Newton #6043 <https://github.com/newton-physics/newton/pull/6043>`_ and bounded
   evaluation requires `Newton #6042 <https://github.com/newton-physics/newton/pull/6042>`_.
   With both changes installed, run ``uv run --no-sync isaaclab example mpm-sleeping --sleeping``.

.. code-block:: python

    from isaaclab_newton.physics import MPMSolverCfg

    solver_cfg = MPMSolverCfg(
        sleeping=True,
        sleep_velocity_threshold=0.01,
        sleep_time=0.5,
        max_active_cell_count=32768,
        max_active_particle_count=16384,
    )

Before each substep, overwrite ``MPMSolver.particle_wake`` in place with one boolean per particle.
Cover the swept collider, its contact margin and any unsupported material across gaps or overhangs.
Register a state callback with ``sim.backend_manager.register_state_force_callback`` or override
``MPMSolver.step`` before calling ``super().step()`` as in ``examples/mpm/newton_mpm_sleeping.py``.
Particle motion and external forces also wake patches.

Sleeping requires standalone MPM with ``integration_scheme="pic"``, grid-based strain and contact
bases, and no collider projection. The default APIC transfer works. Flags and masses are
restored after each substep. A positive ``max_active_particle_count`` requires a rebuildable
sparse grid. It bounds evaluation slots while keeping full particle history in memory.
Include peak activity and support across all worlds. Without sleeping, a bed that starts
fully active needs room for every particle. Leave the limit at ``-1`` for full evaluation.

On capacity overflow, ``sim.step()`` raises. Discard the rollout and restore a valid state or
rebuild with a larger capacity. To clear the shared error on the existing solver, call
:func:`~isaaclab_newton.physics.reset_mpm_solver_state` for all worlds or a nonempty selection.
An empty selection and ordinary asset resets preserve the error.

.. _newton-mpm-streaming:

Streaming a particle pool
^^^^^^^^^^^^^^^^^^^^^^^^^

Install a Newton build containing the
`streaming helper <https://github.com/newton-physics/newton/pull/6056>`_ and
`tile cache <https://github.com/newton-physics/newton/pull/6057>`_. The pinned Newton build lacks these APIs.

For terrain much larger than the region a robot disturbs, spawn only a pool of particles and let it follow
a tracked body. Set :attr:`~isaaclab_newton.assets.MPMObjectCfg.streaming` of the material's object to a
:class:`~isaaclab_newton.assets.StreamingCfg`. The object creates the pool when the solver is initialized
and registers the pool's update before every solver step and the pinning of its margin after it. It takes
all particles of its solver, so the object must be the solver's only MPM object. :attr:`~isaaclab_newton.assets.MPMObject.streaming_pool`
gives the pool, and resetting the object also resets the pool of the selected environments.

The settings use these terms:

* The **patch** is the rectangle of sand that is simulated, centered on a tracked body.
* The **margin** is a ring of sand around the patch that is held in place and supports the patch's edge.
* The **pool** is the patch and its margin together: all the sand that is loaded for one tracked body.
* A **tile** is a square of the ground. The tiles are fixed; the patch moves by whole tiles.
* The **surface** is the set of collision shapes on which the sand lies.

Without a cache, sand that leaves the pool is recycled with fresh material, so tracks are not kept.
With a :class:`~isaaclab_newton.assets.ParticleCacheCfg`, leaving tiles are saved on the device and
restored when a pool returns, and several tracked bodies per environment can share one pool store. Spawn
the particles of a cached pool with
:class:`~isaaclab_newton.sim.spawners.mpm.StreamingMPMGridCfg`, which also reserves the spare simulation
slots. A coupled MPM entry must own all particles in model order. Set ``all_particles=True`` and leave
``particles`` empty.
The tile cache manages the active particle slots itself, so leave sleeping disabled with a cache.
If you change material density, set one value per environment so newly loaded sand inherits it.
Check that the pool fits its configured capacities. ``sim.step()`` reports a cache overflow or a missing surface.

The pool places its sand on the collision shapes named by
:attr:`~isaaclab_newton.assets.StreamingCfg.surface_prim_path`. When those shapes belong to the
environments, such as a test bed for each robot, every environment gets the surface of its own shapes.
A spawner box above zero rests the sand on the surface; a box below zero fills the layer under it.

:attr:`~isaaclab_newton.assets.ParticleCacheCfg.cache_property` selects which particle properties a saved
tile keeps, for example ``["particle_qd", "particle_stress"]``. Properties that are left out take no
memory in the store, and returning sand gets their default material state.

With ``visual_surface`` set on the pool's spawner, the Newton visualizers draw the pool as a surface and,
for a cached pool, also the sand it has left behind, so tracks stay visible after the pool moves on. The
surface of that sand is rebuilt only when the pool moves. Ground that no pool has reached yet has no
particles; it is drawn as a sheet that follows the surface at the height of untouched sand, and the rim of
the sand's surface is blended into it.

The streaming example drags a sphere through such a pool, on one ground mesh shared by all environments or
on a sand box in each environment:

.. code-block:: bash

   uv run --no-sync isaaclab -p examples/mpm/newton_mpm_streaming.py
   uv run --no-sync isaaclab -p examples/mpm/newton_mpm_streaming.py --surface sandbox --num_envs 4

Several tracked bodies in one environment share the pool's slots and its tile cache. In this example six spheres
write a word in the sand, one letter each, every sphere followed by its own pool:

.. code-block:: bash

   uv run --no-sync isaaclab -p examples/mpm/newton_mpm_streaming_multiobject.py

Resets
^^^^^^

With sleeping enabled, ``MPMObject.reset()`` and ``reset_mpm_solver_state()`` mark the selected
worlds as settled. Rigid-body and articulation writes leave the sleep timers unchanged.

With the MPM solver alone, automatic asset resets leave solver history
untouched, because worlds that share one grid cannot have their history reset
individually. Under a coupler, automatic resets go through the coupled
solver's reset, which passes the per-world reset mask to every entry, including
the MPM entry. Tasks that need an exact history reset, such as Franka Pour, use
independent MPM worlds (``separate_worlds=True``) and call
:func:`~isaaclab_newton.physics.reset_mpm_solver_state` on the physics
manager's backend after writing their complete state. In a coupled run, this also resets the coupled
solver's history.

Try the :ref:`interactive MPM demo <interactive-demo-mpm>` to compare material
references and adjust stiffness, cohesion, friction, and hardening on a
repeatable particle drop.


Rendering a particle surface
----------------------------

MPM simulation state remains a set of particles. Surface reconstruction is an
optional visualization pass: it does not change particle motion, collisions, or
material behavior. Run the teapot demo to compare the available modes:

.. code-block:: bash

   # Reconstructed surface
   uv run isaaclab demo teapot-fill \
     --visualizer newton --fluid_render_mode surface
   # Surface and source particles together
   uv run isaaclab demo teapot-fill \
     --visualizer newton --fluid_render_mode both

The teapot demo uses the Newton visualizer and defaults to the reconstructed surface. Select
``particles`` or ``both`` to inspect the source MPM state. Its ``--visualizer`` / ``--viz``
option accepts only ``newton``; omit the option to use that default.

For a path-traced surface, use the surface-reconstruction tutorial, which starts the Newton window in RTX:

.. code-block:: bash

   uv run --extra ovrtx python scripts/tutorials/08_mpm/surface_reconstruction.py \
     --visualizer newton --initial_renderer rtx --fluid_render_mode surface

Surface rendering is available in the Newton visualizer, with OpenGL or RTX rendering.

.. raw:: html

   <video autoplay loop muted playsinline controls preload="metadata" style="width:100%; max-width:960px;">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/physics/mpm/mpm_surface_reconstruction.mp4" type="video/mp4">
   </video>

This recording demonstrates rendering appearance, not a different
constitutive model.

The teapot demo configures ``newton.geometry.ParticleSurface`` after
``sim.reset()`` and updates the mesh before ``sim.step_visualization()``. Its renderer
captures extraction on CUDA when enabled and stages the dynamic mesh inside
the viewer's frame lifecycle.

Tune reconstruction independently from the simulation:

* ``voxel_size`` controls surface detail and memory use. It can be smaller than
  the MPM solver voxel size.
* ``kernel_radius`` controls how far each particle contributes to the surface.
  Start near three times the particle spacing.
* ``max_grid_cells`` provides fixed-capacity storage for CUDA graph capture.
  Increase it if the reconstructed domain outgrows the reserved grid.
* Anisotropic kernels preserve sheets and stretched fluid features better, but
  cost more than isotropic kernels.

Set :attr:`~isaaclab_newton.sim.spawners.mpm.MPMParticleSpawnerCfg.visual_surface` to a
:class:`~isaaclab_newton.sim.spawners.mpm.ParticleSurfaceCfg` to let Newton GL or RTX reconstruct each
material's surface on every rendered frame.

.. code-block:: python

   sand = MPMObjectCfg(
       prim_path="{ENV_REGEX_NS}/Sand",
       spawn=MPMGridCfg(
           ...,
           visual_surface=ParticleSurfaceCfg(voxel_size=0.05, max_grid_cells=1 << 20),
       ),
   )

Environments register their scene automatically. In a standalone script, call
:meth:`sim.register_interactive_scene(scene) <isaaclab.sim.SimulationContext.register_interactive_scene>`
before ``sim.reset()`` so the viewer can find the materials. The Newton viewers control particle visibility
globally, so set ``visual_surface`` on all visible MPM materials or on none. The granular example shows two
sand materials with different surface colors.

.. code-block:: bash

   uv run isaaclab example mpm-granular --surface --viz newton
   uv run --extra ovrtx isaaclab example mpm-granular --surface --viz newton_rtx

For full control over the reconstruction, pass a configured
``newton.geometry.ParticleSurface`` to ``ParticleSurfaceRenderer`` yourself after
``sim.reset()``. Call ``update()`` before ``sim.step_visualization()`` to extract and stage
the current mesh. The renderer handles CUDA graph capture, empty surfaces,
inactive particles, and dynamic topology:

.. dropdown:: ``ParticleSurfaceRenderer`` implementation
   :icon: code

   .. literalinclude:: ../../../source/isaaclab_visualizers/isaaclab_visualizers/newton/particle_surface.py
      :language: python
      :pyobject: ParticleSurfaceRenderer


How MPM fits into the Newton backend
------------------------------------

Selecting :class:`~isaaclab_newton.physics.MPMSolverCfg` as the ``solver_cfg`` of
:class:`~isaaclab_newton.physics.NewtonCfg` constructs Newton's ``SolverImplicitMPM``. The solver
represents material as particles and solves its rheology implicitly on a
background voxel grid. The MPM configuration sets up the Newton backend as
follows:

* It advances particles in place on a single Newton state rather than double
  buffering state.
* It resolves collider contact inside the implicit solve. It does not use
  Newton's collision pipeline.
* It treats rigid geometry as colliders. It is not a rigid-body or
  articulation dynamics solver, and it does not accept external rigid-body
  forces. Kinematic bodies are given zero mass before the model is finalized,
  and convex meshes are passed to the solver as triangle meshes.


Limitations
-----------

* Coupled MPM entries must step in place and do not support
  ``project_outside_colliders``.
