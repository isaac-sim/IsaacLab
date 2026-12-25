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

Sleeping and bounded working sets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Particle sleeping omits quiet material from grid evaluation while preserving its state and constitutive
history in GPU memory. Particle motion, applied forces and approaching colliders wake material.
A stationary support halo surrounds the awake region. Sleeping can suppress slow creep, so validate
thresholds against the interactions your task needs.

Set ``grid_type="sparse"``, a positive ``max_active_cell_count`` and ``reuse_grid_topology=True`` on
:class:`~isaaclab_newton.physics.MPMSolverCfg`. The runtime requires CUDA, PIC integration and disabled
gradients. Point bases rebuild topology each step and retain the capacity guards.

After settling, call :func:`~isaaclab_newton.physics.configure_mpm_sleeping` and advance the controller
to classify quiet particles. Then call :func:`~isaaclab_newton.physics.configure_mpm_working_set` and
step once to warm and capture the new layout. For a coupled solver, pass the particle solver explicitly
to both helpers and pass its current entry input state when configuring the working set.

With ``page_size=0``, the working set compacts individual particle IDs. A positive page size groups
consecutive IDs and must divide ``particle_capacity``. A resident page consumes capacity for all its
lanes. Size buffers for the largest anticipated awake region and support halo, including after resets.

Run the moving-sphere example with ``--paging`` for pages or ``--no-sleeping`` for the full bed.
The optional ``--streaming`` mode uses
`Junisuke Kamohara's moving pool <https://github.com/jnskkmhr/newton/commit/7adb5be7073f980cc780195234f47a85570a422a>`_.
Recycled sites start with fresh material. Use the full bed to keep footprints outside the pool.

.. code-block:: bash

   uv run --no-sync isaaclab example mpm-sleeping

Streaming a particle pool
~~~~~~~~~~~~~~~~~~~~~~~~~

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
slots. In a coupled solver the pool belongs to the solver's MPM entry.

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

Until the pins include the companion
`Newton runtime <https://github.com/newton-physics/newton/pull/5217>`_ and
`Warp allocation support <https://github.com/NVIDIA/warp/commit/ebc394da436cd0bbadedd5c7cabc40d4bac7e901>`_,
select their source builds through ``PYTHONPATH``.

Validating captured windows
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~isaaclab_newton.physics.defer_mpm_status_checks` replaces per-step host status checks with
entry and exit checks for a bounded rollout on a prepared, guarded CUDA solver. Debug replay still
checks every step. Consume the rollout after successful scope exit. A capacity fault stops the
affected MPM update, so discard the entire rollout, including coupled state, before recovery.

Keep the backend and its solvers in place throughout the scope. Run resets eagerly outside the
scope. Replaying captured resets can clear device faults before the scope validates them.

Resets
^^^^^^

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

To render a surface in your own scene, set
:attr:`~isaaclab_newton.sim.spawners.mpm.MPMParticleSpawnerCfg.visual_surface` on the material's spawner to a
:class:`~isaaclab_newton.sim.spawners.mpm.ParticleSurfaceCfg`. The Newton GL and RTX visualizers then
reconstruct the surface of the material's particles on every frame they draw and show it in place of the
particles. They find the material through the scene: an environment registers its scene itself, and a script
that builds its own :class:`~isaaclab.scene.InteractiveScene` calls
:meth:`~isaaclab.sim.SimulationContext.register_interactive_scene` once:

.. code-block:: python

   sand = MPMObjectCfg(
       prim_path="{ENV_REGEX_NS}/Sand",
       spawn=MPMGridCfg(
           ...,
           visual_surface=ParticleSurfaceCfg(voxel_size=0.05, max_grid_cells=1 << 20),
       ),
   )

Each material has its own surface, drawn with its own settings, so a scene can hold several materials of
different colors. Set ``visual_surface`` on every MPM material of a scene or on none: the Newton visualizers
show or hide all particles together, so a material without a surface is not drawn when another has one. The
example drops two blocks of sand of different colors onto a box:

.. code-block:: bash

   uv run --no-sync isaaclab -p examples/mpm/newton_mpm_isosurface_rendering.py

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
