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

.. _franka-pour:

Franka Pour
^^^^^^^^^^^

In ``IsaacContrib-Franka-Pour-MDP2``, a Franka arm has 12 seconds to pour at least
70% of the particles into a second cup. MJWarp simulates the arm and cups,
and the Newton MPM solver advances the particles. Run a short PPO check on
a CUDA device.

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl --task IsaacContrib-Franka-Pour-MDP2 \
     --num_envs 8 --device cuda:0 --max_iterations 2 physics=newton_mjwarp

At startup, training generates 2,048 starting states shared across all worlds.
The first four stages (reach, approach, align and close) start with the source
cup on the table. The other four (lift, carry, tip and pour) start with the cup
in the gripper. Each stage contributes 256 starts by default. The task needs
no reset dataset download.

Each reset restores the robot and both cups, then refills the source cup.
The default fill uses a 5 × 5 × 10 particle lattice on a 15 mm MPM grid.

Playback samples uniformly from 32 reach starts in one world. The robot must
pick up the cup from the table before pouring.

.. code-block:: bash

   uv run isaaclab play --rl_library rsl_rl --task IsaacContrib-Franka-Pour-MDP2 \
     --checkpoint /path/to/model.pt --device cuda:0 --viz newton

To reuse the same starts across runs, save an MDP2 reset file from the
repository root, then load it with ``mdp.FromFile`` in place of the generated
starts.

.. code-block:: bash

   uv run python scripts/tools/generate_reset_states.py --task IsaacContrib-Franka-Pour-MDP2 \
     --num_envs 128 --out pour.pt physics=newton_mjwarp env.seed=42

.. code-block:: python

   from isaaclab_experimental.mdp2 import mdp

   cfg.task.events.reset.params["source"] = mdp.FromFile("pour.pt")

The file replaces generated starts in both training and playback. Playback
samples uniformly from the full file, including any starts with a grasp.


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
     - ``grid_type``, ``grid_padding``, ``max_active_cell_count``,
       ``max_active_cells_per_world``, the ``max_*_node_count`` limits,
       and ``separate_worlds``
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

Newton treats a body marked ``BodyFlags.KINEMATIC`` as having zero effective
mass for MPM contact. Standalone MPM preserves authored inertia. With rigid
proxies targeting MPM, the pinned Newton solver can cache masses before proxy
scaling. For this configuration Isaac Lab still clears kinematic mass and
inertia on the shared builder so the solver sees the scaled dynamic masses.

The implicit solve already resolves collider contact. ``project_outside_colliders``
adds a hard post-step correction for particles that remain inside colliders;
use it only when that geometric correction is intentional, and not as a
substitute for valid initial states, collision geometry, or a stable timestep.

Set either ``max_active_cell_count`` for the entire simulation or
``max_active_cells_per_world`` for each world. Leave the other field at
``-1``. The solver multiplies the per-world value by the world count at
build time to size the shared allocation. Either setting supplies the
positive ``max_active_cell_count`` required for CUDA graph capture.

CUDA graph capture
^^^^^^^^^^^^^^^^^^

CUDA graph capture requires a fixed or sparse grid with a positive
``max_active_cell_count``. For either grid, particle-based strain or collider
bases need an explicit per-cell limit, such as ``"pic8"``. A bare ``"pic"`` basis
reads the cell occupancy on the host, so Isaac Lab runs the step eagerly.

Sparse grids also require ``grid_padding=0`` and a ``"Q1"``, ``"B2"``, or ``"B3"``
velocity basis. For grid-based fields the strain basis must be ``"P0"``,
``"P1d"``, ``"Q1d"``, or ``"Q1"``, and the collider basis must be ``"Q1"``,
``"S2"``, or ``"S3"``.

Newton builds the persistent grid and scratch buffers. Isaac Lab supplies a
Warp FEM temporary store per solver for allocation reuse and checks capture
eligibility because the pinned solver has no public query for it. Sparse-grid
capacity failures are checked outside the graph after replay.

Resets
^^^^^^

Writing positions or velocities through an :class:`~isaaclab_newton.assets.MPMObject`
schedules a reset of particle history for the affected Newton worlds.
The next forward pass applies pending joint writes before Newton records
collider poses and restarts strain, stress and plastic history. A rigid-only
write preserves particle strain. Multiple writes before a forward pass
accumulate their world selections. A partial asset view selects the worlds
that own its particles, regardless of view row order.

Use ``separate_worlds=True`` for independent grid-backed resets. On a shared
multi-world grid, a standalone solver keeps its history unless both strain
and collider bases are particle-based (for example, ``"pic27"``). A coupler
must be able to reset every entry with a world mask and rejects shared grids
with grid-backed warm starts. In a single world the solver promotes a selected
local world to a full reset. This reads the mask on the host, so MDP2 runs
the reset outside the captured physics step.

Franka Pour and UR10 Particle Push use these asset writes. If a task writes
Newton state arrays directly, or needs to restart particle history after
writing only rigid state, call :func:`~isaaclab_newton.physics.reset_mpm_solver_state`
after applying forward kinematics. Pass ``flags=StateFlags.PARTICLE`` to
clear only particle history. Check for sparse-grid overflow before
resetting on Newton versions where a reset clears accumulated error status.

With sparse grids on those versions, MDP2 checks physics between the physics
and reset graphs. The check runs once per control step. When Newton retains
failures across resets, MDP2 can capture the whole step and check after replay.
On CUDA replay, overlapping rigid and particle resets visit each selected
world once per commit. An empty mask skips both solver resets.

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

To render a surface in your own scene, pass the configured
``newton.geometry.ParticleSurface`` to ``ParticleSurfaceRenderer`` after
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
  forces. Convex meshes are passed to the solver as triangle meshes.


Limitations
-----------

* Coupled MPM entries must step in place and do not support
  ``project_outside_colliders``.
