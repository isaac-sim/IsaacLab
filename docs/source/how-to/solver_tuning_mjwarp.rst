:orphan:

.. Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
.. All rights reserved.
..
.. SPDX-License-Identifier: BSD-3-Clause

.. _mjwarp-solver-tuning:

Tune MJWarp
===========

This guide tunes the MuJoCo-Warp (MJWarp) solver after an asset and task can
be constructed by the Newton backend. The generated API documentation for
:class:`~isaaclab_newton.physics.NewtonCfg` and
:class:`~isaaclab_newton.physics.MJWarpSolverCfg` is authoritative for every
configuration field and its current default.

Prerequisites
-------------

First follow :doc:`/source/how-to/prepare_asset_for_newton` and reproduce one failure with a
fixed initial state, seed, and action sequence. Before changing solver
settings, check the mechanical model, collision geometry, reset overlap,
actuator limits, and unsupported features. A solver setting cannot correct an
invalid asset or controller.

Use maintained task configurations as evidence for a similar workload, not as
defaults to copy. For example, compare the small
:isaaclab-source:`Cartpole configuration <source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env_cfg.py>`
with the contact-rich
:isaaclab-source:`Allegro Hand configuration <source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/allegro_hand/allegro_hand_common.py>`.
Their values only apply after validating the new task's reset and contact
distribution.

Start from an explicit baseline
-------------------------------

Make the selected solver, integration method, timestep, substeps, and
diagnostics visible in the task configuration. This is an illustrative baseline;
measure and set contact capacity for the task rather than treating omitted or
checked-in values as universal.

.. code-block:: python

    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import MJWarpOverflowMonitorCfg, MJWarpSolverCfg, NewtonCfg

    solver_cfg = MJWarpSolverCfg(solver="newton", integrator="implicitfast")
    newton_cfg = NewtonCfg(
        solver_cfg=solver_cfg,
        num_substeps=1,
        monitors=[MJWarpOverflowMonitorCfg()],
    )
    sim_cfg = SimulationCfg(dt=1 / 120, physics=newton_cfg)

Record the fixed-state behavior, warnings, contact count, penetration, slip,
task metric, and runtime before changing one variable at a time. Disable
monitoring only after the solver budget has been validated for the
full reset, command, and randomization distribution.

Size contact and constraint capacity
------------------------------------

``nconmax`` bounds contact points per environment. ``njmax`` bounds constraint
rows per environment; contacts can consume multiple rows, and joint limits,
drives, equality constraints, and mimic constraints also consume rows. Do not
derive ``njmax`` directly from ``nconmax``.

``MJWarpOverflowMonitorCfg`` reports an exhausted capacity and names it: ``nconmax``,
``njmax`` / ``njmax_nnz``, the collision pipeline's ``rigid_contact_max``, or a MuJoCo Warp
collision buffer. Overflow flags from every solver substep are retained on the GPU and reported
after completed physics work, including outer CUDA graph replays:

.. code-block:: python

    from isaaclab_newton.physics import MJWarpOverflowMonitorCfg, MJWarpSolverCfg, NewtonCfg

    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(nconmax=64, njmax=128),
        monitors=[MJWarpOverflowMonitorCfg(action="raise")],
    )

``action="warn"`` names each buffer once per solver; ``action="raise"`` raises on every failing
report. ``interval`` (default 100) is the minimum number of physics steps between reports; each
report reads the device once, and samples still pending when the solver closes, including on a
hard reset, are reported then. MJWarp monitors require a standalone MJWarp solver on the GPU
(``use_mujoco_cpu=False``). The deprecated ``NewtonCfg.debug_mode`` adds a warning overflow monitor
when ``monitors`` is empty.

Increase the relevant capacity when diagnostics show an overflow, contacts
disappear in dense states, or behavior changes with object count. Measure the
worst case across resets and randomized scenes, add task-specific headroom, and
then verify that the same fixed-state result remains stable. Capacity cannot fix
incorrect collision geometry, contact material, or convergence.

Choose timestep and substeps
----------------------------

Each solver substep uses ``SimulationCfg.dt / NewtonCfg.num_substeps``. Start
with a policy period that the controller can support, then compare a smaller
``dt`` or more substeps when high drive stiffness, light objects, impacts, or
dense contact cause instability. Substeps do not change the policy period
``SimulationCfg.dt * env.decimation``.

Use the same physical metrics and fixed-state reproduction for every candidate.
Do not change policy decimation merely to conceal an unstable physics step.

Validate convergence
--------------------

Only after the model, reset, contact path, and capacities are valid should a reproducible metric
justify sweeping ``iterations``, ``ls_iterations``, or ``tolerance``.

Sweep one convergence limit at a time and stop when the physical and task
metrics plateau. More iterations cannot compensate for bad inertia, penetration
at reset, missing collision geometry, unsupported constraints, or excessive
drive stiffness.

Tune friction and contact behavior
----------------------------------

Adjust a box's friction on an incline and compare its sliding motion with two
fixed references in this compact MJWarp scene.

.. isaaclab-demos:: rigid_friction
   :title: Explore sliding friction
   :physics: rigid
   :activity: tuning

Validate colliders, contact locations, normal force, material friction, and
``condim`` before changing global friction settings. ``cone`` selects the
MuJoCo friction-cone representation; test an elliptic cone when a physically
valid contact model still slips and the additional cost is warranted.
``impratio`` changes frictional impedance relative to normal impedance. Treat
both settings as a contact-formulation change, and recheck penetration, slip,
energy, convergence, task success, and runtime after each change.

Do not use ``impratio`` to mask missing contacts, incorrect material friction,
insufficient gripper effort, or a controller that opens the grasp. For the
underlying contact formulation, see the `MuJoCo contact documentation
<https://mujoco.readthedocs.io/en/stable/computation/index.html#contact>`__ and
`option reference <https://mujoco.readthedocs.io/en/stable/XMLreference.html#option-impratio>`__.

Keep grippers from closing through light objects
------------------------------------------------

MuJoCo contacts soften as the force on a body grows relative to its mass. With the default contact settings and a
friction of 1, a gripper with 15 N and small fingers sinks 1 mm into each side of a 200 g block, 2 mm into 50 g,
and 7 mm into 10 g. It closes completely through a 16 mm wide block of 2.3 g. The simulation reports nothing, and
the block still rises with the gripper, so a success check that looks at its height counts a grasp.

Choose the contact settings of a gripped object from its mass and the largest gripper force. With a pyramidal cone,
the depth also depends on friction, so pass the ``cone`` and ``impratio`` of your solver and the larger friction of
the object and the gripper:

.. code-block:: python

    from isaaclab_newton.sim.schemas import mujoco_collision_cfg_for_load

    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg

    block = sim_utils.CuboidCfg(
        size=(0.032, 0.016, 0.020),
        rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg()],
        mass_props=sim_utils.MassCfg(mass=0.0023),
        physics_material=UsdPhysicsRigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        collision_props=[
            sim_utils.UsdPhysicsCollisionCfg(),
            mujoco_collision_cfg_for_load(
                mass=0.0023, force=15.0, max_depth=0.0008, friction=1.0, cone="pyramidal", impratio=1.0
            ),
        ],
    )

The function works with both contact pipelines and changes nothing for objects that are heavy enough. Otherwise it
raises the contact priority of the object, so the object's friction applies in its contacts instead of the larger
friction of the two bodies. Colliders with a higher priority keep their own settings. Compare the opening of the
closed gripper with the width of the object to find grasps that still fail.

Choose the contact pipeline
---------------------------

Use ``use_mujoco_contacts=True`` for the simplest baseline. It selects
MuJoCo's internal collision detection and cannot be combined with
:attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg`.

Set ``use_mujoco_contacts=False`` only when the task needs Newton's collision
pipeline, such as for non-convex meshes, SDF or hydroelastic contacts. Configure
:class:`~isaaclab_newton.physics.NewtonCollisionPipelineCfg` on
:class:`~isaaclab_newton.physics.NewtonCfg`, then size its collision buffers
from observed overflow or missing-contact evidence. ``collision_decimation``
matters only for this pipeline and when more than one solver substep is used;
refresh contacts more often for fast-changing contacts before reducing work for
performance.

Optimize only after validation
------------------------------

After the task is stable over its full distribution, measure the cost of each
change and retain only work that improves the recorded outcome. Reduce excess
capacity, line-search work, collision refresh, and substeps one at a time.

``ccd_iterations`` is a GJK/EPA collision-convergence cap, not a PhysX-style
continuous-collision-detection switch. Increase it only for a warning or a
reproducible complex-geometry collision failure. ``save_to_mjcf``, ``use_mujoco_cpu``, and
``disable_contacts`` are diagnostic tools, not production tuning targets.

Newton synchronizes state into MuJoCo on every solver step; ``update_data_interval``
has been removed from ``MJWarpSolverCfg``. The ignored ``ls_parallel`` option has
also been removed; use ``ls_iterations`` to tune iterative line search. World separation
is inferred from the model. The native MuJoCo CPU backend requires a single-world model.
State writes through Isaac Lab's asset APIs flag affected worlds for forward kinematics
and clear their solver history at the next ``forward()`` or physics-step boundary.
Raw Newton state writes must also flag the manager's reset masks through
``sim.backend_manager.invalidate_fk()``.

The diagnose-first order is: validate the model and fixed reproduction; choose
timestep and substeps; size capacities; validate convergence; tune contact
behavior and the contact pipeline; then optimize measured costs.
