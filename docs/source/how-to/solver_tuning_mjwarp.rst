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
    from isaaclab_newton.physics import MJWarpConvergenceMonitorCfg, MJWarpOverflowMonitorCfg, MJWarpSolverCfg, NewtonCfg

    solver_cfg = MJWarpSolverCfg(solver="newton", integrator="implicitfast")
    newton_cfg = NewtonCfg(
        solver_cfg=solver_cfg,
        num_substeps=1,
        monitors=[MJWarpOverflowMonitorCfg(), MJWarpConvergenceMonitorCfg()],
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

Declare monitoring separately from solver parameters:

.. code-block:: python

    from isaaclab_newton.physics import MJWarpOverflowMonitorCfg, MJWarpSolverCfg, NewtonCfg

    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(nconmax=64, njmax=128),
        monitors=[MJWarpOverflowMonitorCfg(action="raise")],
    )

Monitors are consumers of Newton's existing solver observables, sharing output arrays with
sensors and controllers. The capacity monitor accumulates overflow flags on the GPU after
**every native substep**, then checks them after completed physics work. A captured graph
finishes before the host reports its failures. ``action="raise"`` raises for each failing
batch; ``action="warn"`` names each newly exhausted buffer once per solver lifetime.
The message identifies ``nconmax``, ``njmax`` / ``njmax_nnz``, ``rigid_contact_max``, and the
native collision buffers. Iteration-limit flags are not capacity overflows.

``interval`` defaults to one completed physics step. Larger intervals retain failures across
all intervening substeps and report at the first host completion boundary at or after the
interval. They reduce host reads but delay warnings and exceptions. Soft resets retain pending
failures; hard resets create fresh monitors bound to the new solver. The simulation clock advances
before an exception is raised. Monitoring adds a device-to-host synchronization when reporting,
but does not disable CUDA graphs.

``NewtonCfg.debug_mode=True`` resolves to warning capacity and convergence monitors in configuration.
Convergence monitors also cover CPU MuJoCo and named MuJoCo entries in a coupled solver.
Explicit monitoring does not require debug mode. Unsupported
observable requests fail at native output allocation; CPU MuJoCo and coupled MJWarp entries do
not expose the required overflow observable.

Other solvers can use the same monitoring lifecycle. For example, Kamino PADMM exposes a
standard per-world residual:

.. code-block:: python

    from isaaclab_newton.physics import KaminoPADMMSolverCfg, NewtonCfg, SolverResidualMonitorCfg

    physics = NewtonCfg(
        solver_cfg=KaminoPADMMSolverCfg(),
        monitors=[SolverResidualMonitorCfg(tolerance=1.0e-3, interval=100)],
    )

The residual monitor retains each world's maximum across substeps and treats nonfinite values
as failures. Choose the tolerance for the selected solver: residual definitions and units are
not comparable across solvers. Each monitor declares its required observable kinds once, in its
implementation. :class:`~isaaclab_newton.physics.monitors.NewtonMonitor` owns sampling, report deadlines,
batch consumption, and warning/exception policy. Subclasses bind their source array during construction
and interpret the completed batch in ``message(values)``. Select a custom implementation through
:class:`~isaaclab_newton.physics.NewtonMonitorCfg`.

This interface does not collect all observables automatically, export full simulation state,
or discover arbitrary private solver buffers. Convergence monitoring binds MuJoCo's existing iteration
array explicitly because it is not yet a Newton observable. Buffer-occupancy telemetry requires a producer
contract of its own; an overflow flag does not encode how much capacity was used.

Custom solver integrations should reserve ``NewtonSolver.check_step()`` for mandatory completion checks.
The hook no longer takes ``debug``; optional diagnostics belong in monitors so their sampling and host
reporting use the same lifecycle and policy. MPM sparse-grid failures remain mandatory checks, and
per-environment nonfinite-state recovery remains on the device rather than depending on host monitoring.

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

Use ``MJWarpConvergenceMonitorCfg(interval=100)`` to report iteration statistics less frequently,
or enable the default monitors through ``NewtonCfg.debug_mode``. Iteration statistics retain peaks
across sampled substeps; a cap hit is a tuning signal, not proof that the result failed to converge.
For a coupled solver, select its named entry with ``MJWarpConvergenceMonitorCfg(entry="rigid")``.
Coupled-entry counts are sampled after each outer solve, so they describe the final inner solve;
they do not track every coupling iteration. Only after the model, reset, contact path, and
capacities are valid should a cap hit or a reproducible metric justify sweeping
``iterations``, ``ls_iterations``, or ``tolerance``.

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
