.. _newton-extending-solvers:

Extending Newton Solvers
========================

To add a Newton solver or a custom coupled solver, write an Isaac Lab solver, a
:class:`~isaaclab_newton.physics.NewtonSolver` subclass, and its configuration, a
:class:`~isaaclab_newton.physics.NewtonSolverCfg` subclass whose ``class_type`` selects it. The sections below explain
what the solver overrides, resource ownership, and extension requirements.

If you only need to select and configure a shipped solver, use the user-facing
pages instead: :doc:`/source/concepts/backends_and_presets` for backend and
preset selection, the :ref:`solver tuning guides <solver-tuning>` for shipped solvers, and
:ref:`newton-coupled-solvers` for choosing a coupling approach.


When a New Solver Is Needed
---------------------------

Every Newton solver runs through one generic path written against Newton's
:class:`~newton.solvers.SolverBase` API: build the solver from the configuration fields matching its constructor,
step it, reset it for masked worlds, evaluate forward kinematics, and collide with Newton's
:class:`~newton.CollisionPipeline`. An Isaac Lab solver names its Newton solver class
(:attr:`~isaaclab_newton.physics.NewtonSolver.solver_class`) and overrides capabilities and methods only where its
solver differs. Write a new one when:

* a Newton solver has no Isaac Lab configuration yet;
* the solver needs its own construction, contact allocation, or reset handling;
* several solvers must advance one shared model and the substep order is part
  of the algorithm.

Do not write one when an existing solver can advance the whole model, or when
the scene can be partitioned into named solver entries. Partitioning is already
covered by :class:`~isaaclab_newton.physics.coupling.CouplerProxyCfg` and
:class:`~isaaclab_newton.physics.coupling.CouplerAdmmCfg`, which resolve into entry views over a
shared model. Prefer that path for mixed rigid and deformable scenes. Write a
custom coupled solver only when contact detection is shared but each solver
consumes the contacts differently, or when the exchange between solvers is a
custom force, impulse, or state transfer.


Responsibilities and Boundaries
-------------------------------

:class:`~isaaclab_newton.physics.NewtonBackend` holds everything bound to one finalized model and initializes, steps
and queries it (``init_solver``, ``step``, ``forward``, ``invalidate_fk``, ...), so backends with different solvers can
be built and stepped side by side. The :class:`~isaaclab_newton.physics.NewtonManager` runs one backend through the
Isaac Lab lifecycle. The backend's Isaac Lab solver (``NewtonBackend.solver_ops``) is built with
``instantiate(solver_cfg, model, mode, env_template, collision_args)`` and holds the configuration as ``cfg``, the
:class:`~newton.CollisionPipeline` arguments of :attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg` as
``collision_args``, and Newton's solver as ``native``. The backend's solver (:attr:`NewtonBackend.solver <isaaclab_newton.physics.NewtonBackend>`) is that Newton
solver. A coupled solver holds one Isaac Lab solver per entry, built from the entry's configuration.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Owner
     - Responsibility
   * - Simulation context
     - Builds the manager from :attr:`~isaaclab_newton.physics.NewtonCfg.class_type` with ``instantiate(cfg)``,
       drives the public lifecycle calls, and owns the shared builder and backend in its registry.
   * - :class:`~isaaclab_newton.physics.NewtonManager`
     - What must survive a hard reset: site requests, the replication outputs
       (:class:`~isaaclab_newton.physics.NewtonCloneRecord`), and the decimation setting. It finalizes the
       :attr:`~isaaclab_newton.physics.NewtonManager.backend` through the registry, closes it on a hard reset, and
       publishes scene-data timestamps.
   * - :class:`~isaaclab_newton.physics.NewtonBackend`
     - Model, states, control, solver, collision pipeline and contacts, sensors, Newton actuators, reset masks, step
       callbacks, and the captured step. A hard reset or close discards it, together with its callbacks.
   * - Solver configuration
     - Solver parameters, and ``class_type``, which selects the Isaac Lab solver.
   * - Isaac Lab solver
     - What differs from the generic path: construction, capabilities, stepping, per-world reset of solver-owned
       buffers, forward kinematics, contacts, and builder preparation.
   * - Coupler entry
     - A disjoint part of the shared model, when the solver configuration is a coupler.

``NewtonCfg.class_type`` selects the integration manager independently of the solver. Asset factories use the
manager's ``backend_name`` key, so a custom class name does not change backend selection.


Custom Managers
---------------

To customize Isaac Lab integration, subclass ``NewtonManager`` and select it with
``NewtonCfg(class_type=MyManager, solver_cfg=...)``. Call the base implementation from overridden lifecycle methods.
A custom solver only needs an Isaac Lab solver and its configuration, not a new manager.


Lifecycle
---------

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Public call
     - What happens
     - Isaac Lab solver
   * - :meth:`~isaaclab_newton.physics.NewtonManager.initialize`
     - Stores the simulation context and acquires the shared :attr:`~isaaclab_newton.physics.NewtonManager.builder`,
       created by :func:`~isaaclab_newton.physics.create_builder`. The cloner later imports declared prototypes and
       composes worlds into it.
     - ``solver_classes``
   * - :meth:`~isaaclab_newton.physics.NewtonManager.reset` (hard)
     - Dispatches ``MODEL_INIT``, finalizes the model into a new backend, dispatches ``PHYSICS_READY`` so consumers
       bind views, sensors, actuators, and step callbacks, then constructs the solver and contacts and runs FK. Does
       not advance physics. A soft reset keeps the backend.
     - ``prepare_builder``, ``build``, ``init_state``, ``uses_collision_pipeline``,
       ``create_collision_pipeline``, ``create_contacts``, ``prepare_contacts``, ``eval_fk``
   * - :meth:`~isaaclab_newton.physics.NewtonManager.step`
     - Runs :meth:`~isaaclab_newton.physics.NewtonManager.forward` for authored state, runs the first step after a
       structural change eagerly, and captures it as a CUDA graph for later steps.
     - ``reset``, ``eval_fk``, ``pre_step``, ``step``, ``post_step``, ``check_step``
   * - :meth:`~isaaclab_newton.physics.NewtonManager.close`
     - Closes the backend and clears the session state.
     - none

The custom attributes of the Newton solvers in ``solver_classes`` are registered before particles are added and
before ``finalize()``. The solver is constructed after ``PHYSICS_READY``, so it sees model properties that consumers
author while binding.


Preparing Contacts Before Capture
---------------------------------

Before ``build``, the backend copies an explicit ``collision_cfg.rigid_contact_max`` to the model. A solver can use
that capacity to reserve storage during construction. If the capacity depends on the solver, wait until after
``build`` to size the contacts. The next step depends on who detects contacts.

* **Backend-owned pipeline.** By default, Newton estimates the capacity if the model has none. Override
  ``create_collision_pipeline`` to supply a solver-specific capacity so the pipeline sizes its contacts and any
  matching and sorting buffers together. MJWarp with ``use_mujoco_contacts=False`` takes the larger of the model
  capacity and ``self.native.get_max_contact_count()``. The backend reuses the pipeline when it needs new contacts.
* **Internal detection.** Return ``False`` from ``uses_collision_pipeline`` and leave ``collision_cfg`` unset.
  MJWarp with ``use_mujoco_contacts=True`` uses ``create_contacts`` to allocate output for sensor indexing at
  MuJoCo's own capacity.
* **Solver-owned pipeline.** If the native solver already has a collision pipeline, the backend reuses the
  solver's contacts. Coupled solvers manage their entry-local pipelines and resets.

When contacts exist, the backend calls ``prepare_contacts(contacts, pipeline)``. Bind solver storage here and
reuse it if the capacity is unchanged. The default hook forwards the contacts to the native solver if it implements
``prepare_contacts``. Adding a new contact sensor after initialization reuses existing contacts and invalidates
the backend's captured graphs. Registering the same sensor again returns the existing sensor.

For example, standalone VBD can reserve rigid-contact history at construction when the capacity is known. If
history is enabled and the capacity is only known later, the first eager step lets VBD allocate the history before
capture. Run that step before starting an enclosing Warp capture, since VBD cannot grow history during capture.


The Step
--------

Each :meth:`~isaaclab_newton.physics.NewtonManager.step` covers the whole decimation loop when the manager handles
decimation (:meth:`~isaaclab_newton.physics.NewtonManager.handles_decimation`: the step handles the environment's
actions, or an articulation runs its Newton actuators in the step), and one physics step otherwise. Every physics step
runs ``collide -> pre-actuator callbacks -> Newton actuators -> post-actuator callbacks -> substeps``, and post-step
callbacks and sensors run once at the end.
Every substep runs ``staged body forces -> state-force callbacks -> step -> post-solver-substep callbacks -> force
clearing``, and ``pre_step`` and ``post_step`` run
around each physics step's substeps.

:meth:`~isaaclab_newton.physics.NewtonManager.handle_actions` makes the action manager's ``apply_action`` and the
scene's ``write_data_to_sim`` pre-actuator callbacks, so they run before every physics step as in the environment's
own loop, and the step stages the body forces they write. Post-step callbacks still run once at the end of the step,
so articulations republish the reordered state they read before writing. It does so only when both report
``is_graphable``. The first wrench written to an asset captures the step again with the wrench work.

Every physics step ends in ``state_0``, so ``manager.backend.state_0`` is always the same object. The captured step
records the callbacks, so they must be graph-safe. Consumers register them with
:meth:`~isaaclab_newton.physics.NewtonManager.register_post_step_callback` and its siblings while ``PHYSICS_READY``
dispatches.

Property writers call :meth:`~isaaclab_newton.physics.NewtonManager.add_model_change`. The backend combines the
queued categories and refreshes solver constants once before the next ``forward()``, scene-data state read, or step.

:meth:`~isaaclab_newton.physics.NewtonBackend.invalidate_fk` takes selections in the articulation view's row space
and uses ``model.articulation_world`` to flag the containing worlds. A view over a subset of worlds therefore resets
the selected worlds, while a global articulation requests FK without resetting the global world.


Captured Work
-------------

:meth:`~isaaclab_newton.physics.NewtonBackend.step` runs its parts eagerly the first time and, when the solver
supports capture, captures them with ``wp.ScopedCapture`` and replays them with ``wp.capture_launch``. With
capture-safe actuators the whole decimation loop is one graph. Newton actuators that cannot be captured, such as Torch
networks, run eagerly between a captured graph before them and one after them in every physics step. Registering a
step callback or reallocating contacts captures the step again at the next call. When a step, BVH refit or sensor
query runs inside an enclosing Warp capture, it records its work into that capture instead of starting its own;
recorded BVH refits run on every replay.

``backend.live`` is true during a step and while a CUDA graph is being recorded. Derived asset properties then
recompute on every read, so callbacks see the current substep state and graph replays update their outputs. Outside
these intervals, the usual timestamp caches avoid repeated work.


Extension Contract
------------------

Subclass :class:`~isaaclab_newton.physics.NewtonSolver`, name the Newton solver class, and point a
configuration at it. A solver whose constructor takes the configuration fields as keyword arguments needs nothing
else:

.. code-block:: python

   from isaaclab.utils import configclass
   from isaaclab_newton.physics import NewtonSolverCfg, NewtonSolver

   from my_package.solvers import SolverMySolver


   class MySolver(NewtonSolver):
       solver_class = SolverMySolver
       deterministic = True


   @configclass
   class MySolverCfg(NewtonSolverCfg):
       class_type: type | str = "my_package.my_solver:MySolver"

       iterations: int = 16

``MySolver(cfg, model, mode, env_template, collision_args)`` calls ``build`` to construct Newton's solver; a subclass
that overrides ``__init__`` must accept and forward all five arguments. A solver that owns its collision pipeline, like
Kamino with the ``"moreau"`` integrator, builds it in ``build`` from ``self.collision_args`` and passes it to Newton's
solver; the backend then reads the solver's own contacts and steps it with ``contacts=None``. Methods called before the
model exists (``solver_classes``, ``prepare_builder``, ``applied_deterministic_mode``,
``coupling_error``) and ``fixed_tendon_control`` are class methods that take the configuration. The rest are instance
methods that read ``self.cfg`` and ``self.native``, e.g. ``reset(self, state, world_mask)``. Override only what
differs:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Member
     - Meaning
   * - ``solver_class``
     - Newton solver class that ``build`` constructs.
   * - ``single_state``, ``deterministic``, ``contact_sensors``
     - Class-level capabilities: stepping in place on one ``State``, honoring a Warp determinism guarantee, and
       readable contacts for Newton contact sensors.
   * - ``ignored_model_changes``
     - :class:`newton.ModelFlags` the solver does not apply after construction, mapped to a one-time warning.
   * - ``solver_classes``
     - Newton solvers whose custom builder attributes and USD schemas the builder needs before import; defaults to
       ``solver_class``.
   * - ``prepare_builder``
     - Normalize the complete builder before ``finalize()``, e.g. VBD coloring.
   * - ``applied_deterministic_mode``, ``coupling_error``
     - The determinism mode the solver runs with for a request, and why the solver cannot run as a coupled-solver
       entry.
   * - ``build``
     - Construct Newton's solver for a model, given the determinism mode and the clone plan's environment template.
   * - ``init_state``
     - Initialize the output state of double-buffered solvers before capture.
   * - ``applies_body_forces``, ``supports_capture``
     - Configuration-dependent capabilities: consuming applied body forces, and CUDA graph capture.
   * - ``uses_collision_pipeline``, ``create_collision_pipeline``, ``create_contacts``, ``prepare_contacts``
     - Detect contacts internally, customize Newton's collision pipeline, allocate the contacts the solver reports, or
       bind solver buffers to them.
   * - ``pre_step``, ``post_step``
     - Refresh acceleration structures before, or publish derived state such as joint coordinates after, each physics
       step. Both must be CUDA-graph-safe.
   * - ``step``
     - Change one substep, for example to run a projection after the solve.
   * - ``reset``, ``eval_fk``
     - Clear solver-owned history for masked worlds without touching authored joint state; solver-specific forward
       kinematics.
   * - ``check_step``
     - Raise mandatory asynchronous failures after completed work, once state and simulation time are
       published. Called after eager steps and outer graph replays, never during graph recording.
   * - ``fixed_tendon_control``
     - Build a fixed-tendon command adapter (MJWarp only).

A task that needs a different Newton solver class subclasses the Isaac Lab solver it extends and selects it through
its configuration's ``class_type``: a custom VBD solver only sets ``solver_class``, and a custom implicit MPM solver
overrides ``build`` around ``isaaclab_newton.physics.mpm_solver.mpm_solver_config``, which keeps the shared MPM
configuration resolution. Subclass a Newton solver only to change the physics; integration behavior belongs in the
Isaac Lab solver. Raise from a method on an unsupported configuration rather than silently degrading.

``check_step(self)`` raises mandatory failures, such as an unusable MPM sparse grid. Optional diagnostics are
:attr:`~isaaclab_newton.physics.NewtonCfg.monitors`: a :class:`~isaaclab_newton.physics.monitors.NewtonMonitor`
subclass names its ``observable_kinds`` and Warp ``accumulate`` builtin, binds its source array in its constructor,
and describes a failed batch in ``message(values)``. Extensions that used ``diagnostic_kinds``, ``init_diagnostics``
or ``check_step(self, debug)`` move that reporting into a monitor.

``NewtonBackend.step()`` returns ``None``. Graph recording returns zero completed steps from ``NewtonManager.step()``
and does not advance simulation time. Outer graph callers invoke ``SimulationContext.after_replay(num_steps)`` after
every replay, including the first, which runs ``check_step`` and due monitor reports.

Coupling Paths
--------------

The four architectures differ in what drives the substep loop:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Path
     - Structure
   * - Standalone solver
     - One manager, one solver, one model. The captured step owns the substep loop.
   * - Proxy coupling
     - :class:`~isaaclab_newton.physics.coupling.CouplerProxyCfg` partitions the model
       into named entries and builds a Newton coupled solver that exposes source
       bodies to the destination solver as proxies and returns lagged feedback.
       Each entry's Newton solver is built through the entry's own
       configuration. No new manager is required.
   * - ADMM coupling
     - :class:`~isaaclab_newton.physics.coupling.CouplerAdmmCfg` uses the same manager
       and entry model, but Newton creates symmetric interface constraints and
       iterates the sub-solvers. No new manager is required.
   * - Custom shared-model solver
     - ``build`` returns a :class:`newton.solvers.SolverBase` subclass
       that holds several sub-solvers, built from their own configurations,
       and fixes the substep order in its ``step()``.

A custom shared-model solver bypasses entry ownership resolution, so it cannot
reuse the coupler's selectors or validation. For the proxy and ADMM trade-offs,
see :ref:`newton-coupled-solvers`.

.. _related-documentation:

Where to go next
----------------

* :doc:`add_physics_backend`: adding a whole physics backend.
* :doc:`/source/api/lab_newton/isaaclab_newton.physics`: manager and solver
  configuration API reference.
