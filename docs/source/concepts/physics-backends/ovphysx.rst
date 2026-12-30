.. _ovphysx-backend:

OvPhysX
========

OvPhysX runs PhysX without Omniverse Kit. It reads scene-level solver settings
from the USD ``PhysicsScene`` prim. :class:`~isaaclab_ov.physics.OvPhysxCfg` holds
GPU buffer settings that USD does not represent.
It can also author selected contact settings onto that prim:
``bounce_threshold_velocity``, ``friction_correlation_distance`` and
``solve_articulation_contact_last``. Optional ``solver_type`` (0 for PGS, 1 for TGS),
``min_position_iteration_count``, ``max_position_iteration_count``,
``min_velocity_iteration_count``, ``max_velocity_iteration_count``,
``friction_offset_threshold``, and ``gpu_max_num_partitions`` preserve task-specific
solver tuning when migrating from Isaac Sim PhysX. Settings left at ``None`` keep
the stage value. GPU partition settings apply only to GPU scenes.

OvPhysX is selected through :class:`~isaaclab_ov.physics.OvPhysxCfg`:

.. code-block:: python

    from isaaclab.sim import SimulationCfg
    from isaaclab_ov.physics import OvPhysxCfg

    sim_cfg = SimulationCfg(physics=OvPhysxCfg())

Why use OvPhysX?
----------------

* **No Kit runtime.** Run headless simulations without Isaac Sim.
* **USD configuration.** Scene-authoring tools can set solver parameters directly
  on the ``PhysicsScene`` prim.

Migrating existing commands
---------------------------

Supported contributed tasks and examples now default to OvPhysX and OVRTX.
Install the ``ov`` extra for these defaults, and use ``--viz newton_rtx`` for
Newton RTX visualization:

.. code-block:: bash

   uv run python scripts/environments/random_agent.py --task IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor \
      physics=ovphysx renderer=ovrtx --viz newton_rtx

Use only presets listed by the task's ``--help``. The launcher warns when a run needs Isaac Sim:
the Kit path is deprecated in 3.1 and scheduled for removal in 3.2.
OVRTX and Newton RTX cannot share a process with Kit.

The deprecated Franka absolute-IK alias follows the migrated OvPhysX default.
Prefer its canonical command, ``--task Isaac-Reach-Franka physics=ovphysx presets=diffik_abs``.

What works today
----------------

OvPhysX supports the following components. The notes describe requirements and
limits to consider when configuring a task.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Component
     - Coverage and limits
   * - Rigid objects and articulations
     - Rigid objects, rigid-object collections, and articulations.
   * - Contact sensing
     - Aggregate and filtered forces, contact points, and contact timing.
       Pose tracking requires one sensor body per environment.
   * - Motion and frame sensing
     - IMU, PVA, and frame transforms. Joint-wrench readings include the root body
       and use the child-side joint frame.
   * - Ray casting
     - Ray casters and ray-cast cameras using Warp meshes. The standard ray caster
       requires static target meshes.
   * - Rendering and scene data
     - Scene-data and frame-view implementations support kit-less consumers,
       including OVRTX. Isaac Sim / Kit cannot share the process.
   * - Deformables
     - Volume and surface deformables on CUDA. Bodies in one view
       need matching node counts; see `Deformable limitations`_.
   * - Heterogeneous cloning
     - Geometry variants with matching body, joint, and tendon layouts;
       see `Heterogeneous cloning`_.

See :doc:`/source/concepts/sensors/index` for sensor configuration and
:doc:`/source/concepts/renderers` for renderer choices.

..
   Implementation history: rigid objects #5426, articulations #5459,
   rigid-object collections #5570, contacts #5422, scene data #5589,
   and frame views #5678 in https://github.com/isaac-sim/IsaacLab/pulls.
   Broader integration work was tracked in issue #5634.
   Check isaaclab_ov implementations and tests when updating this table.

Installation
------------

The ``ovphysx`` extra requires OvPhysX |ovphysx_version|. Install it from the repository root with:

.. code-block:: bash

    uv sync --inexact --extra ovphysx

The ``--inexact`` flag preserves packages installed through other extras.
Use ``--extra ov`` to install both public OvPhysX and OVRTX runtimes with a compatible
OVStage runtime. Keep the runtime versions resolved by the repository's dependency pins together.

Schema registration
~~~~~~~~~~~~~~~~~~~

The ``ov``, ``ovphysx``, and ``importers`` extras install the external ``physx-usd-schemas``
provider before startup. The OvPhysX backend locates
both PhysX and deformable schema directories without importing the provider,
then registers them before USD population. The already-installed Newton schemas
are also registered. Do not suppress schema-registration errors: late registration
requires a fresh process and cannot recover settings lost during population.

Legacy joint USD
~~~~~~~~~~~~~~~~

OVPhysX 0.7 no longer consumes ``PhysxJointAPI``. In the temporary physics export,
Isaac Lab translates authored ``physxJoint:maxJointVelocity`` and
``physxJoint:armature`` to ``NewtonJointAPI`` values. Angular velocity stays in
USD degrees per second; linear velocity and armature retain their USD units.
Authored modern values take precedence, and existing per-axis PhysX overrides
remain intact. Source assets and the live stage are not edited, so other physics
backends and older OVPhysX runtimes keep their previous behavior.

The legacy ``physxJoint:jointFriction`` coefficient has no equivalent in the effort-based
friction model, so OVPhysX ignores it, as Newton does. Articulations write the friction efforts
their actuator configuration declares (``friction``, ``dynamic_friction`` and
``viscous_friction``) when they initialize; declare them there for an asset that authors the
legacy coefficient. A joint whose actuator leaves friction unset keeps the effort-based friction
authored in USD (``newton:friction`` or ``PhysxJointAxisAPI`` friction efforts), which defaults
to zero. Time-sampled legacy velocity and armature settings, and settings on unsupported joint
types, cannot be represented and require migration. This compatibility layer does not promise
identical trajectories across PhysX engine versions.

Testing the Installation
------------------------

First check that the Python package and runtime wheel import correctly:

.. tab-set::

   .. tab-item:: uv (Recommended)

      .. code-block:: bash

          uv run --extra ovphysx --extra test python -c "import ovphysx.types; from isaaclab_ov.physics import OvPhysxCfg; print('OvPhysX runtime OK')"

Then run a small backend smoke test:

.. tab-set::

   .. tab-item:: uv (Recommended)

      .. code-block:: bash

          uv run --extra ovphysx --extra test python -m pytest source/isaaclab_ov/test/assets/test_rigid_object.py::test_rigid_object_real_ovphysx_seams -k cpu

To try a task that declares an OvPhysX physics preset, use the same preset CLI
syntax as the other backends:

.. tab-set::

   .. tab-item:: uv (Recommended)

      .. code-block:: bash

          uv run --extra ovphysx isaaclab zero_agent --task Isaac-Cartpole-Direct \
              --num_envs 128 --max_steps 64 physics=ovphysx

This command runs a 64-step headless zero-action rollout and then exits.

Supported locomotion environments
---------------------------------

Use the :doc:`environment browser </source/isaaclab/environments>` or task help
for the available ``physics=`` presets. To list launchable combinations:

.. code-block:: bash

   uv run --extra ovphysx isaaclab list_envs --show_presets --keyword Velocity

Playback uses the same ``physics=ovphysx`` selector as training.

.. dropdown:: Locomotion task examples

   * ``Isaac-Ant-Direct``
   * ``Isaac-Humanoid-Direct``
   * ``IsaacContrib-Velocity-Rough-AnymalB``
   * ``IsaacContrib-Velocity-Rough-AnymalC``
   * ``Isaac-Velocity-Flat-AnymalD``
   * ``Isaac-Velocity-Rough-AnymalD``
   * ``IsaacContrib-Velocity-Rough-UnitreeA1``
   * ``IsaacContrib-Velocity-Rough-UnitreeGo1``
   * ``Isaac-Velocity-Rough-UnitreeGo2``
   * ``Isaac-Velocity-Rough-Cassie``
   * ``Isaac-Velocity-Rough-G1``
   * ``Isaac-Velocity-Rough-H1``

Heterogeneous cloning
---------------------

OvPhysX 0.6.3 is required for heterogeneous runtime cloning. Tensor bindings use
numeric environment order so indexed resets, actions and observations address
the correct variant. Variants may differ in geometry but must preserve body,
joint and tendon layout. Isaac Lab checks prototype rotation axes and tendon layouts;
OVPhysX checks body and joint metadata when binding articulations.

The clone context compiles the plan's prototypes and world assignments once.
The physics manager attaches one exported stage, replays the native copies, and
warms the runtime before assets and sensors bind. Hard reset reuses the same
declarations; there is no separate consumable queue. Binding paths come from the
plan's world layout and environment template, not from native clone order.

Configured scenes author only prototypes before replication. Environment poses come from the clone plan:
USD replication creates frames for Kit, and OVPhysX places originals in its private import before native cloning.
OVRTX and OVStage populate their required environment frames in private USD exports, then apply the planned poses.
The SDK's CPU hierarchy computation requires USD-populated frames. Export filtering still excludes unrouted
prototypes and any destinations already materialized by USD replication.

Authored sources all receive native environment ID zero. Every world containing
a source or USD-only physics therefore imports all its declared assets as originals. Other worlds
clone their assets from a complete original world of the same composition,
using one native environment ID per destination world. This keeps a robot,
table and object able to contact one another without destination placeholders.
Only declared asset subtrees are copied; unrelated authored assets are retained.

Original worlds are isolated with USD collision groups. Native GPU physics copies additionally use
native environment-ID filtering. A scene collision filter, or authored collision groups across several
worlds, instead imports the full stage without native environment IDs, so it cannot use shared OVStage
cloning. When :ref:`shared OVStage cloning <ov-clone-routing>` is enabled,
both backends attach to one OVStage and clone it once; these copies use the authored USD collision groups.
Native physics cloning remains the default while shared-stage cold binding lookup is slow in OVPhysX 0.6.3.
CPU has no native environment-ID filtering
in OvPhysX 0.6.3, so it imports all declared USD copies and uses collision groups.
Large overlapping original layouts can still exhaust broadphase pair capacity;
use spatially separated environments.

Compiled-stage cache
--------------------

OvPhysX 0.8 can store compiled physics stages in the cooked-collider cache
directory. Large deformable scenes can attach faster with compiled-stage
caching disabled. Set ``OvPhysxCfg(disable_compiled_stage_cache=True)`` to opt
out for a scene. The Franka cloth and soft-beam lift tasks set this option
in their ``physics=ovphysx`` presets. The default inherits the runtime mode.

The opt-out does not affect cooked-collider caching. Isaac Lab restores the
process-wide compiled-stage cache setting after submitting the attach task.
Code using the native OvPhysX API in the same process should avoid attaching
a separate stage concurrently with an Isaac Lab attach.

Deformable limitations
----------------------

OvPhysX deformables currently require every body matched by one
:class:`~isaaclab.assets.DeformableObject` to have the same number of simulation
nodes. Initialization raises an error for mixed node counts instead of exposing
padded state that would produce incorrect reductions.

Deformable scenes also require full-stage materialization. Startup cost therefore
grows with the number of authored environments. For large scenes, see
`Compiled-stage cache`_ for the cache opt-out used by the Franka cloth and
soft-beam lift presets. Deformable bodies are not supported by the heterogeneous
fast-path cloner.

.. _ovphysx-native-access:

Native access
-------------

Use native access when the shared asset and sensor APIs do not expose the data
or operation you need. Reuse an Isaac Lab-owned handle when its selection matches;
create raw access only for additional capabilities. Native writes can bypass Isaac
Lab's caches and validation, so follow the ownership and synchronization rules below.

Mental model
~~~~~~~~~~~~

OvPhysX exposes generic ``TensorBinding`` objects. A binding combines a prim
selection with one installed ``TensorType``; it is not an asset-specific native
storage object. Callers explicitly pull values into their own buffer with
``read()`` and push a buffer back with ``write()``. Isaac Lab optionally wraps
these bindings in :class:`~isaaclab_ov.sim.views.OvPhysxView` for a
string-keyed, guarded convenience surface.

Lifecycle prerequisite
~~~~~~~~~~~~~~~~~~~~~~

Create bindings only after the OvPhysX simulation has initialized and reset,
when its native runtime is live. A stage reload, a reset path that rebuilds the
stage or runtime, and manager teardown invalidate all existing bindings and
views. Reacquire them afterwards.

Get the active OvPhysX handle from the manager after the lifecycle prerequisite:

.. code-block:: python

   physx = sim.backend_manager.get_physx_instance()
   if physx is None:
       raise RuntimeError("OvPhysX has not been constructed; initialize and reset the simulation first.")

A non-``None`` handle proves only that the manager constructed an OvPhysX instance; it is not a
readiness predicate for the current simulation context. Manager teardown releases the instance
and clears this handle. Initialize and reset the current context before access, and always
reacquire the handle before creating new bindings or views.

.. _ovphysx-live-ovd-recording:

Record OVD during a running simulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

OVD recording capability is a process-wide OvPhysX setting, fixed while any native instance is
alive. Set ``OvPhysxCfg(ovd_recording_capable=True)`` before the first instance is created. The
default, ``None``, keeps the SDK setting, which is off in a fresh process. An explicit ``True`` or
``False`` must match any live native instance; to change it, close every instance or start a new
process. Enabling capability provisions recording resources and can affect simulation performance
while no capture is running.

After the lifecycle prerequisite above, start and stop captures on the native handle from the
stepping thread, between completed steps. A late start snapshots the current scene. One capture can
be active per process: stop it on the instance that started it, and stop it explicitly before
teardown to receive recording errors. A forced re-warm or a context close ends the active capture.
After a stop, the simulation keeps stepping and can start another capture.

This headless example takes several steps before starting a file capture.

.. code-block:: python

   from ovphysx import OmniPvdDestination
   from pxr import UsdGeom, UsdPhysics

   from isaaclab.sim import SimulationCfg, build_simulation_context
   from isaaclab_ov.physics import OvPhysxCfg

   cfg = SimulationCfg(device="cpu", physics=OvPhysxCfg(ovd_recording_capable=True))
   with build_simulation_context(sim_cfg=cfg) as sim:
       cube = UsdGeom.Cube.Define(sim.stage, "/World/Cube")
       cube.AddTranslateOp().Set((0.0, 0.0, 2.0))
       UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
       UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
       sim.reset()

       for _ in range(10):
           sim.step(visualize=False)

       physx = sim.backend_manager.get_physx_instance()
       physx.start_recording(OmniPvdDestination.file("captures/late.ovd"))
       try:
           for _ in range(20):
               sim.step(visualize=False)
       finally:
           physx.stop_recording()

       for _ in range(10):
           sim.step(visualize=False)

See the `OVPhysX recording guide <https://nvidia-omniverse.github.io/PhysX/ovphysx/0.8.0/tutorials/omnipvd_recording.html>`_
for file, directory, and TCP destinations and the runtime's performance details.

Reuse Isaac Lab-owned access
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reuse the convenience view already owned by an Isaac Lab asset when its
selection matches:

.. code-block:: python

   object_view = scene["object"].root_view
   poses = object_view.get_attribute("rigid_body_pose")

Create raw access
~~~~~~~~~~~~~~~~~

Create a raw binding when the desired selection is not already owned by an
Isaac Lab asset. The following representative pose binding is float32 and
uses the simulation device; it is not a generic allocator for every tensor
type:

.. code-block:: python

   import warp as wp
   from ovphysx.types import TensorType

   binding = physx.create_tensor_binding(
       pattern="/World/envs/env_*/Object",
       tensor_type=TensorType.RIGID_BODY_POSE,
   )
   try:
       poses = wp.empty(
           tuple(binding.shape),
           dtype=wp.float32,
           device=sim.backend_manager.get_device(),
       )
       binding.read(poses)
       binding.write(poses)
   finally:
       binding.destroy()

Before allocating a buffer, inspect ``binding.shape``, ``binding.dtype``, the
binding's count, and its path metadata. Match the binding shape and DLPack scalar
metadata exactly, and respect the binding's native device and access mode.
``RIGID_BODY_POSE`` has the float32 layout used above, but another tensor type
can have a different scalar dtype, shape, native device, or write permission.

For a new selection, construct :class:`~isaaclab_ov.sim.views.OvPhysxView`
with the native runtime and a Tensor API pattern:

.. code-block:: python

   from isaaclab_ov.sim.views import OvPhysxView

   view = OvPhysxView(
       physx,
       pattern="/World/envs/env_*/Object",
       device=sim.backend_manager.get_device(),
   )
   try:
       if view.try_binding_for("rigid_body_pose") is not None:
           poses = view.get_attribute("rigid_body_pose")
           view.set_attribute("rigid_body_pose", poses)
           view.read_into("rigid_body_pose", poses)
   finally:
       view.close()

``try_binding_for`` attempts to create a binding for this selection and returns
``None`` when a valid type is unavailable. ``binding_for`` returns a raw binding
and bypasses the view's device, dtype, shape, and read-only guards.

Read/write semantics
~~~~~~~~~~~~~~~~~~~~

Raw ``binding.read(buffer)`` calls pull values into caller-owned buffers, while
``binding.write(buffer)`` calls push values to the simulation. Editing a local
buffer alone does not change the simulation. The guarded
:meth:`~isaaclab_ov.sim.views.OvPhysxView.get_attribute`,
:meth:`~isaaclab_ov.sim.views.OvPhysxView.read_into`, and
:meth:`~isaaclab_ov.sim.views.OvPhysxView.set_attribute` paths provide the
same pull/push boundary while validating the binding's shape, scalar dtype,
native device, and writable access.

Ownership, synchronization, and invalidation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Allocate buffers on the binding's required device and match its shape and
DLPack scalar metadata. State tensors normally use the simulation device, while
some property tensors are CPU-only. :class:`~isaaclab_ov.sim.views.OvPhysxView`
validates these requirements and can reinterpret supported flat scalar layouts
as structured Warp values, but it does not move data between CPU and GPU.

On a CUDA simulation, an :class:`~isaaclab_ov.sim.views.OvPhysxView` created by
``sim.backend_manager.backend.create_view(...)``, as the assets and sensors create
theirs, replays OvPhysX session reads and writes captured into CUDA graphs instead
of blocking ``TensorBinding`` calls:

- **Reads** (``read_into``, ``get_attribute`` with ``out``): poses, velocities,
  accelerations, joint state, Jacobians, mass matrices and deformable nodes.
- **Writes** (``set_attribute`` from a Warp array, whole or by ``mask``): joint
  targets, actuation forces, rigid-body poses and velocities, and whole wrench
  writes. The next simulation step waits for them.
- **Still** ``TensorBinding``: articulation root and joint state, masked wrenches,
  rigid-body writes to a view that includes articulation links, writes by
  ``indices`` or from host data, properties, and CPU simulations.

The assets follow these rules; code that drives a view directly follows them too:

- Pass destination, source and mask buffers kept across calls, since each
  captures once; masks are Warp ``bool`` arrays on the simulation device.
- Make session calls and the view's ``TensorBinding`` calls on one stream, the
  current Warp stream at the first replay; another stream raises ``RuntimeError``.
- Keep a view's prims in one ``UsdPhysics.Scene``; otherwise the first session
  call raises ``ValueError``.
- After writing joint or root state, set
  ``sim.backend_manager.kinematics_dirty = True`` before ``sim.forward()``.
- Make structural edits on the USD stage before the first ``sim.reset()``:
  OvPhysX does not report edits made through the native handle.

To record session calls into its own CUDA graph, a caller:

1. Runs each call once outside the capture.
2. Replays the graph on the session's stream, or on another stream that first
   waits for it; it then synchronizes that stream before the next step, closing a
   view, or writing a centre of mass.
3. Calls ``sim.forward()`` on that stream before the replay after a state write.
4. Captures the graph again after closing a view or writing a centre of mass.

Use ``try_binding_for`` when a tensor type might not apply to the selected
prims. Reacquire raw bindings and convenience views after reset paths that
rebuild the stage or runtime, or after teardown. Destroy raw bindings and close
custom views before they are no longer needed. Manager teardown closes tracked
``OvPhysxView`` instances before releasing the runtime, but explicit cleanup
avoids retaining their bindings for the rest of a long-lived simulation.

Authoritative references
~~~~~~~~~~~~~~~~~~~~~~~~

The generated Isaac Lab reference for
:class:`~isaaclab_ov.sim.views.OvPhysxView` documents the convenience
view. The repository metadata pins OvPhysX to a version but does not provide
a versioned official OvPhysX documentation URL, so inspect the installed
``TensorType`` and binding metadata at runtime.

.. _status-and-follow-up:

Where to go next
----------------

* :doc:`/source/isaaclab/environments` — tasks and backend presets.
* :ref:`backend-architecture` — shared factories and resource ownership.
* :doc:`/source/concepts/scene_data_providers` — shared scene data for renderers and visualizers.
