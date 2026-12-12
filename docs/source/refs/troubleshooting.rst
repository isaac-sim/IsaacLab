Tricks and Troubleshooting
==========================

.. Maintenance notes

   This page is the source of truth for the ``isaaclab-setup-troubleshooting`` agent skill
   (`skills/user/setup-troubleshooting/ <../../../skills/user/setup-troubleshooting/SKILL.md>`__).
   When you change this page, update the skill so agent guidance stays in sync. See
   :doc:`/source/developer-tools/agent_skills`.

Find fixes for installation, launch, simulation, and training problems below.

.. contents::
   :local:
   :depth: 2


Installation and imports
------------------------

An Isaac Lab package cannot be imported
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A ``ModuleNotFoundError`` naming an Isaac Lab package almost always means the command is
not running inside the Isaac Lab environment, rather than that the package was skipped at
install time. Most packages cannot be deselected at all.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Missing module
     - What it means
   * - ``isaaclab``, ``isaaclab_assets``, ``isaaclab_tasks``, ``isaaclab_ov``, ``isaaclab_newton``, ``isaaclab_neural``, ``isaaclab_rl``,
       ``isaaclab_visualizers``, ``isaaclab_contrib``, ``isaaclab_experimental``, ``isaaclab_ppisp``,
       ``isaaclab_tasks_experimental``
     - Core packages installed by ``uv sync``. Check that your command uses the
       checkout's uv environment.
   * - ``isaaclab_mimic``, ``isaaclab_teleop``
     - Optional integrations. Select the ``mimic`` or ``teleop`` extra for your workflow.
   * - ``isaaclab_fovi``, ``fovi``
     - The optional, experimental foveated camera. Select the ``fovi`` extra, for example
       ``uv run --extra fovi isaaclab example foveated-camera``. Without it, the
       ``IsaacContrib-Cartpole-Camera-Fovi`` task is not registered.
   * - ``rsl_rl``, ``rl_games``, ``skrl``, ``stable_baselines3``
     - ``rsl_rl`` is installed by default. Select ``rl-games``, ``skrl``, or ``sb3``
       for the other frameworks, for example ``uv run --extra skrl isaaclab train ...``.
   * - ``newton_neural``
     - Optional library of neural robot dynamics models, which the ``newton_nerd`` and
       ``newton_mjwarp_nerd`` physics presets and the scripts under ``scripts/neural`` run.
       Select the ``newton-neural`` extra, for example
       ``uv run --extra newton-neural isaaclab train ...``. See :ref:`newton-neural-robot-dynamics`.

First check whether the package resolves in the uv-managed environment, from the
repository root:

.. code-block:: bash

   uv run python -c "import isaaclab_tasks; print('ok')"

If that succeeds but your own command fails, the command is running against a different
interpreter. Re-run it through ``uv run`` from the repository root:

.. code-block:: bash

   uv run python scripts/environments/random_agent.py --task Isaac-Cartpole --num_envs 4

If the import fails under ``uv run`` as well, recreate the documented source-install
environment for your workflow.

.. note::

   Optional dependencies such as ``ovrtx`` and ``tetrahedralization`` require
   an explicit extra, for example ``uv run --extra ovrtx isaaclab train ...``.

   RLinf also requires model-specific dependency pins. Follow :ref:`rlinf-post-training`
   to install them, then launch with ``uv run --no-sync isaaclab train --rl_library rlinf ...``.
   Using plain ``uv run`` or ``uv run --extra rlinf`` synchronizes against ``uv.lock``
   and can replace the GR00T-compatible versions. Use ``uv run --no-sync hf download ...``
   for model downloads in that environment as well.


PhysX backends
--------------

These entries apply to the ``physics=ovphysx`` backend.

Simulation instability with newly imported robots
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When importing new robots into Isaac Lab or setting up a new environment, simulation instability
can often appear if the assets have not been tuned with reasonable simulation parameters.
In reinforcement learning scenarios, this will often result in NaNs propagating into the learning pipeline
due to invalid states in the simulation.

If this happens, we recommend consulting the
`Articulation and Robot Simulation Stability Guide <https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/guides/articulation_stability_guide.html>`_
which recommends various simulation parameters and best practices to achieve better stability in robot simulations.

Recording a simulation with OmniPVD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The `Omniverse PhysX Visual Debugger <https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/ux/source/omni.physx.pvd/docs/dev_guide/physx_visual_debugger.html>`_
allows for recording of data of PhysX simulations, which can often help diagnose simulation
issues and aid the debugging process.

To capture OmniPVD data in Isaac Lab, see :ref:`ovphysx-live-ovd-recording`.


GPU buffer capacity errors
~~~~~~~~~~~~~~~~~~~~~~~~~~

When using the GPU pipeline, the buffers used for the physics simulation are allocated on
the GPU only once at the start of the simulation. They do not grow dynamically as the number
of collisions or objects in the scene changes. If the scene exceeds the size of a buffer, the
simulation fails with an error such as:

.. code:: bash

    PhysX error: the application need to increase the PxgDynamicsMemoryConfig::foundLostPairsCapacity
    parameter to 3072, otherwise the simulation will miss interactions

Raise the matching field on :class:`~isaaclab_ov.physics.OvPhysxCfg`. The field is named after
the PhysX parameter — for the error above it is
:attr:`~isaaclab_ov.physics.OvPhysxCfg.gpu_found_lost_pairs_capacity`:

.. code:: python

    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationContext
    from isaaclab_ov.physics import OvPhysxCfg

    sim_cfg = sim_utils.SimulationCfg(physics=OvPhysxCfg(gpu_found_lost_pairs_capacity=2**22))
    sim = SimulationContext(sim_cfg)

Inside a task, set it on the ``ovphysx`` entry of the task's physics preset.

The defaults are already large, so only raise a capacity when PhysX explicitly asks for it.
Please see :class:`~isaaclab.sim.SimulationCfg` for the other parameters that configure the
simulation.


Newton backends
---------------

These entries apply to the ``physics=newton_mjwarp`` and ``physics=newton_kamino`` backends.

.. _simulation-performance-troubleshooting:

Simulation or training runs slower than expected
------------------------------------------------

Start with a representative profile before changing physics or rendering settings. The
:doc:`Nsight Systems profiling guide <../how-to/profile_with_nsys>` can help distinguish time spent
in physics, rendering, environment code, and policy inference.

For PhysX workloads, check the following common causes:

* **Unneeded visualization:** Commands that do not select a visualizer with ``--viz`` launch without a
  viewer, even if a configuration lists visualizers in ``SimulationCfg.visualizer_cfgs``. Drop ``--viz``.
* **Excessive collision work:** Avoid duplicated or overlapping collision geometry and use the
  simplest collider that provides the required fidelity.
* **GPU collider fallbacks:** A warning that a convex mesh failed to cook as GPU-compatible means
  its collision handling falls back to the CPU. Replace the collider with a primitive or bounding
  box approximation when possible. A static triangle mesh is another option only when the geometry
  is not part of a dynamic rigid body.

For broader tuning guidance, including CPU/GPU selection, solver settings, rendering, sensors, and
CPU configuration, consult the maintained upstream guides:

* `Omni Physics Simulation Performance Guide
  <https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/guides/physics-performance.html>`_

For Newton-specific performance and solver parameters, see the
:ref:`Newton physics documentation <physics-backends-newton>`.


Joints actuate in PhysX but not in a Newton-based backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Newton resolves target modes for joints covered by an Isaac Lab actuator
configuration before constructing the solver. For an
:class:`~isaaclab.actuators.ImplicitActuatorCfg`, stiffness-only, damping-only,
both-gain, and zero-gain configurations select position, velocity, combined
position/velocity, and effort modes respectively. ``None`` retains the
corresponding imported USD gain. Explicit actuator configurations use effort
mode because Isaac Lab computes their effort directly.

Joints not covered by an Isaac Lab actuator configuration retain their imported
USD target modes. Thus, zero-gain USD drives no longer require
:attr:`~isaaclab.sim.spawners.from_files.UsdFileCfg.ensure_drives_exist` solely
to make a configured joint actuate in Newton. The option remains available for
workflows that need to author placeholder drives independently of an Isaac Lab
actuator configuration. See :ref:`import-new-asset-ensure-drives-exist` for
details.


Renderers and visualizers
-------------------------

Crash in ``libusd_tf`` / USD symbol collision with OVRTX
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you see a crash involving ``libusd_tf-*.so`` and conflicting USD versions
(e.g. ``pxrInternal_v0_25_5`` vs ``pxrInternal_v0_25_11``):

1. Ensure ``LD_PRELOAD`` is set to ovrtx's ``libcarb.so`` and install the OVRTX
   runtime with ``uv sync --extra ovrtx`` (see :ref:`modularized installation <installation-optional-extras>`)
2. Ensure no other package that bundles USD libraries, such as ``omniverse-kit``, is installed in
   the same environment

The Newton visualizer window does not appear
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Newton interactive viewer needs ``imgui-bundle``, which is a base dependency of Isaac
Lab. In a uv-managed environment it is always present, so a missing window normally points
at the display rather than the package. If you are running in an environment that was not
built from the Isaac Lab dependency set, install it explicitly:

.. code-block:: bash

   uv pip install imgui-bundle

The viser visualizer serves a web UI instead of opening a window
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--visualizer viser`` does not open a native window. Check the terminal for the served
URL; the default port is ``8080``, configurable through
``ViserBackendCfg.port``. The ``viser`` package ships in the
``viser`` extra.


Distributed training
--------------------

NCCL errors during multi-GPU training
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On some Linux multi-GPU systems, distributed training may fail with
``CUDA error: an illegal memory access was encountered`` reported by ``ProcessGroupNCCL``.
For documented NCCL workarounds, see :ref:`multi-gpu-nccl-troubleshooting`.


Debugging and diagnostics
-------------------------

Changing logging levels
~~~~~~~~~~~~~~~~~~~~~~~

By default, Isaac Lab logs messages at the ``WARN`` level and above on the terminal. You can change the logging
level to get more detailed logs.

To obtain more detailed logs, you can run your application with the following flags:

* ``--info``: This flag logs messages at the ``INFO`` level and above.
* ``--verbose``: This flag logs messages at the ``VERBOSE`` level and above.

For instance, to run a standalone script with verbose logging, you can use the following command:

.. tab-set::

   .. tab-item:: uv (Recommended)

      .. code-block:: bash

          # Run the standalone script with info logging
          uv run python scripts/tutorials/00_sim/create_empty.py --info

For more fine-grained control, you can modify the logging channels through the ``logger`` module.
For more information, please refer to its `documentation <https://docs.python.org/3/library/logging.html>`__.

Observing long load times at the start of the simulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first run compiles kernels and downloads assets, so it takes longer to start. Subsequent runs
reuse the caches and start faster.

Environment creation time may scale linearly with the number of environments. Expect a longer load
time if running with thousands of environments or if each environment contains a larger number of
assets.
