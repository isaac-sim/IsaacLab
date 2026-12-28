.. _developer_tools_benchmarking_run:

Run benchmarks
==============

Choose ``runtime``, ``play``, ``training``, or ``startup`` to measure your workload.
Use :ref:`micro-benchmarks <developer_tools_benchmarking_micro>` for individual
operations, :ref:`the Python API <developer_tools_benchmarking_api>` for automation,
or :ref:`multi-GPU benchmarks <developer_tools_benchmarking_multigpu>` for several GPUs.

Choose a workflow
-----------------

.. list-table::
   :header-rows: 1
   :widths: 55 20

   * - Question
     - Workflow
   * - Large environment-step capacity change
     - ``runtime``
   * - Trained-policy behavior or deployment throughput
     - ``play``
   * - End-to-end learning throughput or learning behavior
     - ``training``
   * - Launch, import, configuration, scene creation, or first-step latency
     - ``startup``
   * - Any of the above across several GPUs
     - ``<workflow>_multigpu``
   * - One asset or sensor operation
     - :ref:`developer_tools_benchmarking_micro`

For every comparison:

* Keep the workload and provenance fixed.
* Compare identical schema fields and measurement modes.
* Separate cold startup from steady state.

Runtime
-------

When to use it
~~~~~~~~~~~~~~

Use ``runtime`` to measure a task's environment-step capacity without policy
inference or learning. Use it to screen changes in simulation or task
throughput.

Run it
~~~~~~

From a source installation, run:

.. code-block:: bash

   uv run isaaclab benchmark runtime \
       --task Isaac-Cartpole-Direct \
       --num_envs 4096 \
       --warmup_steps 50 \
       --num_steps 1000 \
       --seed 42 \
       --benchmark_formatter schema,summary \
       --output_path ./benchmark_results

OVRTX camera tasks can compare synchronous against asynchronous (pipelined) rendering through a
Hydra override on the camera's renderer configuration:

.. code-block:: bash

   uv run --extra ovrtx isaaclab benchmark runtime \
       --task Isaac-Cartpole-Camera-Direct \
       --num_envs 256 \
       --warmup_steps 30 \
       --num_steps 200 \
       --benchmark_formatter schema,omniperf \
       --output_path ./results/ovrtx_async \
       physics=newton_mjwarp renderer=ovrtx presets=rgb \
       env.scene.tiled_camera.renderer_cfg.async_rendering=True

Only the OVRTX renderer implements asynchronous rendering.
See :ref:`renderers-async-data-flow` for how states, observations, and frames line up in each mode.

Read the result
~~~~~~~~~~~~~~~

The command prints a throughput and resource summary when the run finishes. The
JSON output contains the full result.

Read ``runtime.environment_step_timing.environment_step_fps`` for the aggregate
environment-step rate. Runtime samples random actions before starting the
``env.step()`` timer, so random-action generation is outside this timing. For a
runtime run, ``runtime.collection_fps`` and ``runtime.total_fps`` describe the
same random-action stepping workload.

Render and physics scope profiling requires a non-``None`` ``benchmark_mode`` in the
task configuration. If the field is absent or ``None``, both scopes remain disabled
even when their profiling flags are set; standard runtime reports are still produced.

For ``Isaac-RenderBenchmark-Franka-Cabinet``, an unset ``BENCHMARK_MODE`` defaults to
``None``: physics and camera rendering still run, without benchmark animation or
scope profiling. Set ``BENCHMARK_MODE=render`` to write analytic joint poses after
physics, while ``BENCHMARK_MODE=physics_render``
sets actuator targets before physics. Both modes still step physics. Direct posing
requires ``scene.lazy_sensor_update=True``.

Set ``ISAACLAB_PHYSICS_PROFILE=1`` to time physics steps with
:func:`~isaaclab.benchmark.stepping.profile_physics_steps`.
``ISAACLAB_RENDER_PROFILE=1`` uses
:func:`~isaaclab.benchmark.stepping.profile_renderers` to time renderer ``render()``
calls, excluding scene updates and output readback. Wrappers are installed after
warmup and removed when measurement ends, including on failure.

The render sweep enables both flags and requires ``BENCHMARK_MODE=render`` or
``BENCHMARK_MODE=physics_render``. Ordered ``[scope, elapsed_ms]`` samples are saved
under ``timings_ms`` in ``<output_path>/profile_timings.json``. The bundle's ``extra``
dictionary stores ``physics_mean_ms``, ``physics_std_ms``, ``physics_max_ms``,
``physics_calls``, and corresponding ``render_*`` summaries. Disabled scopes add
no keys. Schema version 1.5 also records active physics solvers and their coupling method.
OmniPerf output includes the same profiling summaries.

These statistics describe individual calls after warmup. The render sweep reads
a separate profiling directory per profile, groups physics calls by rendered frame,
and discards padding frames. Synchronization changes execution overlap, so use
these runs for diagnosis rather than throughput comparisons.

.. dropdown:: Canonical workstation output and provenance

   Headless runtime summary (output abbreviated):

   .. code-block:: text

      |                                   Summary Report                                   |
      | workflow_name: benchmark_runtime                                                   |
      | task: Isaac-Cartpole-Direct                                                        |
      | num_envs: 4096                                                                     |
      |   Collection FPS (mean/std/max): 857289.11 / 88395.50 / 983383.55 FPS              |
      |   Total FPS (mean/std/max): 857289.11 / 88395.50 / 983383.55 FPS                   |
      |   Environment Step Host-Return FPS (mean/std/max): 857648.65 / 88448.67 /          |
      | 983822.18 FPS                                                                      |
      [... output abbreviated ...]

   Headless typed-schema excerpt:

   .. code-block:: json

      {
        "schema_version": "1.5",
        "run": {
          "config": {"physics_backend": "physx", "rendering_backend": "none", "presets": ["physx"],
                     "physics_solvers": ["physx"], "physics_coupling": null},
          "task": "Isaac-Cartpole-Direct", "seed": 42, "status": "completed", "num_envs": 4096
        },
        "runtime": {
          "iterations_completed": 1000,
          "collection_fps": {"mean": 857289.1054855952},
          "total_fps": {"mean": 857289.1054855952},
          "environment_step_timing": {
            "environment_step_fps": {"mean": 857648.6464583826},
            "environment_step_calls": 1000, "measurement_mode": "host_return"
          }
        }
      }

   Capture provenance: Intel(R) Core(TM) i9-14900K CPU, NVIDIA GeForce RTX 5090
   GPU, Ubuntu 24.04.3, revision
   f02ca894a91f9db3a9ab0d42fcf23a5bc5eae22d. The run used PhysX, seed 42,
   50 warm-up steps, and a 1000-step measured window with
   Isaac-Cartpole-Direct and 4096 environments. The approved balanced power profile used intel_pstate with
   powersave governors and balance_performance energy preferences.

``--warmup_steps`` runs the exact number of excluded environment steps before
the measured window. Runtime executes ``warmup_steps + num_steps`` total
``env.step()`` calls, while the throughput window always contains exactly
``num_steps`` calls. With nonzero warm-up, the first warm-up step supplies the
separate ``first_step`` startup diagnostic. With zero warm-up, the first measured
step supplies that diagnostic without being removed from the measured window.

What not to infer
~~~~~~~~~~~~~~~~~

Do not infer policy-serving or training performance from a runtime result. It
contains neither policy inference nor a policy update. Do not compare its FPS
against a rendered, differently sized, or differently instrumented workload.

Play
----

When to use it
~~~~~~~~~~~~~~

Use ``play`` to measure a trained policy's rollout throughput or evaluate its
behavior. First run ``training`` to produce a checkpoint for the same RL library
and task, or supply another compatible checkpoint.

Run it
~~~~~~

.. code-block:: bash

   uv run isaaclab benchmark play \
       --rl_library rsl_rl \
       --task Isaac-Cartpole-Direct \
       --num_envs 4096 \
       --num_steps 1000 \
       --warmup_steps 50 \
       --checkpoint /path/to/model.pt \
       --seed 42 \
       --benchmark_formatter schema,summary \
       --output_path ./benchmark_results/play

Read the result
~~~~~~~~~~~~~~~

Use ``runtime.collection_fps`` or ``runtime.total_fps`` for policy inference
plus rollout. Both fields describe the same scope in play. Use
``runtime.environment_step_timing.environment_step_fps`` to isolate the
``env.step()`` boundary. ``reward``, ``ep_length``, and ``success_rate`` are
computed only from completed episodes and can be ``null`` when the measured
window completes no episodes or the task reports no success value.

.. code-block:: text

   runtime.collection_fps
   runtime.total_fps
   runtime.environment_step_timing.environment_step_fps

``--warmup_steps`` excludes only the first N ``env.step()`` calls from
``runtime.environment_step_timing``. It does not exclude those steps from
collection FPS, total FPS, policy evaluation, episode statistics, or wall time.

The typed result adds play-specific ``reward``, ``ep_length``,
``success_rate``, and ``checkpoint_path`` fields to the canonical runtime
envelope shown above. Capture the same hardware, software revision, workload,
seed, warm-up, rendering, and power-profile provenance for comparisons.

What not to infer
~~~~~~~~~~~~~~~~~

Do not interpret play collection FPS as environment-only performance. Absent
episode metrics do not mean zero reward or zero success. A play run does not
measure learning or policy-update throughput.

Training
--------

When to use it
~~~~~~~~~~~~~~

Use ``training`` to measure end-to-end learning throughput and learning
behavior. The run writes the RL library's normal logs and checkpoints. Pass a
compatible saved checkpoint to ``play``.

Run it
~~~~~~

.. code-block:: bash

   uv run isaaclab benchmark training \
       --rl_library rsl_rl \
       --task Isaac-Cartpole-Direct \
       --num_envs 4096 \
       --max_iterations 100 \
       --warmup_steps 50 \
       --seed 42 \
       --benchmark_formatter schema,summary \
       --output_path ./benchmark_results/training

Read the result
~~~~~~~~~~~~~~~

The command prints a throughput, resource, and learning summary when the run
finishes. The JSON output contains the full result.

Use ``runtime.collection_fps`` for rollout collection without policy update,
``runtime.total_fps`` for collection plus update, and
``runtime.environment_step_timing.environment_step_fps`` for environment-only
stepping. Inspect ``learning.reward`` and ``learning.ep_length`` for learning
behavior instead of reducing training to one throughput value.

.. code-block:: text

   runtime.collection_fps
   runtime.total_fps
   runtime.environment_step_timing.environment_step_fps
   learning.reward
   learning.ep_length

``--warmup_steps`` excludes only the first N ``env.step()`` calls from
``runtime.environment_step_timing``. It does not exclude work from collection
FPS, total FPS, learning curves, policy evaluation, episode statistics, or wall
time.

The typed result adds training-specific ``run.framework``,
``run.max_iterations``, ``learning``, ``success_rate``, and
``checkpoint_path`` fields to the canonical runtime envelope shown above.
Capture the same provenance plus the RL library and training-iteration count.

What not to infer
~~~~~~~~~~~~~~~~~

Do not treat a faster environment-step rate as proof of faster end-to-end
training or equivalent learning. Do not compare short training curves as if
they established final policy quality.

.. _developer_tools_benchmarking_multigpu:

Multi-GPU
---------

Append ``_multigpu`` to ``startup``, ``runtime``, or ``training`` to run one
benchmark rank per GPU. The :ref:`train_multigpu-command` guide is the canonical
reference for the three workflows, launcher options, multi-node setup, supported
RL libraries, and result interpretation.

Startup
-------

When to use it
~~~~~~~~~~~~~~

Use ``startup`` to investigate launch or cold initialization. Faster startup
shortens the edit-run-debug cycle. The workflow separates five cold phases:

* ``app_launch`` enters the simulation launcher and initializes its runtime.
* ``python_imports`` imports launcher, task-registration, and runtime libraries.
* ``task_config`` resolves the requested task configuration.
* ``env_creation`` runs ``gym.make()`` and the initial ``env.reset()``.
* ``first_step`` runs the first ``env.step()`` and waits for device completion.

Run it
~~~~~~

.. code-block:: bash

   uv run isaaclab benchmark startup \
       --task Isaac-Cartpole-Direct \
       --num_envs 4096 \
       --top_n 30 \
       --seed 42 \
       --benchmark_formatter schema,summary \
       --output_path ./benchmark_results/startup

Read the result
~~~~~~~~~~~~~~~

A per-phase wall-time summary is printed to the console when the run finishes,
including the timers that ran during ``env_creation``. The JSON output holds the
full profile.

Read the wall time and attributed functions under each entry in ``phases``.

.. code-block:: text

   phases.<phase>.total_time_s
   phases.<phase>.top_functions

Pass ``--whitelist_config scripts/benchmarks/startup_whitelist.yaml`` to select
stable ``fnmatch`` patterns for specific phases. Whitelist mode ignores
``--top_n`` for listed phases. The output still includes unmatched patterns.
Their own time, cumulative time, and call count are zero. This keeps dashboard
keys stable. The command also logs a warning that names each unmatched pattern.

Patterns match profile labels built relative to each installed package root.
In-repo functions have no package prefix
(``utils.assets:_find_asset_dependencies``). External packages keep their full
dotted path (``warp._src.context:launch``).

The typed result replaces runtime throughput fields with startup-specific
``config`` and ``phases`` mappings. Each phase reports wall time and selected
profile entries. Capture the same provenance plus cache state, process order,
``top_n``, and whitelist configuration.

Startup deliberately has no warm-up: cold work is the measurement. Run it in a
fresh process and control cache state and execution order when comparing runs.

What not to infer
~~~~~~~~~~~~~~~~~

``cProfile`` is an attribution tool with observer cost. Treat phase wall times
and function attribution as cold-start diagnostics, not as steady-state
throughput or an unperturbed timing trace.

Measurement boundaries
----------------------

The primary rates have these boundaries:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Field and workflow
     - Measured scope
   * - ``runtime.environment_step_timing.environment_step_fps`` (runtime)
     - ``env.step()`` under random actions. Random-action generation is excluded.
   * - ``runtime.collection_fps`` (play)
     - Policy inference and rollout, including ``env.step()``.
   * - ``runtime.environment_step_timing.environment_step_fps`` (play)
     - ``env.step()`` only. Policy inference is excluded.
   * - ``runtime.collection_fps`` (training)
     - Rollout collection. Policy update is excluded.
   * - ``runtime.total_fps`` (training)
     - Collection and policy update together.
   * - ``runtime.environment_step_timing.environment_step_fps`` (training)
     - ``env.step()`` only. Inference and learning are excluded.
   * - ``phases.<phase>.total_time_s`` (startup)
     - Cold startup work. This is not steady-state throughput.

Compare runs only when the schema field name and
``runtime.environment_step_timing.measurement_mode`` match. Matching FPS units
alone is not enough.

Rendered workloads
------------------

Rendering changes the workload. Use a camera task, renderer, and sensor preset
explicitly:

.. code-block:: bash

   uv run isaaclab benchmark runtime \
       --task Isaac-Cartpole-Camera-Direct \
       --num_envs 1024 \
       --warmup_steps 50 \
       --num_steps 1000 \
       --seed 42 \
       --benchmark_formatter schema,summary \
       --output_path ./benchmark_results/rendered \
       physics=ovphysx renderer=ovrtx presets=rgb

The camera task, 1024 environments, RTX renderer, and RGB preset make this a
different workload from the headless ``Isaac-Cartpole-Direct`` walkthrough. Do
not compare their FPS as a backend-only delta.

Physics backends
----------------

Keep the command fixed and substitute one physics selector:

.. code-block:: text

   physics=newton_mjwarp
   physics=ovphysx

For a backend comparison, keep the task, environment count, seed, presets,
renderer, warm-up, measured window, and measurement mode identical. A renderer
or task that is valid for one backend may be incompatible with another. Choose
a common supported workload before collecting the comparison.

Read the output
---------------

``--benchmark_formatter`` accepts a comma-separated list. The formatters serve
different consumers:

* ``schema`` writes the stable typed bundle. Use it for analysis, comparison,
  and archival evidence.
* ``summary`` prints a terminal report and also writes flat metrics JSON.
* ``json`` writes all legacy flat phases, measurements, and metadata.
* ``osmo`` writes per-phase, single-value KPI documents for Osmo ingestion.
* ``omniperf`` writes phase-grouped KPI JSON for performance tracking and
  database upload.

Use ``schema,summary`` for interactive runs. These ``jq`` queries address the
typed schema paths:

.. code-block:: bash

   jq '.run, .runtime.collection_fps, .runtime.total_fps' benchmark_*_schema.json
   jq '.runtime.environment_step_timing' benchmark_*_schema.json
   jq '.phases' benchmark_startup_*_schema.json

With multiple formatters, filenames include ``_summary`` and ``_schema`` for
the summary and typed bundle respectively.

Evidence levels
~~~~~~~~~~~~~~~

Choose the evidence level before collecting data:

* **One-run exploration:** use one controlled run to check direction, find a
  bottleneck, or validate the benchmark setup. Do not publish a performance
  claim from it.
* **Gross regression screening:** use at least three paired independent
  processes with rotated seeds and execution order. Pair baseline and candidate
  runs collected under the same conditions.
* **Performance claims:** use at least three independent processes and longer,
  repeated training runs. The runs must cover the behavior being claimed. A
  short throughput probe is not enough.

Compare runs
------------

Report individual run values, paired deltas, and dispersion or confidence
intervals. Label a result inconclusive when the interval for the delta crosses
zero. Avoid reporting only the best run or only an aggregate.

Control background activity. Record any changes alongside each run.

Every advertised result must include this provenance:

.. list-table:: Required provenance
   :header-rows: 1
   :widths: 22 78

   * - Group
     - Required fields
   * - Hardware
     - CPU model, physical core count, RAM, and GPU.
   * - Software
     - OS, physics backend, software versions, and revision.
   * - Workload
     - Task, environment count, seed, warm-up, measured window, and rendering
       configuration.
   * - Run conditions
     - Power profile and execution order.

Performance depends on the full CPU, GPU, software, and workload configuration.
It is not a property of the GPU alone. Process CPU utilization is summed across
cores, so it can exceed 100%.

Synchronized-step diagnostics
---------------------------------

Runtime, play, and training accept this optional diagnostic flag:

.. code-block:: bash

   --measure_sync_step

It changes ``measurement_mode`` from ``host_return`` to
``serialized_synchronized``. The diagnostic synchronizes before environment
and simulation boundaries. It also serializes work that normally runs
asynchronously and can greatly slow Newton. Every timing and rate in the
instrumented workflow uses this changed schedule. Do not report these results as
throughput.

The diagnostic partitions synchronized environment-step time into simulation
time and an **outside-simulation remainder**. That remainder contains required
action, actuator, state, manager, reset, wrapper, and synchronization work. It
is an arithmetic remainder for the instrumented schedule, not removable
framework overhead. Never subtract it to predict attainable throughput.

MPM and VBD diagnostics
-----------------------

Run ``scripts/benchmarks/benchmark_deformables.py`` on CUDA to compare Newton solver
changes on registered tasks. Each invocation runs one workload in a fresh process.

.. list-table::
   :header-rows: 1

   * - Case
     - Registered task
     - Points compared
   * - ``pour``
     - ``IsaacContrib-Franka-Pour-MDP2`` when registered, otherwise ``IsaacContrib-Franka-Pour``
     - MPM particles in the pouring task
   * - ``push``
     - ``IsaacContrib-UR10-Particle-Push``
     - MPM particles in the granular pile
   * - ``cloth``
     - ``Isaac-Lift-Cloth-Franka``
     - VBD cloth nodes
   * - ``soft``
     - ``Isaac-Lift-Soft-Franka``
     - Eight VBD soft beam corner nodes
   * - ``cable``
     - ``Isaac-Lift-Cable-Franka``
     - Cable segment origins coupled to the arm through MJWarp and VBD

From a source checkout, collect an eager reference and compare the default solver capture
settings. The soft beam needs the ``tetrahedralization`` extra. MDP2 Pour generates its starts at
startup. Manager-based Pour uses the task's published reset data. Keep the seed, world count,
timestep, warmup and measured step counts fixed.

.. code-block:: bash

   for workload in pour push cloth soft cable; do
       uv run --extra tetrahedralization python scripts/benchmarks/benchmark_deformables.py \
           "$workload" --num_envs 8 --output_path results/eager physics --eager
       uv run --extra tetrahedralization python scripts/benchmarks/benchmark_deformables.py \
           "$workload" --num_envs 8 --output_path results/captured physics \
           --reference "results/eager/$workload/positions.npz" --profile-cuda
   done

The physics run applies zero actions and writes ``physics.json`` and ``positions.npz`` under
``<output_path>/<case>/``. Synchronized simulation time is reported per control step and per
``SimulationContext.step()`` call. One call can include multiple physics steps. For MDP2 tasks
the diagnostic disables outer capture so the simulation calls remain visible.
Compare ``newton_capture_requested`` with ``newton_capture_enabled`` to detect an eager fallback
when a solver prevents step capture. Newton can still launch internal graphs, for example
for the MPM rheology solve. A ``--task`` override must preserve the case's scene asset name and type.

* Compare ``rms_error_m`` and ``max_error_m`` against the reference to check numerical agreement.
  These are endpoint distances between corresponding points after warmup and measurement.
  They include automatic episode resets. Repeat the same configuration to estimate run-to-run
  variation before attributing differences to a solver change. A reference simulation alone
  cannot establish experimental accuracy. Mismatched workloads and initial positions are
  rejected. Soft beam tetrahedralization can change the interior nodes across
  runs. The script follows the eight initial corners through deformation. Check
  ``points_per_env`` before comparing timings between meshes.
* With at least two worlds, the script also resets odd-numbered worlds and reports the maximum
  position drift in the others. Full resets and manager-based partial resets include observations.
  For MDP2 Pour the partial reset runs just the scene reset, task events and commits. It checks
  which episodes restarted and reads the untouched particles directly from Newton. When all
  reset stages support capture, ``partial_reset_ms`` measures median synchronized wall time and
  ``partial_reset_gpu_ms`` measures average CUDA event time per replay. Add ``--profile-cuda`` to
  collect ``reset_cuda`` for partial, empty and full masks on the same captured graph.
  Use ``--eager`` to run the same stages without capture.
* The Torch and Warp memory peaks cover process startup through reset. Read them separately
  because the allocators may share memory.
* ``--profile-cuda`` runs extra simulation calls outside the timing loop using PyTorch's CUDA
  profiler and the CUDA Python bindings. Run without another profiler attached. The report
  counts retained top-level graph nodes once. It averages executed kernels, graph launches, explicit host
  waits and device-to-host copies per call. Copies can block without a separate CUPTI
  synchronization record. Stream waits between GPU operations do not count as host waits.

Use ``training`` separately to measure RSL-RL throughput with the task's normal capture settings.
The command divides completed frames by recorded rollout collection and policy update time.
This excludes setup and logging or checkpoint work outside those timings. When at least two
iterations have timings, the console also reports the rate excluding the first iteration.
The standard RSL-RL bundle retains the arithmetic mean in ``runtime.total_fps.mean``.
To reproduce the console's overall rate from the bundle, multiply ``runtime.iterations_completed``
by ``runtime.steps_per_iteration`` and divide by ``runtime.total_wall_time_s``.

.. code-block:: bash

   uv run --extra rsl-rl --extra tetrahedralization python scripts/benchmarks/benchmark_deformables.py \
       soft --num_envs 64 --output_path results/learning training --max_iterations 20


Troubleshooting
---------------

Missing checkpoint
   Run training first, or pass a checkpoint created by the selected RL library
   for the same task and compatible agent configuration. Check the path and the
   ``--rl_library`` selection.

Incomplete play episodes
   Increase ``--num_steps``. Reward, episode length, and success aggregates
   require completed episodes and may otherwise be ``null``.

Invalid counts
   ``--num_steps`` and an explicitly supplied ``--max_iterations`` must be
   greater than zero. ``--warmup_steps`` must be non-negative.

Missing resource metrics
   Very short runs may finish before the periodic resource monitor samples
   enough data.

Incompatible renderer
   Check that the physics backend, renderer, camera task, sensor preset, and
   visualizer combination is supported. Use an identical common configuration
   for comparisons.

Mismatched measurement modes
   Compare ``host_return`` only with ``host_return`` and
   ``serialized_synchronized`` only with the same diagnostic mode. Also verify
   that the schema field names match.

Foreign GPU workloads
   Stop unrelated GPU jobs and background activity, then repeat the paired
   runs. Record execution order, power mode, and background-activity changes so
   thermal or contention effects are visible.
