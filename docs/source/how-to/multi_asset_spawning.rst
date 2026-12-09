:orphan:

Spawning Multiple Assets
========================

.. currentmodule:: isaaclab

Typical spawning configurations (introduced in the :ref:`tutorial-spawn-prims` tutorial) copy one asset across all
prim paths resolved from an expression. Multi-asset workflows cover two related composition needs:

1. A rigid object collection batches several rigid objects in every environment behind one data and command API.
2. A multi-asset spawner declares several variants for one scene asset binding, allowing environments to contain
   different geometry or robot variants.

This guide demonstrates both mechanisms and explains how their execution differs between PhysX and Newton.

The packaged ``multi-asset`` example provides the reference script, ``multi_asset.py``.

.. dropdown:: Code for multi_asset.py
   :icon: code

   .. literalinclude:: ../../../examples/multi_asset.py
      :language: python
      :linenos:

This script creates multiple environments containing:

* a rigid object collection containing a sphere, a cube, and a cylinder
* a rigid object selected from nine geometry and material variants by the clone plan
* an articulation selected from the ANYmal-C and ANYmal-D variants by the clone plan

.. image:: ../_static/demos/multi_asset.jpg
  :width: 100%
  :alt: result of multi_asset.py


Rigid object collections
------------------------

Use a rigid object collection when every environment contains the same set of independently moving rigid bodies and you
want to access them as one batch. The collection exposes data with an ``(env, object, ...)`` layout and accepts
``(env_ids, obj_ids)`` selections for commands. Compared with managing each object separately, the collection uses one
batched physics view.

.. literalinclude:: ../../../examples/multi_asset.py
   :language: python
   :start-at: object_collection: RigidObjectCollectionCfg = RigidObjectCollectionCfg(
   :end-before: # articulation
   :dedent: 4

The :class:`~assets.RigidObjectCollectionCfg` configuration owns a dictionary of :class:`~assets.RigidObjectCfg`
instances. Each dictionary key is the object's stable identifier within the collection.

The example resets all collection members through the same API used by both physics backends:

.. literalinclude:: ../../../examples/multi_asset.py
   :language: python
   :start-at: default_pose_w = rigid_object_collection.data.default_body_pose.torch.clone()
   :end-at: rigid_object_collection.write_body_com_velocity_to_sim_index(body_velocities=default_vel_w)
   :dedent: 12


Spawning variants for one scene asset
-------------------------------------

Use :class:`~sim.spawners.wrappers.MultiAssetSpawnerCfg` and :class:`~sim.spawners.wrappers.MultiUsdFileCfg` to declare
the available variants for one scene asset binding. :class:`~scene.InteractiveScene` includes these variants in its clone
plan and assigns one valid prototype combination to each environment.

For configuration-based assets, assign :class:`~sim.spawners.wrappers.MultiAssetSpawnerCfg` to the
:class:`~assets.RigidObjectCfg` spawn configuration:

.. literalinclude:: ../../../examples/multi_asset.py
   :language: python
   :start-at: object: RigidObjectCfg = RigidObjectCfg(
   :end-before: # object collection
   :dedent: 4

The ``assets_cfg`` list defines the prototypes available to the clone plan. Variant assignment is controlled by
:attr:`~cloner.CloneCfg.clone_strategy`; the default :func:`~cloner.sequential` strategy assigns combinations in
round-robin order. To sample combinations randomly instead, set the strategy before constructing the scene:

.. code-block:: python

   from isaaclab import cloner

   scene_cfg.clone_cfg.clone_strategy = cloner.random

For USD assets, assign :class:`~sim.spawners.wrappers.MultiUsdFileCfg` to the
:class:`~assets.ArticulationCfg` spawn configuration:

.. literalinclude:: ../../../examples/multi_asset.py
   :language: python
   :start-at: robot: ArticulationCfg = ArticulationCfg(
   :end-before: ##
   :dedent: 4

SimReady assets
~~~~~~~~~~~~~~~

`SimReady <https://docs.omniverse.nvidia.com/simready/latest/index.html>`__ assets are USD assets prepared for
simulation, with metadata such as their mass and the SimReady features they pass. The SimReady deployment of the
`USD Search API <https://github.com/NVIDIA-Omniverse/usd-search>`__ finds them by description, size, mass and
feature; its request fields are listed in its `API reference <https://search.simready.omniverse.nvidia.com/docs/>`__.

In Isaac Lab, :func:`~utils.assets.search_simready_usd_paths` runs such a search and returns the matching USD
paths. To spawn the found assets as variants of one scene asset, assign
:class:`~sim.spawners.wrappers.SimReadyUsdFileCfg`, a :class:`~sim.spawners.wrappers.MultiUsdFileCfg` whose USD
paths come from that search. The search result is cached in a JSON file, and each asset's rigid body is moved onto
the spawned prim so that all assets share one rigid-body layout.

The Kuka-Allegro lift environment uses it in its ``simready`` object preset:

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/lift/lift_env_cfg.py
   :language: python
   :start-at: simready = sim_utils.SimReadyUsdFileCfg(
   :end-before: default = shapes
   :dedent: 4

To train the Kuka-Allegro lift environment with SimReady assets, or play its published policy:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl --task Isaac-Lift-KukaAllegro presets=simready
   uv run isaaclab play --rl_library rsl_rl --task Isaac-Lift-KukaAllegro \
       --checkpoint pretrained presets=simready

Variant compatibility
~~~~~~~~~~~~~~~~~~~~~

All variants behind one batched asset interface must have a compatible structure. Articulation variants must have the
same links, joints, collision-body count, and names. Rigid object variants can differ in geometry and material while
retaining a compatible rigid-body layout. Model structurally different assets as separate scene bindings.

Clone planning and physics replication
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~scene.InteractiveScene` represents multi-asset variants as clone-plan prototypes and dispatches each
prototype only to its assigned environments. Physics assets use their declared clone contexts, including native
physics replication by default. Declare per-environment stage differences as
:attr:`~isaaclab.cloner.CloneCfg.clone_combinations` prototypes.

The example relies on physics replication. For Newton, it also narrows the standalone object and articulation to one
variant because their batched Newton views currently require a uniform body layout across worlds:

.. literalinclude:: ../../../examples/multi_asset.py
   :language: python
   :start-at: scene_cfg = MultiObjectSceneCfg(num_envs=args_cli.num_envs
   :end-at: scene_cfg.robot.spawn.usd_path = scene_cfg.robot.spawn.usd_path[0]
   :dedent: 8

For more detail on prototype assignment and replication, see :doc:`cloning`.

Reset-time selection
~~~~~~~~~~~~~~~~~~~~

A rigid object's multi-asset spawner defines the variants and their IDs in list order. Clone composition chooses
the initial variant for each world. A reset event can change it before writing the episode's pose and velocity:

.. code-block:: python

   part_cfg = RigidObjectCfg(
       prim_path="{ENV_REGEX_NS}/Part",
       spawn=sim_utils.MultiUsdFileCfg(usd_path=["small_part.usd", "large_part.usd"], static=False),
   )

Call ``scene["part"].write_mesh_variant_to_sim(variant_ids, env_ids)`` to select variants. A task with matching
fixed and movable objects selects the same ID on both. Newton owns the selected IDs, geometry, and mass properties.

Multi-asset spawning keeps its initial choice unless ``static=False`` is set. Reset-time selection uses Newton
body variants with XPBD or MJWarp with external contacts and sleeping disabled, and at least two alternatives. Every
alternative must contain one rigid body with the same fixed/free root-joint type and kinematic flags. Newton permits
different shape types and counts, but shapes sharing a row need compatible collision groups. Select before
randomizing contact materials because Newton restores the variant's materials. Initial world selections are applied
after solver construction so MuJoCo compiles a shared layout even when alternatives differ in shape type or count.
MJWarp with MuJoCo contacts rejects
body variants when the solver initializes. Other physics backends keep the initial choice.

With supported Newton physics, ``static=False`` authors every alternative under ``/World/IsaacLabPrototypes`` and
clones the chosen source into each world. The source parent is hidden after cloning. The default ``static=True``
authors each alternative at its first assigned world and uses the same source-to-destination clone pass.

Run the example
---------------

The physics backend and visualizer are selected independently. Run one of these commands from the repository root:

.. tab-set::

   .. tab-item:: Newton MJWarp with Kit

      .. code-block:: bash

         uv run --extra isaacsim isaaclab example multi-asset \
             --physics newton_mjwarp --visualizer kit --num_envs 2048

   .. tab-item:: Newton MJWarp with Newton

      .. code-block:: bash

         uv run isaaclab example multi-asset \
             --physics newton_mjwarp --visualizer newton_gl --num_envs 2048

The Newton commands exercise the :class:`~assets.RigidObjectCollectionCfg` and ``(env_ids, obj_ids)`` APIs. They do not
demonstrate per-environment object or articulation variants because of the uniform-layout restriction described above.
See the
:doc:`installation guide </source/isaaclab/installation>` before running
the kitless command.

To stop the simulation, you can close the window, or press ``Ctrl+C`` in the terminal.

Evaluating a policy on saved tabletop tasks
-------------------------------------------

``IsaacContrib-TableTop-PickPlace-Franka`` uses reset-time selection to give every world its own objects, table and
instruction on each reset. To evaluate a policy on a fixed set of tasks, save some of these resets first and assign
them to worlds afterwards.

``scripts/tools/generate_tabletop_tasks.py`` resets the environment until it has ``--num_tasks`` resets and saves
them. No policy runs and the simulation is not stepped:

.. code-block:: bash

   uv run python scripts/tools/generate_tabletop_tasks.py --num_tasks 16 --viz none

The default output is ``datasets/heterogeneous_tasks/tasks.json``, which Git ignores. The file holds one record per
task under ``"tasks"``: the task family, the instruction, the catalog label of each object slot, the table variant
and the start pose of each slot relative to the environment origin. A task's ID is its position in that list.
``--tasks`` restricts the families and ``--seed`` changes the sampled scenes.

``scripts/large_models/pi05_evaluate.py`` runs ``--trials`` trials of every saved task with the pi0.5
vision-language-action policy. It requires Linux with an NVIDIA GPU, and its first run downloads OpenPI and a
12.4 GB checkpoint:

.. code-block:: bash

   uv run --with msgpack python scripts/large_models/pi05_evaluate.py \
       --task_file datasets/heterogeneous_tasks/tasks.json \
       --num_envs 32 --trials 10 --output logs/pi05/tabletop --viz none

The trials of all tasks share one queue. Whenever a world finishes a trial, it takes the next one from the queue
and resets to that task's objects, table and start poses, so the number of worlds is independent of the number of
tasks. ``--output`` receives ``episodes.jsonl``, with one line per finished trial, and ``result.json``, whose
``task_results`` lists the trials, successes and success rate of each saved task. Without ``--task_file`` the script
samples a new scene for every trial and reports per task family only.

Your own evaluation loop can assign saved tasks in the same way on the unwrapped environment.
``env.tabletop.recorded_tasks(env_ids)`` returns
the last reset of the given worlds as records, and ``env.tabletop.set_task(env_ids, records)`` makes each world
replay its record on every following reset:

.. code-block:: python

   tasks = json.loads(Path("datasets/heterogeneous_tasks/tasks.json").read_text())["tasks"]
   env.tabletop.set_task([0, 1], [tasks[3], tasks[7]])
   env.reset()

A record names objects by their catalog labels, so a file is valid only for the catalog and table variants it was
generated with.
