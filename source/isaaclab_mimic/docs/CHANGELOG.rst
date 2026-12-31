Changelog
---------

.. towncrier release notes start

4.0.1 (2026-12-31)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Coordinated Mimic subtasks now share one demonstration and one pose transform, including any noise.
  Both arms execute the synchronized segment together even when an arm has to wait at its first waypoint.


4.0.0 (2026-12-23)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Place-Mug-Agibot-Left-Arm-IK-Rel-Mimic-v0`` for upright mug placement with
  relative differential IK on OVPhysX.
* Added ``Isaac-Place-Toy2Box-Agibot-Right-Arm-IK-Rel-Mimic-v0`` for placing a toy truck in a box with
  relative differential IK on OVPhysX.
* Added ``Isaac-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Rel-Mimic-v0`` and
  ``Isaac-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Abs-Mimic-v0`` for left-arm cube stacking with differential IK.
  Record and annotate with the relative task. Use the absolute task only for generation.

Changed
^^^^^^^

* Relative IK Mimic tasks now apply action scale, offset and clipping when annotating wrist poses.
  Regenerate annotations from raw actions for recordings made with non-unit scales or offsets.

Removed
^^^^^^^

* **Breaking:** Removed the RmpFlow Mimic tasks: ``Isaac-Stack-Cube-Galbot-Left-Arm-Gripper-RmpFlow-Rel-Mimic-v0``,
  ``Isaac-Stack-Cube-Galbot-Left-Arm-Gripper-RmpFlow-Abs-Mimic-v0``,
  ``Isaac-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow-Rel-Mimic-v0``,
  ``Isaac-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow-Abs-Mimic-v0``,
  ``Isaac-Place-Mug-Agibot-Left-Arm-RmpFlow-Rel-Mimic-v0`` and ``Isaac-Place-Toy2Box-Agibot-Right-Arm-RmpFlow-Rel-Mimic-v0``.
  Use the corresponding relative IK tasks for new recordings. Keep Isaac Lab 3.1 for RMPflow
  replay until you have converted and verified the actions. Changing the task ID alone is insufficient.


3.0.1 (2026-12-19)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed first-subtask start randomization ignoring the configured upper offset bound.
* Fixed Ctrl+C skipping cleanup in Mimic data generation, ``annotate_demos.py`` and ``consolidated_demo.py``.


3.0.0 (2026-12-18)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Galbot right-arm suction stacking with relative and absolute differential IK on Newton.
  Use ``IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-IK-Rel-Mimic`` or
  ``IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-IK-Abs-Mimic``.

Changed
^^^^^^^

* **Breaking:** Migrated steering-wheel generation and GR00T rollout to OVPhysX and OVRTX.
  Install with ``--extra ov``, select ``--device cuda:0`` and remove ``--kit_args`` and ``--sensor_camera_view``.
  Configure ``scene.robot_pov_cam`` instead of calling ``add_robot_pov_cam``. Regenerate SDG recordings
  without table states. Use ``lookahead_point`` for path projection instead of ``find_nearest`` or
  ``get_segment_by_distance``.
* Corrected drift during release and aligned oblique approaches with the destination table.


2.2.4 (2026-12-12)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :func:`~isaaclab_mimic.datagen.utils.setup_output_paths` raising ``FileNotFoundError`` for an output file
  name without a directory, such as ``--output_file dataset.hdf5``. The dataset file handler now creates the
  export directory, so the dataset is written to the current working directory.


2.2.3 (2026-12-11)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed data generation progress output writing terminal escape codes into logs and pipes. Progress reports now
  append plain text in both terminals and redirected output.
* Fixed nested randomizable parameters being omitted from the list returned by ``interactive_update_randomizable_params()``.


2.2.2 (2026-12-10)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved the Galbot right-arm suction Mimic environment configurations to ``galbot_suction_stack_rmp_rel_mimic_env_cfg`` and
  ``galbot_suction_stack_rmp_abs_mimic_env_cfg`` so the left-arm Mimic modules do not import :mod:`isaaclab_isaacsim`.


2.2.1 (2026-12-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed occupancy-map transforms and merges dropping, shifting, or stretching obstacles by using
  the declared grid resolution and covering cell areas instead of sampling images. Merges use a
  world-aligned grid so repeated unions at a fixed resolution preserve obstacle coverage. Rotations
  conservatively cover transformed cell bounds; unknown cells remain blocked for navigation.
  Intersections cover only shared bounds and return an empty map when disjoint, avoiding
  full-background work during randomized placement.
* Fixed ``HasPose.get_pose_2d`` reporting the z component of the rotation vector instead of the euler yaw when the
  entity also has roll or pitch, which skewed the heading used by navigation and the 2D transform used to place
  fixture occupancy maps.


2.2.0 (2026-12-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the G1 locomanipulation SDG robot camera to the default renderer and removed its Isaac RTX
  NuRec settings.

Fixed
^^^^^

* Fixed occupancy-map bounds and navigation queries accepting points outside the left or top edge by
  sharing integer cell conversion in ``OccupancyMap.world_to_pixel_indices``.
* Fixed asymmetric obstacle clearance and unwanted growth at zero buffer radius with a centered dilation kernel.
* Fixed nearest-path distances disagreeing with the returned endpoint and interpolation shortening segments.
  Path queries now share batched segment projection and cumulative lengths, including zero-length segments.


2.1.8 (2026-12-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Hydra-style ``key=value`` task overrides, such as ``physics=ovphysx``, to
  ``scripts/imitation_learning/isaaclab_mimic/generate_dataset.py``, as ``annotate_demos.py`` accepts them,
  so Mimic data generation can select the humanoid tasks' standalone physics backends.

Changed
^^^^^^^

* Changed the GR1T2 and G1 locomanipulation Mimic environments to prepare the ``ovphysx`` or
  ``newton_mjwarp`` backend selected through their base teleoperation tasks' physics selectors, as those
  tasks' environments do. The G1 locomanipulation SDG task (``Isaac-G1-SteeringWheel-Locomanipulation``)
  stays on Isaac Sim PhysX because its environment does not run that preparation.
* Changed ``scripts/imitation_learning/robomimic/train.py`` to train without launching a simulation runtime
  when Isaac Sim is not installed; training reads only the dataset. With Isaac Sim it still runs inside
  the headless runtime.

Fixed
^^^^^

* Allocated Mimic action batches on the environment device to avoid GPU-to-CPU-to-GPU copies.


2.1.7 (2026-10-29)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed ``isaaclab_mimic.ui.instruction_display``. Its only user, ``record_demos.py``, now ships its
  instruction display in :mod:`isaaclab_teleop.entrypoints`.


2.1.6 (2026-10-25)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed generated locomanipulation objects to use the scene's environment namespace.


2.1.5 (2026-10-23)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed cuRobo collision-world initialization for native environment copies that have no destination
  geometry in USD. Imported the selected world's authored sources using the clone plan and preserved
  destination names and environment placement without modifying the simulation stage.


2.1.4 (2026-10-14)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Separated locomanipulation SDG configuration from runtime imports and left URDF retrieval to the IK controller, allowing task configuration before simulation launch.


2.1.3 (2026-10-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a segmentation fault in :class:`~isaaclab_mimic.motion_planners.curobo.curobo_planner.CuroboPlanner`
  when initializing the static collision world on simulations running with ``--device cpu`` in scenes that
  contain non-triangular meshes, such as the sorting bin in the adaptive bin cube stacking task. cuRobo's
  quad-mesh triangulation launches its Warp kernel on Warp's default device while its arrays live on CUDA,
  so stage parsing now runs under ``wp.ScopedDevice`` pinned to cuRobo's CUDA device.


2.1.2 (2026-10-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed warnings in the locomanipulation SDG path utilities and the cuRobo planner helpers to use
  :mod:`logging` instead of ``print``.


2.1.1 (2026-10-02)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Excluded the robot subtree from cuRobo world obstacles even when custom world ignore substrings were configured.


2.1.0 (2026-10-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``env_cfg`` argument to :func:`~isaaclab_mimic.datagen.generation.setup_env_config` to configure the
  environment config passed to :func:`~isaaclab.app.launch_simulation` instead of parsing a new one.


2.0.11 (2026-09-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``--max_num_failures`` to the Mimic dataset generation script to bound unsuccessful generation attempts.
* Added ``class_type`` to the environment configs that use a custom environment class, naming that class.


2.0.10 (2026-09-27)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed cuRobo collision obstacle poses for robots away from the world origin.


2.0.9 (2026-09-20)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the locomanipulation SDG scene configurations to author rigid-body properties with
  :class:`~isaaclab.sim.schemas.UsdPhysicsRigidBodyCfg` instead of the deprecated
  :class:`~isaaclab_physx.sim.schemas.RigidBodyPropertiesCfg`. The authored USD attributes are
  unchanged.


2.0.8 (2026-09-12)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed locomanipulation SDG generation with NuRec backgrounds by enabling camera capture, applying Isaac RTX
  Gaussian renderer settings, syncing randomized fixture poses, and recording the projected scene state after
  placement. ``--high_res_video`` now records RGB observations at 512x320 instead of 960x540; update MP4
  conversion dimensions and model input shapes accordingly.


2.0.7 (2026-09-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Enabled contact reporting for the G1 locomanipulation SDG environment so its inherited hand
  contact sensors initialize correctly.


2.0.6 (2026-09-05)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the ``datagen_config.max_num_failures = 25`` assignment from the shipped Mimic environment
  configs. The field was never read when those lines were written, so honouring it now would newly
  cap every shipped task at 25 failed attempts and cut short any run asking for a large number of
  demos. Set the field explicitly to opt into a cap.

Fixed
^^^^^

* Fixed the Mimic generation loop never bounding a run by failure count. ``env_loop`` now stops when
  ``datagen_config.max_num_failures`` failed attempts have accumulated, alongside the existing stop
  on enough successes or attempts.


2.0.5 (2026-08-14)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed prim path expressions to spell a single path segment ``[^/]`` rather than ``.``, so each
  pattern selects what it selected before now that ``.`` matches ``/`` in
  :func:`~isaaclab.sim.utils.find_matching_prims`.


2.0.4 (2026-08-08)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`SceneAsset` leaking its cached frame view when the view is rebuilt,
  which left the view's backend state to be released on garbage collection.


2.0.3 (2026-08-07)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``ModuleNotFoundError: No module named 'ipywidgets'`` when running dataset generation
  from an environment without the ``mimic`` extra. ``isaaclab_mimic.datagen.utils`` imported
  ``ipywidgets`` and ``IPython`` at module scope even though only its interactive notebook
  helpers use them, so importing the module for its path helpers pulled in dependencies the
  generation path never needs.


2.0.2 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for environment-provided demonstration recorder configurations during Mimic generation.

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.

Fixed
^^^^^

* Fixed locomanipulation path planning to enable the MobilityGen extension before importing
  its Isaac Sim modules.
* Fixed ``SceneAsset`` pose queries in the locomanipulation SDG utilities to
  build their frame view on demand, since static scene assets no longer carry
  a runtime view in :class:`~isaaclab.scene.InteractiveScene`.


2.0.1 (2026-06-14)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the ``nvidia-srl-usd-to-urdf`` dependency now that Pink IK conversion uses Isaac Sim's URDF exporter.


2.0.0 (2026-06-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Renamed the registered Mimic/Skillgen environment IDs to use the ``IsaacContrib-``
  prefix instead of ``Isaac-`` and dropped the trailing ``-v0`` version suffix, matching the
  contributed task naming convention. Update ``gym.make`` / ``--task`` calls accordingly, for example
  ``Isaac-Stack-Cube-Bin-Franka-IK-Rel-Mimic-v0`` → ``IsaacContrib-Stack-Cube-Bin-Franka-IK-Rel-Mimic``.


1.3.1 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Declared ``isaaclab_teleop`` as a required extension of
  ``isaaclab_mimic`` in ``install.py``. ``./isaaclab.sh -i mimic``
  now installs ``isaaclab_teleop`` alongside ``isaaclab_mimic``.
* Updated imports to the new :mod:`isaaclab_tasks.core` / :mod:`isaaclab_tasks.contrib`
  task layout. No behavior change.


1.3.0 (2026-05-18)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved ``robomimic`` from an opt-in extra (``isaaclab_mimic[robomimic]``) to a
  required dependency of :mod:`isaaclab_mimic` on Linux (via a ``sys_platform``
  marker). ``robomimic`` is now installed automatically whenever
  ``isaaclab_mimic`` is installed on Linux; no extra selector is needed.


1.2.7 (2026-05-14)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :mod:`isaaclab_mimic.datagen` imports in packaged installs and avoided
  importing task configuration modules until data generation config setup.


1.2.6 (2026-05-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a temporary ``warp.torch`` compatibility shim at
  :mod:`isaaclab_mimic` import time so that cuRobo (NVlabs/curobo) keeps
  working with ``warp-lang>=1.13``, which dropped the ``warp.torch``
  submodule in favour of top-level ``warp.*`` (e.g.
  ``wp.torch.device_from_torch`` → ``wp.device_from_torch``). cuRobo's
  pinned commit and ``main`` still call ``wp.torch.*`` and raise
  ``AttributeError: module 'warp' has no attribute 'torch'`` at
  :meth:`MotionGenConfig.load_from_robot_config` time. The shim
  reconstructs ``warp.torch`` as a thin forwarding module and is a
  no-op once warp re-introduces the namespace or cuRobo migrates.
  Remove this shim once the cuRobo pin in ``docker/Dockerfile.curobo``
  is bumped to a commit that uses the top-level ``wp.*`` API directly.


1.2.5 (2026-04-14)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated mobility path utilities to import from ``isaacsim.replicator.experimental.mobility_gen``.


1.2.4 (2026-04-06)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Made performance enhancing changes to data generation pipeline (elimate large tensor usage, reduce asyncio overhead and blocking)
* Locked h5py dependency to last stable version 3.15.1 to prevent package import errors on Windows with version 3.16.0.

Added
^^^^^

* Added data generation test cases for all tasks (single and multi environment).


1.2.3 (2026-03-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Add nvidia-srl-usd-to-urdf dependency to isaaclab_mimic extension.


1.2.2 (2026-03-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Add h5py dependency to isaaclab_mimic extension.


1.2.1 (2026-02-25)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed cuRobo planner quaternion handling and Warp API compatibility for Isaac Lab 3.0.
* Fixed Rerun visualization in cuRobo plan visualizer.
* Added ``--visualizer kit`` to SkillGen documentation for all non-headless commands.


1.2.0 (2026-02-23)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Update data generator to support Isaac Lab 3.0.
* Use unique quaternion for GR1 pick place env Mimic actions.
* Discard failed Mimic demos by default for Franka stacking task.


1.1.0 (2026-01-30)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the quaternion ordering to match warp, PhysX, and Newton native XYZW quaternion ordering.


1.0.16 (2025-11-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Add body end effector to Mimic data generation to enable loco-manipulation data generation when a navigation p-controller is provided.


1.0.15 (2025-09-25)

Fixed
^^^^^

* Fixed a bug in the instruction UI logic that caused incorrect switching between XR and non-XR display modes. The instruction display now properly detects and updates the UI based on the teleoperation device (e.g., handtracking/XR vs. keyboard).


1.0.14 (2025-09-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added SkillGen integration for automated demonstration generation using cuRobo; enable via ``--use_skillgen`` in ``scripts/imitation_learning/isaaclab_mimic/generate_dataset.py``.
* Added cuRobo motion planner interface (:class:`CuroboPlanner`, :class:`CuroboPlannerCfg`)
* Added manual subtask start boundary annotation for SkillGen; enable via ``--annotate_subtask_start_signals`` in ``scripts/imitation_learning/isaaclab_mimic/annotate_demos.py``.
* Added Rerun integration for motion plan visualization and debugging; enable via ``visualize_plan = True`` in :class:`CuroboPlannerCfg`.


1.0.13 (2025-08-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`PickPlaceGR1T2WaistEnabledEnvCfg` and :class:`PickPlaceGR1T2WaistEnabledMimicEnvCfg` for GR1T2 robot manipulation tasks with waist joint control enabled.

1.0.12 (2025-07-31)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``from __future__ import annotations`` to utils.py to fix Sphinx
  doc warnings for IsaacLab Mimic docs.


1.0.11 (2025-07-17)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated test_selection_strategy.py and test_generate_dataset.py test cases to pytest format.
* Updated annotate_demos.py script to return the number of successful task completions as the exit code to support check in test_generate_dataset.py test case.


1.0.10 (2025-07-08)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated generate dataset script to cancel remaining async tasks before closing the simulation app.


1.0.9 (2025-05-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Stack-Cube-Franka-IK-Rel-Visuomotor-Cosmos-Mimic-v0`` environment for Cosmos vision stacking.


1.0.8 (2025-05-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`NutPourGR1T2MimicEnv` and :class:`ExhaustPipeGR1T2MimicEnv` for the GR1T2 nut pouring and exhaust pipe tasks.
* Updated instruction display to support all XR handtracking devices.


1.0.7 (2025-03-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved the GR1T2 robot task to a separate directory to prevent import of pinocchio when not needed. This allows use of IsaacLab Mimic in windows.


1.0.6 (2025-03-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`FrankaCubeStackIKAbsMimicEnv` and support for the GR1T2 robot task (:class:`PickPlaceGR1T2MimicEnv`).


1.0.5 (2025-03-10)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Refactored dataset generation code into leaner modules to prepare for Jupyter notebook.

Added
^^^^^

* Added ``Isaac-Stack-Cube-Franka-IK-Rel-Blueprint-Mimic-v0`` environment for blueprint vision stacking.


1.0.4 (2025-03-07)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated data generator to support environments with multiple end effectors.
* Updated data generator to support subtask constraints based on DexMimicGen.


1.0.3 (2025-03-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^^

* Added absolute pose mimic environment for Franka cube stacking task (:class:`FrankaCubeStackIKAbsMimicEnv`)


1.0.2 (2025-01-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed test_selection_strategy.py test case by starting omniverse app to import needed dependencies.


1.0.1 (2024-12-16)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed the custom :meth:`get_object_poses` function in the:class:`FrankaCubeStackIKRelMimicEnv`
  class to use the default implementation from the :class:`ManagerBasedRLMimicEnv` class.


1.0.0 (2024-12-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Add initial version of Isaac Lab Mimic
