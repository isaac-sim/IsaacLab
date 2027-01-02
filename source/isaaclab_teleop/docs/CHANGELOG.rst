Changelog
---------

.. towncrier release notes start

7.0.2 (2027-01-01)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``replay_demos --validate_states`` skipping cable, deformable, rigid object collection, and
  surface gripper states. Replay reports missing asset groups and continues checking the rest of the scene.
  A partial state recording now raises an error at the first action with missing data.
* Fixed live teleoperation, recording and replay closing other workers' simulations after failed environment creation.


7.0.1 (2026-12-31)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Live teleoperation checks built-in SE(3) controls against the task's actions before launch.
  Rigid Lift tasks now keep their configured goal resampling and no longer get an extra reset on success.


7.0.0 (2026-12-29)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* OVXR camera panels declare supported outputs through the shared renderer contract.
* OVXR declares its renderer before launch, including sessions without camera panels.
* **Breaking:** ``OvxrRendererCfg.active_cuda_gpus`` now stores an ordered tuple of indices. The CLI accepts the same CSV input.
* OVXR uses the shared OVRTX engine implementation while retaining its own scene and session lifetime.
  Rate-limited XR cameras use the common scene export and population path.


6.0.0 (2026-12-24)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed ``use_fabric`` from replay metadata. Readers should omit this field when comparing
  simulation settings.
* **Breaking:** Removed the ``kit_sources`` argument of ``reject_ovxr_runtime_conflicts`` and the Kit camera setup in the
  teleoperation entrypoints.
* **Breaking:** When preparing OVXR manually, pass the context explicitly with
  ``gym.make(task, cfg=cfg, sim=session.simulation_context)``. Prepare the session with the same ``cfg.sim``.
  OVXR no longer changes process-wide terminal mode.


5.0.0 (2026-12-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Renamed ``OvxrRenderer.update_camera`` to ``update_sensor_pose`` and removed its intrinsics argument.
  Pass calibration separately to ``update_sensor_intrinsics`` (formerly ``update_camera_intrinsics``)
  with ``ProxyArray`` wrappers for both the intrinsic matrices and physical projection parameters.

Fixed
^^^^^

* Fixed Ctrl+C skipping the replay summary and environment cleanup in ``replay_demos``.


4.0.1 (2026-12-18)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated teleoperation and replay to step and time visualization through ``SimulationContext.step_visualization()``.

Fixed
^^^^^

* Fixed ``replay_demos.py`` to use the task stored in the recording when ``--task`` is omitted and
  to register Mimic tasks when the optional package is installed.
* Replayed G1 steering-wheel recordings using the task ID stored in the dataset.


4.0.0 (2026-12-16)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``cameras`` argument to :func:`~isaaclab_teleop.remove_camera_configs` to process only the named cameras.

Changed
^^^^^^^

* **Breaking:** Consolidated camera submission into ``OvxrRenderer.render(*paths)``.
  Call ``render(path)`` for one camera and replace ``render_batch(paths)`` with ``render(*paths)`` for a collection.
* Added an explicit error for unsupported sensor configurations during OVXR camera panel registration.
* Updated OVXR camera panel registration to use ``SensorRenderSpec`` and its ``prim_paths`` field.
* Changed ``isaaclab teleop record --ovxr`` to keep the task's camera sensors and record their observations on a
  CUDA device, for example for VLA training. It removes the cameras that render with OVRTX, and logs a warning naming
  them, when the simulation runs on the CPU or the session renders on other GPUs than the simulation.
  ``--disable_external_cameras`` records without cameras.


3.0.3 (2026-12-15)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``isaaclab teleop record`` resetting the environment endlessly after a successful
  demonstration with ``--ovxr``. The success reset now only notifies the Isaac Capture device,
  as ``isaaclab teleop run`` does, instead of sending a reset through the control channel that
  returned as an operator reset.
* Restored keyboard and SpaceMouse startup control instructions for resolved device defaults,
  including viewer focus and reset/pause behavior, without window guidance in OVXR sessions.


3.0.2 (2026-12-12)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``record_demos`` raising ``FileNotFoundError`` for a ``--dataset_file`` name without a directory, such as
  ``--dataset_file dataset.hdf5``. The dataset file handler now creates the export directory, so the dataset is
  written to the current working directory.


3.0.1 (2026-12-11)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the ``--max_stage_load_wait_s`` option of ``teleop_replay_agent.py``. Only the removed Kit stage-load wait
  read it.
* Removed the Kit-only paths from the teleoperation scripts: the RTX/DLSS global settings that ``record_demos.py``,
  ``teleop_se3_agent.py`` and ``teleop_replay_agent.py`` applied under Kit, the Kit instruction window of
  ``record_demos.py`` (instructions are logged), and the Kit stage-load wait and frame-timing check of
  ``teleop_replay_agent.py``.
* Removed the Kit pre-shutdown cleanup and the Kit renderer GPU lookup from ``TeleopSessionLifecycle``. An MCAP replay
  retargets synchronously unless the task sets :attr:`~isaaclab_teleop.IsaacTeleopCfg.retargeting_execution`.
* Removed the Kit Fabric read of :attr:`~isaaclab_teleop.IsaacTeleopCfg.target_frame_prim_path` from
  :class:`~isaaclab_teleop.IsaacTeleopDevice`. A target frame needs an OVXR session, as it already did without
  Kit; a session without one now raises a :class:`ValueError` that says so.

Fixed
^^^^^

* Fixed OVXR renderer markers referencing a USD file being scaled by 100: the marker stage now authors metres instead
  of USD's centimeter fallback.


3.0.0 (2026-12-10)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Use Isaac Lab's OVStage USD population adapter for OVXR scene and camera panel
  updates with the pinned and 1.0 runtimes.

Removed
^^^^^^^

* Removed the deprecated Kit XR path: the ``--xr`` teleoperation mode, the ``use_kit_xr_bridge`` argument of
  :class:`~isaaclab_teleop.IsaacTeleopDevice` and :func:`~isaaclab_teleop.create_isaac_teleop_device`,
  ``XrCameraFeedSession``, ``XrAnchorSynchronizer`` and :mod:`isaaclab_teleop.deprecated.openxr`.
  Use ``--ovxr`` for headset teleoperation.
* Removed the ``enable_dlss_ray_reconstruction`` and ``dlss_exec_mode`` fields of
  :class:`~isaaclab_teleop.XrCameraFeedCfg`. Only the removed Kit camera-feed presenter applied them.
* Removed the ``placement``, ``world_position_m``, ``world_orientation_xyzw`` and ``use_scene_partition`` fields of
  :class:`~isaaclab_teleop.XrCameraFeedLayoutCfg`. OVXR shows camera feeds head-locked and never read them.
* Removed ``XrCfg.near_plane``, ``XrCfg.anchor_rotation_custom_func`` and ``XrAnchorRotationMode.CUSTOM``. Only Kit
  XR used them; OVXR rejected a ``CUSTOM`` anchor.

Fixed
^^^^^

* Fixed recording, replay, and live teleoperation overwriting the task's simulation device when ``--device`` is
  omitted. Teleoperation input devices now take the environment's device.
* Fixed XR visual exclusion of a mesh inside nested USD instances, which raised an error.


2.0.1 (2026-12-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed the ``--ovxr`` check that rejected tasks leaving ``sim.physics`` unset. Those tasks now run
  Newton, which OVXR supports.
* Changed the ``teleop`` extra to install the ``isaaccapture==1.7.135`` release.


2.0.0 (2026-12-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Register OVXR camera panels with ``create_render_data(spec, data_path=path)``.
  The caller supplies the absolute path, uses it for subsequent operations, and receives no return value.
* Changed isolated XR camera picture-in-picture (``XrCameraFeedLayoutCfg(use_scene_partition=True)``) to be
  unavailable, since it required the removed Isaac RTX camera renderer.


1.0.0 (2026-12-04)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed OVXR camera panel registration to return a stable capture data path.
  Pass it to pose updates and cleanup.


0.12.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added task hooks to :class:`~isaaclab_teleop.IsaacTeleopCfg`: ``require_initial_bimanual_hand_tracking``
  and the experimental ``action_conditioner`` and ``action_validator``. The live, replay and recording
  agents apply them before each step.
* Added the :attr:`~isaaclab_teleop.IsaacTeleopDevice.hand_tracking_presence` property, which
  reports left and right hand presence in the latest input frame.
* Added ``--require_hand_replay_data`` to the MCAP replay agent. It counts the capture's recorded hand
  frames, retargets synchronously, and ends a run after that many frames without stepping the held last
  action. The run is a success when the applied actions changed and a failure otherwise; its report
  carries ``recorded_hand_frames``. A capture without a two-hand frame is rejected.
* Added :class:`~isaaclab_teleop.OvLibrariesXrSession`, an OVXR application adapter and session
  bootstrap that borrow the simulation-owned OVRTX engine and OVStage, publish scene updates,
  and coordinate render-thread ownership and shutdown with Isaac Capture.
  A failed scene publication stops further publication, and a session whose renderer cannot be
  retired keeps its borrowed resources.
* Added :class:`~isaaclab_teleop.OvxrRendererCfg`, which selects the OVXR session's renderer, a
  :class:`~isaaclab.renderers.BaseRenderer` that publishes the simulation's scene to its own OVStage
  and OVRTX engine on CUDA and CPU simulation devices. It lends them to Isaac Capture's render worker,
  with a single-use render-thread ownership transfer, deferred Stage preparation, ordered scene
  publication (including dirty visual materials) and ordered cleanup. It renders no camera sensors;
  cameras keep their own renderers.
* Added :class:`~isaaclab_teleop.OvLibrariesXrCfg` in :mod:`isaaclab_teleop.ovxr_cfg`, which
  imports without the native OVXR packages.
* Added tracking and debug-visualization markers to the OVXR eye views; they do not need an ordinary
  visualizer.
* Added optional OVXR camera panels and a desktop mirror as application-configured
  Isaac Capture frame consumers using completed render products, with OVUI's default
  Vulkan backend for the mirror. :class:`~isaaclab_teleop.OvLibrariesXrCameraFeedCfg` selects a panel, and
  :class:`~isaaclab_teleop.OvLibrariesXrDesktopMirrorCfg` enables the mirror.
  Selected cameras render through the session's :class:`~isaaclab_teleop.OvxrRendererCfg` renderer,
  each with its own native update rate, and provide colour or depth outputs.
* Added ``--ovxr_desktop_mirror`` to enable the local window in OVXR live teleoperation, recording and
  MCAP replay.
  The mirror is disabled by default; XR and camera-panel rendering remain independent.
* Supported task-configured automatic layouts for head-locked panels
  in live teleoperation, recording and replay. OVXR shows camera feeds head-locked, using the size,
  gap and distance of the task's ``xr_camera_feed_layout``. Recording and replay accept the live
  ``--ovxr_camera_feed_fps`` and ``--ovxr_desktop_mirror_fps`` options.
* Added :attr:`~isaaclab_teleop.XrCfg.excluded_visual_meshes`, which hides matching visual meshes
  from the OVXR render without changing the source scene's visibility.
* Added the ``keep`` argument to :func:`~isaaclab_teleop.remove_camera_configs` to retain selected
  cameras while removing their observation terms.
* Added scene partitions to OVXR: tracking markers show in the eye views and the desktop mirror and stay out
  of sensor camera images and camera panels, while task geometry and lighting are shared between them.
* Added the ``retirement_complete`` property of :class:`~isaaclab_teleop.OvLibrariesXrSession` for
  host-thread environment teardown. The session also retires on the simulation's
  :attr:`~isaaclab.physics.PhysicsEvent.STOP` event before cameras, renderers and the OVStage close,
  and keeps its renderer and OVStage alive when retirement cannot be proved.
* Added :attr:`~isaaclab_teleop.OvxrRendererCfg.active_cuda_gpus` and the ``--ovrtx_active_cuda_gpus`` OVXR
  option of live teleoperation and recording to render the session on GPUs other than the physics GPU.
  Rigid transforms and deformable points from the simulation GPU are published through completed copies
  on the first rendering GPU. Malformed values are rejected when the configuration is created. OVRTX
  selects rendering GPUs once per process, so the OVXR renderer rejects a later session that requests a
  different selection, including after teardown or failed startup. Ordinary OVRTX cameras still render on
  the simulation device: a session that renders on other GPUs rejects one registered in the same
  simulation, but not one in another simulation of the same process.
* Added ``python -m isaaclab_teleop.tools.check_cuda_peer``, a preflight that checks the geometry publication
  copy between two GPUs before splitting physics and rendering across them.
* Added kitless OVXR teleoperation, HDF5 demonstration recording and MCAP replay with independently
  paced rendering, backend-derived anchors, and ordered shutdown. ``record_demos.py`` accepts the
  live agent's ``--ovxr`` and ``--ovxr_session_mode`` options. ``replay_demos.py`` replays HDF5
  demonstrations on a kitless backend selected with ``--physics``, also when Isaac Sim is installed, and
  the MCAP replay agent replays headless on a kitless backend without ``--ovxr``, reporting each run's
  outcome without render timing; it rejects a task that sets ``target_frame_prim_path`` in that mode,
  which needs ``--ovxr`` or Kit. A kitless MCAP replay consumes exactly one recorded frame per step, so
  it runs as fast as the simulator allows.
* Added a 20-minute bound on OVXR renderer startup in live teleoperation, recording and MCAP replay.
  It covers a first start, which compiles shaders, and attachment on a GPU shared with other rendering
  processes.
* Added ``--ovxr_step_hz`` to the live teleoperation agent and the demonstration recorder. It caps
  the host-control rate with ``--ovxr`` while XR rendering runs independently.
* Added ``--start_on_replay`` to the MCAP replay agent. It starts playback at startup and after
  each recorded RESET, for captures made without recorded START messages.
* Added external OVXR inputs to :class:`~isaaclab_teleop.IsaacTeleopDevice`, together with the
  ``target_frame_prim_path``, ``xr_render_anchor_path``, ``external_anchor_state``,
  ``required_openxr_extensions`` and ``session_cleanup_failed`` properties.
* Added the experimental ``prepare_environment`` task hook to :class:`~isaaclab_teleop.IsaacTeleopCfg`.
  The live, replay and recording launchers run it once before creating simulation resources.
* Added :meth:`~isaaclab_teleop.IsaacTeleopDevice.notify_reset`, which reports an environment reset
  to the input pipeline: retargeters reset on their next execution and actions computed before the
  reset are withheld, while operator control events are preserved.
* Added OVXR launch validation that rejects dynamic ``CUSTOM`` XR anchors, whose callback needs a
  previous head pose that OVXR does not supply. Kit keeps supporting them.
* Added terminal handling of retargeting failures in live OVXR sessions. The borrowed XR session keeps
  its attached input actions, so the failure ends the session instead of restarting input on it.
* Added start-up status lines to the OVXR application log: a progress line every 30 s while the renderer
  attaches the scene, and a ready line when it finishes. A first start compiles shaders for minutes
  without logging, which looked like a hang, and no client can connect until attachment ends.

Changed
^^^^^^^

* Changed ``run_teleoperation`` to own its cleanup: it no longer takes a ``cleanup`` stack, and
  requires the keyword-only ``use_isaac_teleop`` argument.
* Changed the live teleoperation agent and the demonstration recorder, also with Kit, to report
  environment resets to the input pipeline with :meth:`~isaaclab_teleop.IsaacTeleopDevice.notify_reset`:
  after an operator reset, and when environment 0 terminates or is truncated during a step. On such a
  step the live agent resets a keyboard, gamepad or SpaceMouse device instead.
* Changed MCAP replay, also with Kit, to end a run as a failure when a retargeting step fails. It
  restarted the input session before, which replayed the recording from its start.
* Changed the MCAP replay agent to rebuild the simulation with ``env.sim.reset()`` before a run and
  after a recorded RESET only for Isaac Sim PhysX. Newton and OvPhysX keep their simulation, also with
  Kit.
* Changed the MCAP replay agent to raise when the CloudXR runtime it launched fails to stop. It logged
  that failure before; no report is written now.
* Changed ``--ovxr_step_hz`` in the live teleoperation agent and the demonstration recorder to default to
  the environment step rate, ``1 / (sim.dt * decimation)``, instead of leaving active control unthrottled.
  Simulation time targets real time, so recorded demonstrations keep the operator's pace. Pass
  ``--ovxr_step_hz 0`` for the previous unthrottled behavior.
* Changed the ``teleop`` extra to install ``isaaccapture==1.7.118rc1``, and added the ``ovxr`` extra, which
  extends ``teleop`` with Capture's standalone OVXR runtime and desktop mirror. Overrode the older
  ``websockets`` bounds of Isaac Sim and Viser with ``websockets>=17.3``, which Capture's CloudXR
  extra requires.

Fixed
^^^^^

* Fixed replay ending at a recorded RESET; it now resets and waits for the next recorded START.
* Fixed teleoperation cleanup stopping at the first failure: a retargeting UI or XR anchor
  cleanup failure no longer skips the Isaac Capture session and CloudXR shutdown, and a failed
  device entry stops a runtime it already launched. The first failure is still reported.
* Fixed demonstration recording without a Kit window dropping its instructions; they are now logged.
* Fixed ``replay_demos.py --validate_states``, which raised a state shape mismatch on its first comparison
  because recorded episode states keep their batch dimension.
* Fixed ``isaaclab teleop run`` exiting with status 0 when the environment or the teleop device could not
  be created. The original exception now propagates after cleanup.


0.11.3 (2026-11-11)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :attr:`~isaaclab_teleop.XrCfg.near_plane` having no effect in XR sessions running
  under the ``ar`` or ``vr`` device profile (e.g. CloudXR): the profile-specific carb
  settings take precedence over the generic ``/persistent/xr/render/nearPlane`` and are
  now written as well (both in the XR anchor manager and the deprecated ``OpenXRDevice``).


0.11.2 (2026-10-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_teleop.entrypoints` with
  :func:`~isaaclab_teleop.entrypoints.run_teleop_se3_agent_cli`,
  :func:`~isaaclab_teleop.entrypoints.run_record_demos_cli`,
  :func:`~isaaclab_teleop.entrypoints.run_replay_demos_cli` and
  :func:`~isaaclab_teleop.entrypoints.run_teleop_replay_agent_cli`, plus
  :func:`~isaaclab_teleop.entrypoints.run_cli`, which dispatches ``isaaclab teleop``.
  ``teleop_se3_agent.py``, ``record_demos.py``, ``replay_demos.py`` and ``teleop_replay_agent.py`` now
  call them. They load tasks registered through the ``isaaclab.tasks`` entry point, so out-of-tree tasks
  work with the teleop scripts and ``isaaclab teleop``.

Changed
^^^^^^^

* Changed ``record_demos.py`` to no longer require :mod:`isaaclab_mimic`; Mimic task variants are still
  registered when it is installed.


0.11.1 (2026-10-28)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Pink IK failing to load URDF 1.2 files, which newer Isaac Sim URDF exporters write, with
  ``Invalid 'version' specified; only version 1.0 is currently supported``. The ``teleop`` extra now
  requires ``isaaccapture==1.7.68a1``, which moves its retargeter extras to ``pin>=4.1`` and lets
  Pinocchio resolve to 4.1 (``cmeel-urdfdom`` 6, ``cmeel-tinyxml2`` 11).


0.11.0 (2026-10-27)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_teleop.se2_keyboard_teleop_cfg`, :func:`~isaaclab_teleop.se3_keyboard_teleop_cfg`,
  :func:`~isaaclab_teleop.se2_gamepad_teleop_cfg`, :func:`~isaaclab_teleop.se3_gamepad_teleop_cfg`,
  :func:`~isaaclab_teleop.se2_spacemouse_teleop_cfg` and :func:`~isaaclab_teleop.se3_spacemouse_teleop_cfg`,
  which build an :class:`~isaaclab_teleop.IsaacTeleopCfg` for keyboard, gamepad or SpaceMouse
  SE(2)/SE(3) teleoperation. The keyboard is read in process from whichever visualizer window has
  focus (no ``input`` group, no keys from other apps). The gamepad is read from ``/dev/input/jsN``
  and the SpaceMouse from ``/dev/hidrawN`` (which needs a udev rule) by the Isaac Capture
  ``gamepad`` and ``spacemouse`` plugins, which their configs start with the session. Without
  ``--xr`` they run headset-free on the standalone CloudXR profile.
* Added :mod:`isaaclab_teleop.device_selection`, which translates an :mod:`isaaclab.devices`
  keyboard, gamepad or SpaceMouse config into the equivalent pipeline and resolves each script's
  ``--teleop_device`` request once. Keyboard, gamepad and SpaceMouse require Isaac Capture (the
  ``teleop`` extra); devices without a Capture pipeline, such as OpenXR hand tracking, keep their
  native implementation.

Changed
^^^^^^^

* Passed visualizer windows explicitly into Isaac Capture sessions and centralized script device
  selection and creation. Window input attachments roll back partial setup on failure.
* Consolidated keyboard, gamepad and SpaceMouse pipelines into one module and removed redundant action-copy nodes.
* Changed :class:`~isaaclab_teleop.IsaacTeleopDevice` to start, pause and reset teleoperation on the
  ``B`` / ``P`` / ``R`` keys typed into a visualizer window and on a SpaceMouse pipeline's right
  button, so scripts no longer bind them. While a pipeline reads the keyboard, the visualizers'
  keyboard camera movement is turned off.
* Changed the ``teleop`` extra to install ``isaaccapture~=1.7.44a1``, the Isaac Capture release
  with the keyboard, gamepad and SpaceMouse devices, in place of ``isaacteleop~=1.4.145``, on Linux
  x86_64 and aarch64.
  ``isaaccapture`` is ``isaacteleop`` renamed and still provides the ``isaacteleop`` import.
* Migrated consolidated Mimic, pick-and-place and the manual keyboard check to Isaac Capture.
  Device configs deprecated in Isaac Lab 3.2 translate before creation, preserving sensitivities,
  dead zones, gripper output, activation and output device. Replay and annotation use visualizer
  hotkeys without a session.
* Changed ``teleop_se3_agent.py`` and ``record_demos.py`` to no longer force Kit, so keyboard, gamepad
  and SpaceMouse teleoperation also run with kitless visualizers such as ``newton_rtx``. ``--xr`` and
  tasks that need Kit still start it.

Fixed
^^^^^

* Fixed :class:`~isaaclab_teleop.IsaacTeleopDevice` failing to start when Isaac Sim is installed but
  Kit is not running.


0.10.6 (2026-10-25)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed XR camera-feed visibility and task-declared target and anchor paths for custom clone
  namespaces. ``create_isaac_teleop_device`` now accepts ``env_prim_path`` to expand
  ``{ENV_REGEX_NS}`` without changing the supplied configuration.


0.10.5 (2026-10-23)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Bound teleop target frames and XR anchor references once during setup instead of rediscovering the
  Fabric stage and prim every update. Live pose updates and explicit target-matrix overrides were preserved.
* Rejected nonexistent teleop target-frame paths before starting the session instead of silently emitting
  poses in the world frame. Ensure ``target_frame_prim_path`` exists before entering the device context.


0.10.4 (2026-10-20)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Updated the XR workstation check to link to the ``main`` documentation after the default-branch rename.


0.10.3 (2026-10-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed Isaac Capture teleoperation sessions to set ``OXR_NO_PRINTING=true`` by default, which hides the
  OpenXR runtime's per-call error messages, such as the ``XR_ERROR_FEATURE_UNSUPPORTED`` lines logged while
  probing hand trackers at startup. To see these messages again, set ``OXR_NO_PRINTING=false`` before launching.


0.10.2 (2026-10-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``uv run --extra teleop`` failing to build ``isaacteleop==1.4.98rc1`` when an index that
  mirrors PyPI was searched before ``https://pypi.nvidia.com``. The ``teleop`` extra now requires
  ``isaacteleop~=1.4.145``, which installs from a prebuilt wheel on every index.


0.10.1 (2026-10-01)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed isolated XR camera PiP startup by acquiring the global scene-partition setting at bind,
  after renderer initialization and before creating panels. Camera configuration remained prepared
  before environment construction, while the global setting was restored to its bind-time value
  after the last bound session closed.


0.10.0 (2026-09-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added opt-in ``XrCameraFeedLayoutCfg.use_scene_partition`` to exclude shared SceneUI
  from robot cameras. Preparation disabled environment partitioning and all-partitions
  rendering before camera initialization, keeping the single environment shared while
  the XR camera and SceneUI used a dedicated PiP partition. Prior camera, renderer, and
  session-layer settings were restored after the final owner closed, including failures
  during environment construction.

Fixed
^^^^^

* Fixed head-locked XR camera panels to follow the complete display pose.
* Hid panels during tracking loss or partition conflicts and restored them after recovery.
* Fixed first-panel startup to establish the SceneUI partition before waiting for panel visibility.
* Refreshed partition inheritance when SceneUI children appeared, preventing recursive camera feeds after startup
  or stage replacement without rewriting the partition every frame.
* Preserved positional construction of ``XrCameraFeedLayoutCfg``.
* Preserved requested PiP denoising settings without importing Isaac Sim during configuration preparation.


0.9.0 (2026-09-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``ISAACLAB_CXR_ACCEPT_EULA=1`` environment variable, which accepts the NVIDIA
  CloudXR license up front wherever Isaac Lab launches the CloudXR runtime -- both the teleop
  session lifecycle and the process-scoped launcher in ``teleop_replay_agent.py``, which share
  one :func:`~isaaclab_teleop.cloudxr_eula_accepted` helper. The license is separate from the
  Omniverse one and was otherwise only ever prompted for on stdin, so headless, container and
  CI runs aborted with
  ``RuntimeError: CloudXR EULA was not accepted; cannot start the runtime``.


0.8.4 (2026-09-05)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed demonstration recording for tasks whose rewards reference the ``success``
  termination term.


0.8.3 (2026-09-03)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``from isaaclab_teleop import IsaacTeleopDevice`` raising ``ModuleNotFoundError: No module named 'carb'``
  on hosts without Isaac Sim installed. :mod:`~isaaclab_teleop.xr_anchor_manager` now imports ``carb`` with the
  same optional fallback it already used for ``omni.kit.xr.core``, so headless sessions that never start an XR
  runtime can import the device. The XR render and anchor settings are skipped when Kit is absent; behavior with
  Kit present is unchanged.


0.8.2 (2026-09-01)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the XR headset receiving noise instead of the rendered scene on multi-GPU hosts.
  The auto-launched CloudXR runtime selected its own device, and because Vulkan's physical
  device enumeration is unrelated to the CUDA ordering Isaac Lab picks the simulation and
  renderer devices with, the compositor could end up on a different GPU than the one holding
  the rendered swapchain. The runtime is now pinned to the renderer's CUDA device via
  ``NV_CXR_GPU_INDEX_CUDA``; an index already set in the environment or in the
  ``--cloudxr_env`` profile is left untouched.


0.8.1 (2026-08-28)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the ``isaaclab teleop run``, ``record``, and ``replay`` workflows rejecting Hydra-style
  task selectors such as ``physics=isaacsim_physx presets=diffik``. The workflows now resolve task
  configurations through the shared preset-aware path and expose the selector syntax in ``--help``.


0.8.0 (2026-08-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added XR camera feedback to ``teleop_se3_agent.py`` and ``record_demos.py``, with task-configured
  existing-camera selection, declarative layouts, and viewer-start, head-locked, or explicit-world
  placement.
* Added a PiP-owned CUDA Replicator source with staged camera-buffer fallback so camera feedback works
  with CPU physics without changing the core camera output device.
* Added optional feed-local DLSS Ray Reconstruction and execution-mode settings, applied by the
  PiP adapter without extending the core camera or renderer configuration APIs.
* Added lazy Kit Scene UI loading so kitless teleoperation warns and continues without PiP.
* Added :class:`~isaaclab_teleop.XrCameraFeedSession` as the supported camera-feedback lifecycle
  API for teleoperation entry points.

Changed
^^^^^^^

* Changed ``--disable_external_cameras`` into the master camera-rendering and PiP gate for
  ``teleop_se3_agent.py`` and ``record_demos.py``. To keep task cameras enabled without PiP, leave
  this flag unset and configure ``xr_camera_feeds`` as an empty list or with every feed disabled.

Fixed
^^^^^

* Fixed camera feedback so it refreshes immediately after environment resets.
* Fixed pre-6.1 PiP compatibility by falling back to classic DLSS when a selected feed requests
  Ray Reconstruction on a runtime without responsive denoising.


0.7.1 (2026-08-07)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a spurious warning during ``./isaaclab.sh -i teleop`` by removing the
  ``[tool.isaaclab] pip_upgrade_dependencies`` entry for ``isaacteleop``. The dependency is
  declared by the root ``teleop`` extra rather than by this package, so the targeted upgrade
  could never resolve it from the installed package metadata.


0.7.0 (2026-07-31)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_teleop.check_system_requirements`, which measures the workstation against
  the recommended teleoperation spec (CPU single-thread throughput, frequency governor, GPU memory
  and architecture, driver, and system memory) and reports any unmet requirement. The check runs
  automatically when a teleop session starts, is advisory only, and never blocks a session.

* Added :meth:`~isaaclab_teleop.IsaacTeleopDevice.send_client_message` for sending JSON messages
  from Isaac Lab to the connected XR client over the teleop control channel. Workstation warnings
  use it to surface in the headset, where the operator can see them.


0.6.0 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added optional tracking debug visualization for IsaacTeleop sessions. Red sphere markers
  are rendered at each OpenXR hand joint and RGB axis markers at the controller aim poses
  when the ``enable_debug_visualization`` argument of
  :func:`~isaaclab_teleop.create_isaac_teleop_device` is set (exposed as the
  ``--enable_debug_visualization`` CLI flag on the teleoperation scripts).
* Added controller haptic feedback to the IsaacTeleop stack. A new
  :class:`~isaaclab_teleop.HapticFeedbackReceiver` protocol, ``HapticFeedbackCfg``, and
  ``HapticFeedbackDriver`` let an environment vibrate the XR motion controller from a
  sim-side contact force (e.g. a gripper pressing on an object). When
  :meth:`~isaaclab_teleop.create_isaac_teleop_device` receives a ``haptic_cfg``, the device
  builds an ``isaacteleop`` ``HapticSink`` (fed by ``TactileVectorToControllerPulse``) and
  renders per-hand forces pushed via
  :meth:`~isaaclab_teleop.IsaacTeleopDevice.send_haptic`.
* Added haptic glove feedback and generalized the haptic-feedback seam to be device-agnostic.
  :class:`~isaaclab_teleop.HapticFeedbackReceiver` now carries a per-hand vector payload, and
  ``HapticFeedbackCfg`` is a base with :class:`~isaaclab_teleop.ControllerHapticFeedbackCfg`
  (controller vibration) and :class:`~isaaclab_teleop.GloveHapticFeedbackCfg` (per-finger glove
  power) backends. The device selects the backend via
  :meth:`~isaaclab_teleop.HapticFeedbackCfg.build_sink`, and the signal source is pluggable
  (``contact_force_magnitude`` and ``per_finger_object_grip``).
* Added a standalone (non-Kit-XR) session mode to
  :class:`~isaaclab_teleop.IsaacTeleopDevice`, selected via the new
  ``use_kit_xr_bridge`` argument on
  :func:`~isaaclab_teleop.create_isaac_teleop_device`. When ``False`` the
  device bypasses the ``isaacsim.kit.xr.teleop.bridge`` extension and lets
  ``isaacteleop`` own its own OpenXR session through the CloudXR runtime, so
  teleop input/output works headless without Kit XR rendering. The
  ``record_demos.py`` and ``teleop_se3_agent.py`` teleop scripts wire this to
  the ``--xr`` flag: omitting ``--xr`` now runs IsaacTeleop for I/O only, while
  passing ``--xr`` keeps the full Kit XR rendering path unchanged.
* Added :meth:`~isaaclab_teleop.IsaacTeleopDevice.request_start` and
  :meth:`~isaaclab_teleop.IsaacTeleopDevice.request_stop` (backed by a new
  ``inject_command`` on the teleop message processor) to drive the teleop state
  machine to RUNNING / PAUSED without an XR client. Without ``--xr`` the
  ``record_demos.py`` and ``teleop_se3_agent.py`` scripts call ``request_start``
  at startup so a headless session begins with no headset UI, and (when a Kit
  window is present) bind ``B`` / ``P`` / ``R`` to start-resume / pause / reset.
* Added :data:`~isaaclab_teleop.CLOUDXR_STANDALONE_ENV`, a ``cloudxr-standalone.env``
  CloudXR profile that emulates a Quest 3 device so a clientless runtime advertises
  an OpenXR system (working around ``XR_ERROR_FORM_FACTOR_UNAVAILABLE``). The teleop
  scripts default ``--cloudxr_env`` to this profile when ``--xr`` is omitted (and to
  ``cloudxrjs`` when it is passed); the new ``standalone`` shorthand selects it
  explicitly.

Changed
^^^^^^^

* **Breaking:** ``HapticFeedbackCfg`` is now an abstract base; use
  :class:`~isaaclab_teleop.ControllerHapticFeedbackCfg` for controller vibration. The
  :meth:`~isaaclab_teleop.IsaacTeleopDevice.send_haptic` payload changed from a scalar force to a
  per-hand vector.

* Bumped the Isaac Teleop pin to ``isaacteleop~=1.4.0`` (``teleop`` extra), which delivers the
  per-endpoint haptic-glove fix so left- and right-hand glove feedback are driven independently.

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.

Fixed
^^^^^

* Fixed teleop session restart churn when the retargeting pipeline raises during a step
  (e.g. on degenerate tracking data): the failure is now diagnosed against the actual Kit
  XR session state instead of always being reported as an external XR teardown, and session
  re-creation is rate-limited to once per second. External Stop-AR/Start-AR recovery latency
  is unchanged.
* Fixed the deprecated Manus/Vive integration importing a removed Isaac Sim extension helper.


0.5.3 (2026-06-11)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_teleop.IsaacTeleopCfg` requiring the optional ``isaacteleop``
  package at import and construction time. Environments that reference it (e.g. the GR1T2
  and Unitree G1 pick-place and locomanipulation tasks) failed to parse with
  ``No module named 'isaacteleop'`` on systems where ``isaacteleop`` is not installed
  (e.g. DGX Spark). The ``isaacteleop`` import is now deferred, and
  :attr:`~isaaclab_teleop.IsaacTeleopCfg.retargeting_execution` defaults to ``None`` and is
  resolved to IsaacTeleop's pipelined, deadline-paced default when a teleop session starts.


0.5.2 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``teleop_replay_agent.py``'s ``cpu_frame_time_ms`` and ``fps``
  percentiles, which previously projected per-``env.step`` CPU samples
  onto per-render units by dividing by ``decimation / render_interval``.
  Because each ``env.step`` folds multiple physics substeps and rendered
  frames into a single measurement, those sums are CLT-smoothed and
  underreport per-frame hitches the headset wearer / spectator actually
  sees. The agent now wraps
  :meth:`~isaaclab.sim.SimulationContext.render` and records the
  wall-clock interval between successive calls produced from inside
  ``env.step`` during the active window; that per-rendered-frame series
  is the new source for ``cpu_frame_time_ms`` and ``fps``. The run
  dict's ``active_iterations`` field is backed by a dedicated counter.
  Each interval is the wall-clock delta between successive
  ``env.sim.render`` calls, so at least two calls are required per
  run; runs that stepped the env but produced 0 or 1 renders during
  the active window raise ``RuntimeError`` from
  ``_run_single_replay`` (the agent aborts the batch without writing
  a stdout summary or JSON report, so "no JSON output" is an
  unambiguous measurement-failure signal for CI).
* Fixed the shipped CloudXR ``.env`` profiles to disable pose wait by default,
  preventing CloudXR frame pacing from throttling teleoperation sessions after
  frame-time spikes.


0.5.1 (2026-05-22)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an ``env_cfg`` block to ``teleop_replay_agent.py``'s stats output
  capturing the performance- and frame-timing-relevant env config inputs
  (``sim.dt``, ``sim.render_interval``, ``decimation``, ``episode_length_s``,
  ``scene.num_envs``, ``sim.device``, ``sim.use_fabric``,
  ``sim.render.antialiasing_mode``) along with precomputed ``policy_dt_s``,
  ``render_dt_s``, ``renders_per_step``, ``target_policy_hz``, and
  ``target_render_hz`` rates. The same fields are echoed in a compact
  ``Env timing:`` line in the stdout summary so the measured
  ``cpu_frame_time_ms`` / ``fps`` numbers are self-interpreting across
  machines and configs without cross-referencing the env definition.

Changed
^^^^^^^

* Changed ``teleop_replay_agent.py``'s ``cpu_frame_time_ms`` and ``fps``
  blocks (both per-run and aggregate) to report on a **per-render** basis
  rather than per-``env.step``: each captured ``env.step`` CPU sample is
  divided by ``decimation / render_interval`` (the number of Kit renders
  per ``env.step``) before stats are computed. ``cpu_frame_time_ms.mean``
  now reads as the wall time between rendered frames and ``fps.mean``
  reads as the render rate -- the same number Kit's HUD shows, which is
  what the headset wearer / spectator actually perceives during real-time
  teleop. Field shapes and ``schema_version`` are unchanged. Falls back
  to the raw per-``env.step`` units when ``decimation`` or
  ``render_interval`` are unavailable from the env config.


0.5.0 (2026-05-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added MCAP record/replay support to :class:`~isaaclab_teleop.IsaacTeleopDevice` via new
  ``mcap_record_path`` and ``mcap_replay_path`` parameters on
  :func:`~isaaclab_teleop.create_isaac_teleop_device` (mutually exclusive). ``mcap_replay_path``
  switches the underlying :class:`isacteleop.teleop_session_manager.TeleopSession` into
  :class:`SessionMode.REPLAY` and feeds the recorded tracker stream through the configured
  retargeting pipeline; ``mcap_record_path`` is a debug-grade knob that writes the live session
  to a single continuous MCAP file for pairing with the replay agent in CI. It is **not** a
  data-generation format -- the produced MCAP has no per-episode segmentation, no world-frame
  anchor state, no env reset state, and no public Python decoder.
* Added a ``--mcap_record_path`` (debug-only) flag to ``scripts/tools/record_demos.py`` that
  forwards into :func:`~isaaclab_teleop.create_isaac_teleop_device` when the IsaacTeleop stack
  is in use.
* Added ``scripts/environments/teleoperation/teleop_replay_agent.py``, a non-interactive entry
  point used by CI to replay captured Isaac Teleop sessions against an Isaac Lab environment.
  The agent gates env stepping on :func:`~isaaclab_teleop.poll_control_events` so the recorded
  START / STOP / RESET boundaries reproduce the original recording's pacing, and asks Kit to
  ``post_quit`` on the first STOP-edge after teleop has been active so the host process exits
  deterministically.

Changed
^^^^^^^

* **Breaking:** Removed the ``isaaclab_teleop.automation`` subpackage, including
  ``XcrReplayConfig`` and ``start_xcr_replay``. The XCR backend was a transitional Kit-level
  OpenXR capture/replay path that pre-dated Isaac Teleop's native MCAP record/replay. Replays
  now go through ``teleop_replay_agent.py`` against an MCAP capture produced by Isaac Teleop.
* **Breaking:** Removed the lazy legacy ``teleop_devices`` (``handtracking`` / ``manusvive``)
  accessor on
  :class:`~isaaclab_tasks.manager_based.manipulation.pick_place.pickplace_gr1t2_env_cfg.PickPlaceGR1T2EnvCfg`.
  All in-tree scripts (``teleop_se3_agent.py``, ``record_demos.py``, ``teleop_replay_agent.py``)
  prefer ``env_cfg.isaac_teleop``; consumers that built the legacy
  :class:`~isaaclab.devices.openxr.OpenXRDevice` directly from the env config should construct
  it themselves or migrate to :class:`~isaaclab_teleop.IsaacTeleopDevice`.


0.4.0 (2026-05-16)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``scripts/environments/teleoperation/teleop_replay_agent.py``, a
  non-interactive entry point used by CI to replay captured teleop sessions
  against an Isaac Lab environment, plus a small internal
  ``isaaclab_teleop.automation`` subpackage backing it. Replaces the runtime
  patch the ``teleop-cicd`` pipeline previously applied to
  ``teleop_se3_agent.py``.
* Expanded the **Optimize XR Performance** documentation with guidance for
  lower-spec GPUs and complex scenes: a walkthrough for switching the
  Isaac Lab viewport to the RTX - Minimal renderer (including the
  ``DistantLight``-only lighting limitation), notes on the
  ``sim.dt`` / ``sim.render_interval`` trade-off, a description of the
  XR **Resolution Multiplier** slider for trading image sharpness for GPU
  headroom, guidance on ``RetargetingExecutionConfig`` (sync vs pipelined
  modes and ``DeadlinePacingConfig.safety_margin_s``), and a CloudXR
  frame-pacing diagnostic note. See :ref:`isaac-teleop-performance`.

Changed
^^^^^^^

* Added :paramref:`~isaaclab_teleop.automation.XcrReplayConfig.max_replay_duration_s`
  (default: ``3600``) so the completion-poll loop in
  :func:`~isaaclab_teleop.automation.start_xcr_replay` is bounded. If
  Kit's :mod:`xcr_player` ever fails to clear its private playback
  subscription, the coroutine now returns instead of spinning forever.
* Stored the :class:`omni.kit.xr.core.recorder._xr_xcr.XCRReplayAPI`
  instance in a local variable inside
  :func:`~isaaclab_teleop.automation.start_xcr_replay` so it stays alive
  for the lifetime of the replay coroutine.

Fixed
^^^^^

* Fixed ``teleop_replay_agent.py`` driving the robot toward the world origin
  for the duration of ``--replay_start_delay_s``. The legacy
  :class:`~isaaclab.devices.openxr.OpenXRDevice` returns a default zero pose
  while the OpenXR runtime is silent, so calling ``env.step()`` during the
  start-delay window fed the Pink IK garbage targets and corrupted the robot
  pose long before real hand-tracking data flowed. The agent now registers
  ``"START"`` / ``"STOP"`` callbacks on the device -- the same path
  ``record_demos.py`` uses -- and only steps the env once the XCR replay
  dispatches the recorded ``"start"`` message through Kit's OpenXR message
  bus.
* Fixed ``teleop_replay_agent.py`` hanging the CI process when the XCR
  replay driver coroutine raised before reaching ``post_quit``. The
  previously discarded :class:`asyncio.Future` is now retained and a done
  callback logs the failure with traceback and asks Kit to quit so the
  host process exits cleanly.
* Fixed ``teleop_replay_agent.py`` leaking the USD stage when device
  construction or environment setup raised. ``env.close()`` now runs from a
  ``try/finally`` block so cleanup happens on every exit path.
* Fixed ``teleop_replay_agent.py`` producing a frozen-arms / hands-only
  symptom during replay. Kit's ``teleop_command`` message bus drains
  queued events as a batch when the AR profile is enabled, so the
  recorded user's STOP gesture would fire within milliseconds of START
  and gate ``env.step()`` off again before Pink IK had time to converge.
  The replay agent now subscribes only to ``"START"``: replay is one-shot
  and the only valid termination is the driver's ``post_quit``.
* Aligned ``teleop_replay_agent.py``'s pre-loop reset sequence with
  ``record_demos.py`` -- ``env.sim.reset()`` then ``env.reset()`` then
  ``teleop_interface.reset()`` -- so the hard physics reinit re-binds the
  articulation tensor views that
  :meth:`~isaaclab.controllers.pink_ik.PinkIKController.compute` reads
  from each step.
* Cleared :attr:`~isaaclab_tasks.manager_based.manipulation.pick_place.pickplace_gr1t2_env_cfg.TerminationsCfg.success`
  in the replay env config so a successful replay does not snap the robot
  back to its initial pose mid-loop.


0.3.11 (2026-05-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_teleop.IsaacTeleopCfg.retargeting_execution` for
  configuring IsaacTeleop retargeting execution mode from Isaac Lab.

Changed
^^^^^^^

* Changed :class:`~isaaclab_teleop.IsaacTeleopCfg` to enable IsaacTeleop
  deadline-paced pipelined retargeting by default. This returns the latest
  completed retargeting output while the current frame is submitted, using
  ``DeadlinePacingConfig(safety_margin_s=0.025)`` to sample close to the next
  simulation consumption point and stagger IsaacTeleop's Python work behind
  Isaac Lab's step Python. Set
  ``retargeting_execution=RetargetingExecutionConfig(mode="sync")`` to restore
  exact current-frame retargeting.

Fixed
^^^^^

* Fixed installation to upgrade to the latest compatible ``isaacteleop``
  package when installing ``isaaclab_teleop``.


0.3.10 (2026-05-08)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``--teleop_device`` default to ``None`` in ``teleop_se3_agent.py``
  and ``record_demos.py``. When omitted, the IsaacTeleop pipeline is used if
  the env configures ``isaac_teleop``; otherwise keyboard is used as fallback.
  When explicitly provided, the scripts use the legacy ``teleop_devices`` path
  and error out if no matching entry exists.
* Removed automatic ``--xr`` detection from ``--teleop_device`` containing
  ``"handtracking"``. Users who need XR with the legacy path should pass
  ``--xr`` explicitly.


0.3.9 (2026-04-29)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed installation failure on Windows by adding ``platform_system == 'Linux'``
  marker to the ``isaacteleop`` dependency, which is only available on Linux.


0.3.8 (2026-04-24)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Switched :class:`~isaaclab_teleop.xr_anchor_utils.XrAnchorSynchronizer` to import
  ``get_current_stage`` from :mod:`isaaclab.sim.utils.stage` instead of
  ``isaacsim.core.experimental.utils.stage``, aligning with the Isaac Lab API.


0.3.7 (2026-04-22)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated XR anchor prim creation to use :func:`isaaclab.sim.utils.prims.create_prim`
  instead of ``isaacsim.core.experimental.prims.XformPrim``.


0.3.6 (2026-04-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_teleop.IsaacTeleopCfg.control_channel_uuid` for
  receiving teleop control commands (start/stop/reset) from the headset via
  an OpenXR message channel.  The channel is managed by TeleopCore's native
  ``teleop_control_pipeline`` mechanism.

* Added :class:`~isaaclab_teleop.teleop_message_processor.TeleopMessageProcessor`
  retargeter that converts raw message-channel payloads into boolean control
  signals for :class:`~isaacteleop.teleop_session_manager.DefaultTeleopStateManager`.

* Added :func:`~isaaclab_teleop.poll_control_events` helper,
  :class:`~isaaclab_teleop.ControlEvents` dataclass, and
  :class:`~isaaclab_teleop.SupportsControlEvents` protocol for polling
  start/stop/reset signals from any teleop device in a single call.

* Added :attr:`~isaaclab_teleop.IsaacTeleopDevice.last_control_events`
  property exposing the most recent control events from the message channel.
  Control events are automatically bridged to legacy
  :meth:`~isaaclab_teleop.IsaacTeleopDevice.add_callback` callbacks.

Changed
^^^^^^^

* :meth:`~isaaclab_teleop.IsaacTeleopDevice.reset` now injects a
  ``reset`` :class:`ExecutionEvents` into TeleopCore's ``ComputeContext``
  on the next pipeline step, resetting retargeter cross-step state.
  Previously only the XR anchor was reset.

Fixed
^^^^^

* Fixed ``record_demos.py`` not resetting the teleop device when a
  success condition triggers an environment reset.  Retargeters now
  reinitialize their state on success-triggered resets.

* Fixed shutdown hang caused by Kit's pre-shutdown callback calling
  ``stop()`` while the simulation loop was still running.  The callback
  now uses the same graceful teardown path as the XR-disabled handler.

0.3.5 (2026-04-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``cloudxr_env_file`` and ``auto_launch_cloudxr`` parameters to
  :func:`~isaaclab_teleop.create_isaac_teleop_device`,
  :class:`~isaaclab_teleop.IsaacTeleopDevice`, and
  :class:`~isaaclab_teleop.session_lifecycle.TeleopSessionLifecycle` for
  auto-launching the CloudXR runtime and WSS proxy during session startup.
  When a ``.env`` file path is provided via ``--cloudxr_env``, users no
  longer need to run ``python -m isaacteleop.cloudxr`` in a separate
  terminal.
* Added device-specific CloudXR ``.env`` profiles:
  :data:`~isaaclab_teleop.CLOUDXR_JS_ENV` (Quest/Pico, ``auto-webrtc``) and
  :data:`~isaaclab_teleop.CLOUDXR_AVP_ENV` (Apple Vision Pro, ``auto-native``).
* Added ``dex-retargeting==0.5.0`` as a required dependency on Linux x86_64.

Changed
^^^^^^^

* Made ``isaacteleop[retargeters,ui,cloudxr]~=1.2.0`` a required dependency of
  ``isaaclab_teleop`` (previously an optional extra via
  ``isaaclab_teleop[teleop]``).


0.3.4 (2026-03-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_teleop.IsaacTeleopCfg.target_frame_prim_path` for
  config-driven frame rebasing.  When set to a USD prim path, the device
  automatically reads the prim's world transform each frame and uses its
  inverse as the ``target_T_world`` rebase matrix, so all output poses are
  expressed in the target frame (e.g. robot base link for IK).

* Added ``target_T_world`` parameter to
  :meth:`~isaaclab_teleop.IsaacTeleopDevice.advance` for rebasing all output
  poses into an arbitrary target coordinate frame (e.g. robot base link for
  IK).  Accepts :class:`numpy.ndarray`, :class:`torch.Tensor`, or
  ``wp.array``.


0.3.3 (2026-03-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed race condition in headless XR where ``xr.profile.ar.enabled`` was set
  in the ``.kit`` file before the teleop bridge extension finished loading,
  causing ``BridgeComponent`` to miss its lifecycle callbacks.  The setting is
  now deferred to
  :meth:`~isaaclab_teleop.session_lifecycle.TeleopSessionLifecycle._ensure_xr_ar_profile_enabled`
  after all extensions have loaded.


0.3.2 (2026-03-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Add nvidia-srl-usd-to-urdf dependency to isaaclab_teleop extension.


0.3.1 (2026-02-26)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Add cleanup for Isaac Teleop session when Stop XR button is clicked and when Kit is closed.


0.3.0 (2026-02-26)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Update Isaac Teleop API usage for querying controller button states.


0.2.0 (2026-02-24)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab_teleop.session_lifecycle.TeleopSessionLifecycle._on_request_required_extensions` to request required
  OpenXR extensions at runtime based on Teleop devices needed for the specified environment.

0.1.0 (2026-02-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Initial release of the ``isaaclab_teleop`` extension.

* Added :class:`~isaaclab_teleop.IsaacTeleopDevice` providing a unified teleoperation interface
  that manages IsaacTeleop sessions, XR anchor synchronization, and retargeting pipelines within
  Isaac Lab environments.

* Added :class:`~isaaclab_teleop.IsaacTeleopCfg` for pipeline-based configuration of
  retargeting, XR anchors, and device settings directly in environment configs.
