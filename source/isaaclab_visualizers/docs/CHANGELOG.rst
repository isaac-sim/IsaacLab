Changelog
---------

.. towncrier release notes start

7.0.1 (2026-12-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the scene cameras to the Viser sidebar, next to the 3D scene, with a selector for the camera and the
  environment.

Changed
^^^^^^^

* Use ``RtxRenderSettingsCfg`` for the Newton viewer camera. The default quality remains zero.


7.0.0 (2026-12-24)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the ``isaaclab_visualizers.kit`` module and its Kit visualization markers.


6.0.2 (2026-12-22)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed redundant RTX captures when stepping the headless Newton viewer while simulation is paused.


6.0.1 (2026-12-18)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated on-demand Newton visualization to use ``SimulationContext.needs_visualization_step``.


6.0.0 (2026-12-17)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Restricted Viser and Rerun listeners to loopback. Remove wildcard or remote addresses
  from viewer configurations and use secure port forwarding for remote access.

Fixed
^^^^^

* Fixed Viser ground-plane rendering with Newton's shared array conversion helper, preserving grid caching and pose updates.
* Fixed relocated Isaac Sim 6.3 sky texture paths in the Newton RTX appearance controls.


5.0.3 (2026-12-16)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Newton visualizer's RTX view showing a frozen frame in scripts that never call
  :meth:`~isaaclab.scene.InteractiveScene.update`. The window now renders its own OVRTX viewer camera for each
  presented frame; scene sensors keep the scene's cadence.
* Fixed scene-camera views freezing in loops that render without stepping physics, such as
  ``examples/demos/microduck_warehouse.py``. The view cached its image by physics step, which such loops never
  advance.


5.0.2 (2026-12-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Newton visualizer's keyboard handling, which failed every frame after Newton removed
  ``ViewerGui.is_keyboard_capturing``; it now reads ``ViewerGui.ui.is_capturing_keyboard()``.


5.0.1 (2026-12-12)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton-family visualizers losing visualization marker meshes after a hard simulation reset rebinds the
  viewer to a new model, which removed the Newton GL visualizer and ended teleoperation recording sessions.


5.0.0 (2026-12-11)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the Kit visualizer: ``KitVisualizer``, ``KitVisualizerCfg``, ``KitBackendCfg`` and ``KitKeyEventSource``.
  :mod:`isaaclab_visualizers.kit` keeps only the Kit backend of :class:`~isaaclab.markers.VisualizationMarkers`.
* Removed the Kit USD mesh path of the Newton particle surface; surfaces render in the Newton visualizer.

Fixed
^^^^^

* Corrected headless Kit visualizers to report that they do not update Kit during their simulation step.


4.3.4 (2026-12-10)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* The Kit visualizer no longer reads the removed ``/isaaclab/xr/enabled`` setting.


4.3.3 (2026-12-09)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Read OVRTX scene ownership from the native backend configuration when controlling viewer appearance.


4.3.2 (2026-12-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Kept the configured Kit, Newton, and Viser camera pose instead of moving it to frame every environment origin.

Fixed
^^^^^

* Fixed the Newton visualizer missing its Isaac Lab sidebar (Model Overlays, renderer and camera controls, markers, and ghosts) after the Newton bump moved ``ViewerGL`` to a docked workspace. The window is created with ``legacy_gui=True`` until those controls are ported to the new workspace.


4.3.1 (2026-12-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Rerun deprecation versions. The Rerun visualizer is deprecated in Isaac Lab 3.1 and will be removed in Isaac Lab 3.2, matching the Kit visualizer. The warning, docstrings and docs previously said 3.2 and 3.3.


4.3.0 (2026-12-05)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a "Show Only This Env" option to the Newton visualizer's Tracking Camera controls. It draws only the camera's
  environment, follows it when the camera changes environment, and greys out the Scene > Visible Envs slider while on.
* Added tracking camera support to the Newton GL visualizer. **Camera Source** lists it as "Tracking Camera" beside the
  free "Perspective" view, and a Tracking Camera group edits its environment, asset, body, eye, look-at, focal length
  and heading settings, with a reset to the task's declaration.
  "Reset to Task Default" also works while RTX is selected, and the window remembers the free Perspective camera's pose
  and focal length while another camera source is shown.
  The Tracking Camera's environment is always drawn, taking the last place of the Visible Envs count when it would
  otherwise be hidden, and "Show Only This Env" still draws only that environment.

Fixed
^^^^^

* Fixed the paused RTX view of the Newton visualizer not re-rendering after a change that left its data marked clean,
  and a Newton window with ``rtx_camera=False`` adopting the viewer camera of another window.


4.2.1 (2026-12-04)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Resolved RTX viewer controls through the camera capture path after the first frame.


4.2.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``register_sensor_ui_callback`` to the Newton visualizer, which lets a scene sensor draw its own controls in
  the Camera Sensor section, below the Camera Source selector, while it is the window's camera source. Foveated
  cameras use it for their gaze and foveation controls.
* The Newton GL Camera Source list now reads Perspective, then the scene cameras by their own names
  (for example "Camera (RGB sensor)"). A scene camera with one image per environment tiles up to ``streaming_envs``
  random environments (32 by default); "Tiled Envs" sets how many are shown, and "Environment" picks the one shown when
  it is 1.
* Added a Lighting & Appearance section to the Newton GL Camera Source, with RTX options instead of the OpenGL ones
  while the Renderer is RTX. It changes the OVRTX view's lights while
  running: the scene's own lights (on by default) with an intensity scale and a color tint, a dome light with an
  intensity, a color, and a sky texture chosen from the HDR skies tasks already use or a file, and a distant light with
  an intensity, a color, an angle, an elevation, and an azimuth. The dome and distant lights are off by default. The
  OpenGL options (sky, shadows, wireframe, colors) do not affect the OVRTX image.
* Added :attr:`~isaaclab_visualizers.newton.NewtonGLBackendCfg.rtx_camera` and a Renderer toggle (OpenGL or RTX)
  in the Newton GL HUD's Rendering Options section. The toggle keeps the camera pose, and the OVRTX camera renders only
  while it is selected.
* Added right-click picking, visualization markers, and a window-filling image to the OVRTX view of the Newton GL
  window, so switching renderers no longer leaves thin black bars.
* Added Visible Envs support to the OVRTX view of the Newton GL window.
* The OVRTX view keeps updating while the simulation is paused, so the drag arrow and camera moves show in it, and the
  drag arrow appears without a visual overlay being enabled.
* The window remembers the free Perspective camera's pose and focal length while another camera source is shown.
* Added joint, contact, spring, center-of-mass, and inertia-box overlays to the Newton visualizer's RTX view. Newton's
  line and arrow overlays are republished as thin meshes in the OVRTX scene. Collision shapes, visual meshes, edges,
  and the gap and margin wireframes remain OpenGL only.
* Added a Channel selector to the Camera Sensor controls of the Newton visualizer: a scene camera can show its color
  image, depth, normals, or segmentation, or all of them side by side, with a depth range for the color scale. Every
  scene camera with a displayable output now appears in Camera Source, named by its outputs, such as
  ``Camera (depth sensor)``, so depth-only and segmentation-only sensors can be viewed.
  The Renderer selector is greyed out while a scene camera is selected, since the sensor is rendered by its own
  renderer.
  A multi-environment scene camera tiles up to ``streaming_envs`` random environments (32 by default), and "Tiled Envs"
  sets how many are shown side by side (1 shows the single environment chosen with "Environment").
* Forwarded Newton body-variant model changes to OpenGL and Viser viewers so both refresh their
  native shape batches after reset-time catalog selection.

Changed
^^^^^^^

* Batch Newton marker prototypes with shared primitive geometry and pass instance tensors directly to Warp, avoiding repeated host transfers and transform construction. Keep separate draw batches for Rerun prototype colors and skip unsupported prototypes safely.
* Changed the Newton visualizer to draw the drag of a picked body as a larger arrow, from the picked point to the cursor
  target, instead of a thin line.
* Changed the Newton GL HUD to show a "Switching to RTX" message before the first RTX frame, to keep each Perspective's
  pose and focal length across renderer switches, and to say that RTX lighting and visible environments also affect RTX
  sensor cameras.
* Drew every visualized environment's finite lidar hits every tenth step in Newton GL, Viser, and
  Kit. The camera backs up until those environments fit in view. The hits stay out of the scene
  the lidar scans.
* Replaced the every-tenth-step lidar hit upload with an opt-in overlay. Newton GL and Viser expose a
  checkbox. ``NewtonGLBackendCfg.show_lidar_hits`` and ``ViserBackendCfg.show_lidar_hits`` enable it
  at launch.

Deprecated
^^^^^^^^^^

* Deprecated :class:`~isaaclab_visualizers.kit.KitVisualizer` and
  :class:`~isaaclab_visualizers.kit.KitBackendCfg` for removal in 3.2. Creating the visualizer, including
  through ``--viz kit`` and ``viz:kit``, emits a :class:`FutureWarning`. Use the Newton GL visualizer
  (``--viz newton_gl``) for the interactive window, tracking cameras and RTX rendering, and the OVRTX
  renderer for Kit-free RTX rendering of sensor cameras. Livestreaming and XR still start Kit and do not warn, because
  they have no replacement yet; the launcher publishes them in the ``/isaaclab/livestream`` and
  ``/isaaclab/xr/enabled`` settings, which the visualizer reads.

Removed
^^^^^^^

* Removed lidar hit drawing from :class:`~isaaclab_visualizers.kit.KitVisualizer` because OvRTX lidars cannot run
  with Kit. View lidar hits in the Newton GL or Viser visualizer.
* **Breaking:** Removed ``NewtonRTXVisualizer``, ``NewtonRTXBackendCfg`` and ``NewtonRTXVisualizerCfg``. The Newton
  visualizer now renders with OpenGL or RTX: use :class:`~isaaclab_visualizers.newton.NewtonGLBackendCfg` and set
  :attr:`~isaaclab_visualizers.newton.NewtonGLBackendCfg.initial_renderer` to ``"rtx"`` to start in RTX. Move
  ``renderer_cfg`` and ``render_settings`` to ``rtx_renderer_cfg`` and ``rtx_render_settings``.
* Added :attr:`~isaaclab_visualizers.newton.NewtonGLBackendCfg.initial_renderer` to open the Newton window in the
  OpenGL view (default) or the RTX view.

Fixed
^^^^^

* Fixed a pyglet focus-loss assertion when the Newton viewer shuts down on Windows.


4.1.5 (2026-11-19)
~~~~~~~~~~~~~~~~~~

Deprecated
^^^^^^^^^^

* Deprecated the Rerun visualizer (``--viz rerun``, :class:`~isaaclab_visualizers.rerun.RerunBackendCfg`, and
  :class:`~isaaclab_visualizers.rerun.RerunVisualizer`) in Isaac Lab 3.2; it will be removed in Isaac Lab 3.3.
  Creating a Rerun visualizer emits a :class:`FutureWarning`. Use the Viser visualizer (``--viz viser``) instead.


4.1.4 (2026-11-07)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Newton visualizer to read picking support from ``NewtonBackend.solver_ops``.


4.1.3 (2026-10-31)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton viewer object dragging after a hard reset by registering the picking forces with the new backend.


4.1.2 (2026-10-28)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Newton visualizer to ask the solver configuration's ``class_type`` whether the solver accepts applied body forces.


4.1.1 (2026-10-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Newton visualizer and the particle surface renderer to read Newton contacts, model and state from the
  physics manager's :class:`~isaaclab_newton.physics.NewtonBackend`.


4.1.0 (2026-10-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``key_event_source`` to :class:`~isaaclab_visualizers.kit.KitVisualizer`, which reports
  physical keys, and to :class:`~isaaclab_visualizers.newton.NewtonGLVisualizer` and
  :class:`~isaaclab_visualizers.newton.NewtonRTXVisualizer`, which report layout-mapped keys and
  withhold presses typed into their UI. Headless runs and the Viser and Rerun visualizers return
  ``None``.
* Added ``set_camera_keys_enabled`` to the Newton GL and RTX visualizers, which turns their WASD/QE
  and arrow-key camera movement off and on.

Changed
^^^^^^^

* Bound Kit and Newton keyboard input once when their windows initialized and disconnected it on
  close, removing the separate first-listener and last-listener lifecycle.
* Reused pyglet's native handler registration and required its declared key constants instead of
  silently omitting missing keys.

Fixed
^^^^^

* Fixed Kit visualizer initialization failing when the optional window-input module was unavailable.
* Fixed Kit viewport visibility, camera partition selection, and marker partitioning
  for custom clone namespaces.


4.0.1 (2026-10-24)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Invalidated RTX camera observations explicitly after marker and runtime mesh edits,
  allowing zero-time visualizer refreshes without advancing sensor sampling clocks.


4.0.0 (2026-10-21)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Separated backend options into ``KitBackendCfg``, ``NewtonGLBackendCfg``, ``NewtonRTXBackendCfg``,
  ``RerunBackendCfg``, and ``ViserBackendCfg``. Constructors received shared ``VisualizerCfg``
  declarations and read implementation options from ``cfg.backend``. Kept the previous
  ``*VisualizerCfg`` names as deprecated configuration-only adapters; move shared camera/window
  settings to ``VisualizerCfg`` and backend-specific options to its ``backend``.
* Enabled Newton GL particle display by default. Set ``NewtonGLBackendCfg(show_particles=False)``
  to hide particles; hidden MPM particles no longer updated their display buffers.


3.4.0 (2026-10-19)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Declared runtime-launch requirements on concrete visualizer configurations.

Changed
^^^^^^^

* Changed the Newton visualizer to read contacts and register callbacks through ``sim.backend_manager``.

Deprecated
^^^^^^^^^^

* Deprecated constructing :class:`~isaaclab_visualizers.newton.ParticleSurfaceRenderer` without
  ``backend_manager``; the active simulation's Newton manager is used with a :class:`DeprecationWarning`.


3.3.0 (2026-10-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added particle surface reconstruction to the Kit visualizer using the same Newton surface
  extractor as the GL and RTX visualizers.
* Added a protected native RTX viewer implementation override for task-specific
  geometry publication. The visualizer retains ownership of the borrowed scene,
  shared image views and native frame lifecycle.

Changed
^^^^^^^

* Changed ``newton_rtx`` to display scene-camera output in a Newton GL window, eliminating its separate renderer and stage. Preserved fixed-resolution capture, camera selection, markers, and runtime surface meshes. **Breaking:** replaced automatic scene-camera discovery and ``streaming_sensor_prim_path`` selection with explicit ``cameras=[SceneCameraCfg(...)]`` or ``view=ImageViewCfg(source="name")``; the default selects one perspective camera.
* Added ``NewtonRTXVisualizerCfg.renderer_cfg`` for generated perspective camera declarations. Match camera sensors' ``OVRTXRendererCfg`` to share their renderer; default configurations share automatically. Standalone scripts without a scene configuration must declare assets through ``ReplicateSession``, call ``instantiate(camera_cfg)``, and select the camera with ``SceneCameraCfg``.

Fixed
^^^^^

* Fixed headless Kit camera poses being masked by existing session-layer transforms.
* Fixed Newton GL frame capture with the keyword-only output argument in current Newton viewers.
* Fixed Newton RTX particle and deformable geometry remaining at its initial position on a borrowed USD stage.
* Fixed stale or corrupted dynamic meshes when alternating between Newton GL viewers by selecting each viewer's
  OpenGL context before frame updates and native viewer teardown.
* Delegated Newton RTX frame capture to the native viewer so asynchronous recordings captured the latest submitted frame, and passed capture buffers through Newton's keyword-only API.
* Waited for the Newton RTX frame's CUDA producer before copying its mapped
  output into the visualizer's owned image buffer.


3.2.0 (2026-10-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a reusable Newton particle-surface renderer for GL and RTX viewers,
  shared by the teapot demo and MPM surface-reconstruction tutorial.

Fixed
^^^^^

* Fixed dynamic MPM surface mesh submission in Newton RTX and shared staged
  mesh updates between the Newton GL and RTX frame lifecycles.


3.1.1 (2026-10-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Ctrl+C sometimes being swallowed by Kit while updating the visualizer.
* Fixed Kit toolbar controls so they reflected the running state, paused and resumed training while keeping the app
  responsive, and did not start PhysX when another physics backend owned the simulation.
* Fixed Newton GL camera keyboard controls when ImGui captured only mouse input and kept the viewer compatible with
  Newton's updated fullscreen image handling.
* Prevented unchanged Rerun instance appearance from being retransmitted every frame during training.


3.1.0 (2026-10-12)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Preserved the original ``ModuleNotFoundError`` when Viser or its dependencies were missing,
  removing the installation-hint wrapper.
* Simplified Viser initialization and camera updates around its native client API, preserving deferred
  camera poses until clients connected and removing unused metadata and repeated capability checks.
* Separated shared image selection from Newton window dimensions through ``WindowCfg``.
  RTX capture copied native output directly on the GPU;
  only CPU consumers downloaded pixels. Sensor-view window resizing retained source and output storage.
  ``WindowCfg.size`` set initial viewer dimensions; RTX perspective rendering kept that resolution,
  while GL perspective rendering followed its window framebuffer.
  Unified GL and RTX capture lifecycle checks; call ``render_rgb_array()`` after ``sim.reset()``.
* Kept shared views on ``VisualizerCfg.view``, separate from window presentation settings.
  Detached perspective render callbacks when their owning viewer closed, allowing another viewer
  to bind the retained view without accessing the destroyed renderer.
* Shared Kit window docking between viewport and camera-image presentation.
* Keyed sensor-view capture to the physics step, fixing frozen headless
  ``--video viz:newton_gl:streaming_view`` clips while reusing repeated reads within one step.
  Explicit headless viewer updates also refreshed perspective captures after marker edits without a physics step.


3.0.0 (2026-10-10)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Presented Kit camera panels directly from composed device images, avoiding per-frame
  pixel readback and host colorization for CUDA camera sources.
* **Breaking:** Switched Kit, Newton, Rerun, and Viser streaming views to scene-owned camera sensors.
  Moved generated-camera settings to scene ``CameraCfg`` declarations; visualizers selected them with
  ``streaming_sensor_prim_path``. Removed late camera creation, follow-pose discovery, and camera teardown
  from visualizers. Closing one viewer no longer affected a camera used by another viewer.
* Added the shared ``cameras`` list for perspective and existing scene-camera sources.
* Bound scene camera references before backend initialization and consumed the supplied camera
  objects without cloning-plan dependencies. Custom visualizers must forward ``cameras`` and
  ``stage`` to ``super().initialize()``.
* **Breaking:** Removed ``newton_adapter.resolve_visible_env_indices`` and ``apply_viewer_visible_worlds``.
  Backends consumed the base visualizer's final selection directly; custom visualizers should pass
  ``get_visualized_env_ids()`` to their viewer after calling ``super().initialize()``.
* **Breaking:** Replaced Newton GL's floating camera panel with a selectable main view.
  Used the first configured ``cameras`` source initially, or perspective mode when none was configured.
  Selected scene-camera views through the sidebar's Camera View dropdown instead of the old Open/Hide toggle.
  Navigation applied the same camera-local motion to every copy of the selected sensor;
  unselected sensors were neither read nor moved by the viewer.
* Used scene-authored lights in Newton RTX by default, including HDR textures, intensity, initial
  transforms, and clone placements. An explicit solid background preserved scene illumination.
* Used Newton's native ``ViewerRTX`` with a simulation-owned OVStage and preserved its debug markers.
  Added scene-camera selection and device-image presentation to RTX. Window resizing scaled the fixed
  perspective image; resizing and closing the window left camera sensors unchanged.
  Backend initialization resolved native resources from the explicitly supplied simulation owner;
  core initialization and reset no longer passed backend-specific resources.
  Pinned Newton to the merged borrowed-stage implementation pending its next release.
* Presented Newton GL and RTX camera views directly from composed device images. Recording and web
  transports read back only the composed image.
* Unified Newton GL window and headless frame rendering, and propagated rendering errors after frame
  cleanup. Kept contact-sensor arrow data on the viewer device during presentation.
  Corrected PhysX contact arrow origins when displaying a subset of environments and removed
  wind controls that did not apply forces to the simulation.
* Read live-plot histories from Newton's plot logger, restoring scalar and array plots with the updated Newton API.
* **Breaking:** Removed Newton RTX's viewer-only ``rtx_environment`` and ``world_spacing`` overrides
  and GL model options. Declare lighting, materials, and environment placement in the scene instead.
  Use Newton GL for rigid-body dragging and model overlays. Environment selection now limited RTX
  sensor display tiles; its perspective camera viewed the full shared scene.
* **Breaking:** Replaced ``window_width`` and ``window_height`` with ``window=WindowCfg(size=(width, height))``
  for Newton and Kit. Replaced Newton's ``update_frequency`` frame skipping with ``window.fps``;
  the default 30 Hz presentation limit used wall-clock time and did not throttle simulation or headless capture.

Fixed
^^^^^

* Fixed Newton RTX (OVRTX) recordings stopping when a multi-prototype marker switches prototype mid-run.
* Updated Newton GL live plots to read scalar and array histories from Newton's plot logger.
* Fixed Newton GL perspective startup with depth-only scene cameras. The automatic selector offered
  cameras supporting all requested channels, while explicit choices were validated at initialization.
* Fixed scene-camera navigation to use live poses after parent-body motion, independently of cached
  measurement poses and ``CameraCfg.update_latest_camera_pose``.
* Fixed Newton RTX frame capture with OVRTX 0.5's RenderVar path keys.


2.0.2 (2026-10-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Newton GL and Newton RTX visualizers failing to open a window on an X server that reports no monitors, such as a GPU-backed virtual display, with ``AttributeError: 'XlibScreen' object has no attribute 'is_primary'``.
* Fixed the Newton RTX visualizer freezing on Newton 1.6.1 with OVStage 0.2, where body motion was not
  reflected in rendered frames. The viewer now holds an OVStage stage using Isaac Lab's hierarchy computation
  model so the stage Newton creates inherits it.
* Fixed the first asynchronous Newton RTX frame capture failing to find the color output before viewer warm-up.
* Resolved Newton RTX color-output aliases from the returned render-variable keys without depending on package version metadata.
* Fixed the Newton RTX visualizer dropping visualization markers, so both the interactive
  ``--viz newton_rtx`` viewer and videos captured through it now draw the goal poses, command
  arrows, and other debug markers the GL viewer already showed, sanitizing the marker group
  ids into valid USD prim paths the RTX stage accepts.
* Fixed the Newton RTX visualizer showing a black window and failing headless frame capture with
  ``ovrtx`` 0.5, which keys render outputs by prim path (``/Render/Vars/LdrColor``) while Newton's
  ``ViewerRTX`` looks up ``LdrColor``. The viewer now aliases the color output as ``LdrColor`` when ``ovrtx`` is 0.5 or newer.


2.0.1 (2026-10-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Newton visualizer "no display found" notice to use ``logger.warning`` instead of ``print``.


2.0.0 (2026-09-28)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Acquired Newton viewer models from the simulation's shared backend registry instead of the
  physics manager. Viewers requested transforms and geometry directly through SDP; headless GL
  and RTX captures requested current arrays only when a frame was requested.
* Rebound GL, RTX, Rerun, and Viser resources after hard resets, including when picking was disabled.
* Shared the selected Newton representation with streaming-camera renderers; initialization acquired
  the clone-built model through ``get_or_create_backend(cfg)`` without cfg notifications.
* **Breaking:** Replaced streaming renderer nicknames with ``streaming_cam_renderer_cfg``.
  Kit defaulted to ``IsaacRtxRendererCfg()``; Newton, Rerun, and Viser defaulted to
  ``NewtonWarpRendererCfg()``. Explicit renderer failures propagated instead of switching renderer
  or disabling the stream. Visualizers registered their configured auto-camera renderer before cloning.
  Pass a renderer configuration to customize construction.
* Honored explicit auto-camera targets in Rerun and Viser instead of substituting a scene camera.
  Omitting the target continued to adopt an existing camera, as documented.
* Consolidated GL/RTX headless and paused frame handling without changing pause behavior or
  frame readback types.

Fixed
^^^^^

* Validated changed Kit marker environment IDs during their existing device-to-host transfer,
  including IDs changed in-place after an earlier visualization call.


1.13.1 (2026-09-26)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Routed Kit deformable, particle, and cable updates through the shared Fabric resource and SDP
  geometry publications, removing dependence on physics-manager render callbacks.
* Fixed the Kit, ``newton_gl``, and ``newton_rtx`` visualizer windows showing a generic icon in
  Linux docks. Opening a visualizer window now writes a hidden desktop entry to
  ``$XDG_DATA_HOME/applications`` (default ``~/.local/share/applications``) that matches the
  window to its icon.
* Fixed the ``newton_rtx`` visualizer window not setting Newton's icon.


1.13.0 (2026-09-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a clickable demo and example selector to Newton GL for packaged Isaac Lab programs.
* Added :meth:`~isaaclab_visualizers.newton.NewtonGLVisualizer.is_key_down` so scripts can read
  keyboard input from the Newton viewer window.
* Added :meth:`~isaaclab_visualizers.newton.NewtonGLVisualizer.register_ui_callback` and
  :meth:`~isaaclab_visualizers.newton.NewtonGLVisualizer.request_close` so callers can add viewer panels and close
  the window safely from inside them.


1.12.1 (2026-09-24)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Routed Kit viewport transform updates through SDP, sharing a registry-owned Fabric binding with camera
  renderers and preserving native PhysX Fabric updates. No visualizer configuration changes were required.
  Headless viewport transforms and asset tracking refreshed only when a frame was requested.


1.12.0 (2026-09-22)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Declared Newton-backed visualizer representations before cloning and initialized viewers afterward. Kit streaming
  views acquired the renderer for a configured generated camera from the simulation backend registry before cloning.
  Custom visualizers that pre-register camera renderers should use ``sim.get_or_create_backend(renderer_cfg)``.

Fixed
^^^^^

* Fixed black or misplaced generated Kit streaming-camera images with Newton physics by removing
  the redundant USD pose writes that reset the camera transform stack after its Fabric pose was updated.
  Centered the cartpole golden-test reset pose to keep the tilted poles inside the camera frame.


1.11.0 (2026-09-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added dynamic mesh logging through the public Newton visualizer interface.

Changed
^^^^^^^

* Made Kit, Newton GL, and Newton RTX honor ``VisualizerCfg.background_color`` and use its solid
  sky-blue default. Setting it to ``None`` preserved each backend's native background.

Fixed
^^^^^

* Fixed :class:`~isaaclab_visualizers.newton.NewtonRTXVisualizer` so it honored its configured particle color.


1.10.5 (2026-09-10)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``NewtonVisualizationMarkers.render`` and ``_ensure_mesh_registered`` allocating Warp
  marker/mesh arrays on Warp's process-global default device instead of the viewer device.
  Combined with ``--device cpu`` on a machine that also has a CUDA device present, this caused a
  CUDA illegal memory access when the ``newton_gl`` visualizer rendered marker overlays.


1.10.4 (2026-09-09)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_visualizers.kit.kit_visualization_markers.KitVisualizationMarkers`
  rebuilding its scene-partition tokens on every frame. Marker ownership is now cached and the
  ``primvars:omni:scenePartition`` primvar is only re-authored when the environment IDs change,
  avoiding a device-to-host copy and one token string per marker on unchanged frames. A device
  synchronization from comparing the cached and incoming environment IDs still occurs every call.
  This noticeably improves throughput for camera tasks at high environment counts.
* Fixed :class:`~isaaclab_visualizers.newton.NewtonRTXVisualizer` hanging the process when
  combined with the Kit-based ``physx`` physics backend (i.e. ``presets=isaacsim_physx``).
  OVRTX is a kitless renderer and previously crashed inside the render thread on the first
  ``step()``, which left the process stuck instead of exiting. It now raises a clear
  ``RuntimeError`` from ``initialize()`` naming the incompatible combination and the supported
  alternatives. The kitless ``ovphysx`` backend is unaffected and remains supported.


1.10.3 (2026-09-08)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_visualizers.newton.newton_visualizer.NewtonRTXVisualizer` releasing its viewer
  without first neutralizing picking callbacks and calling the viewer's :meth:`close`, which left its ordered
  GPU teardown to the garbage collector and intermittently leaked render step results and attribute bindings
  on shutdown.


1.10.2 (2026-09-04)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab_visualizers.rerun.RerunVisualizer.set_camera_view` and
  :meth:`~isaaclab_visualizers.viser.ViserVisualizer.set_camera_view`, letting callers move
  these visualizers' live 3D camera every simulation step (e.g. to follow a moving robot),
  matching the existing :class:`~isaaclab_visualizers.kit.KitVisualizer` and Newton
  implementations. Both backends already had the underlying per-step camera-pose machinery
  internally; this exposes it through the public :class:`~isaaclab.visualizers.BaseVisualizer`
  API, which previously no-op'd for these two backends.

Fixed
^^^^^

* Fixed :meth:`~isaaclab_visualizers.newton.NewtonGLVisualizer.render_rgb_array` omitting
  visualization markers, so videos recorded with ``--viz newton_gl`` showed the scene without
  its goal poses, command arrows, and other debug markers visible in the interactive viewer.
* Fixed :class:`~isaaclab_visualizers.newton.NewtonRTXVisualizer` unconditionally reporting the
  streaming/tiled camera view as unsupported. Setting ``streaming_view=True`` now creates the owned
  streaming camera sensor and produces composites via ``render_tiled_rgb_array()``, usable for headless
  capture (e.g. through :class:`~isaaclab.envs.VideoRecorderCfg`). The live on-screen streaming preview
  panel remains unavailable on this backend, since ``ViewerRTX.log_image`` has no display sink.


1.10.1 (2026-09-03)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Newton GL visualizer's "Pause Rendering" button not reflecting the paused
  state after pressing :kbd:`Space`. Both controls now toggle the same underlying flag, so
  the button label and :meth:`~isaaclab_visualizers.newton.newton_visualizer.NewtonViewerGL.is_rendering_paused`
  stay in sync regardless of whether rendering was paused via the button or the keyboard shortcut.
  Also clarified the on-screen control hint from "Space - Pause/Resume" to "Space - Pause/Resume
  Rendering".


1.10.0 (2026-09-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_visualizers.newton.NewtonRTXVisualizerCfg.render_settings`, which authors arbitrary RTX
  attributes onto the OVRTX render product as ``{name: (usd_type_name, value)}``. ``ViewerRTX`` hard-codes its render
  product and exports the stage before the renderer reads it, so these are applied in the only window that reaches the
  renderer. For example, ``{"omni:rtx:quality": ("Int", 100)}`` re-enables the path tracer's quality convergence
  loop, which ``ViewerRTX`` otherwise disables to keep interactive latency down.


1.9.0 (2026-08-30)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added config-owned construction to every concrete visualizer config through its ``class_type`` field.


1.8.0 (2026-08-22)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added renderer-owned visual-material writers to the Kit and Newton visualizers.


1.7.0 (2026-08-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a camera speed-boost mode to the Newton GL and RTX visualizers: holding
  Shift while flying the free camera with WASD doubles the camera translation
  speed, matching the Kit visualizer's speed-up behavior.

Changed
^^^^^^^

* Changed :class:`~isaaclab_visualizers.kit.KitVisualizer` to leave its viewport
  camera unpartitioned when AppLauncher enables the all-environment spectator
  view. Otherwise, the viewport camera is assigned to the first visible
  environment.

Fixed
^^^^^

* Fixed global Kit/USD visualization-marker instances appearing across tiled
  environments when per-instance environment IDs are provided.


1.6.0 (2026-08-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added per-group visibility controls for Isaac Lab visualization markers in
  Newton GL.
* Added native framebuffer capture to the Newton RTX visualizer.

Fixed
^^^^^

* Fixed the streaming camera grid layout producing a portrait-oriented composite instead of
  filling the visualizer panel. :func:`~isaaclab.envs.utils.camera_view.compose_streaming_grid`
  now accepts a ``target_aspect`` parameter; the Kit and Newton GL visualizers pass
  ``window_width / window_height`` so the tile grid matches the panel aspect ratio.

* Fixed the Newton GL viewer **Show Contacts**, **Show Particles**, **Show Springs**, and
  **Show Cloth** checkboxes remaining interactive when the model contains no elements of
  that type.  Checkboxes are now greyed out with an explanatory tooltip.


1.5.2 (2026-08-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed duplicate Simulation panels in the Newton RTX viewer.


1.5.1 (2026-08-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed velocity visualization markers clipping through humanoid robot bodies by making
  :attr:`~isaaclab.visualizers.VisualizerCfg.streaming_cam_target_prim_path` default to
  ``None``. When ``None``, visualizers now adopt the first scene camera discovered at
  initialisation instead of failing on a hardcoded ``/World/envs/*/Robot`` prim that
  does not exist in non-robot scenes. Also hides the non-functional Rerun timeline panel
  (``state="hidden"``) across all blueprint configurations.


1.5.0 (2026-08-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_visualizers.newton.NewtonRTXVisualizer` and
  :class:`~isaaclab_visualizers.newton.NewtonRTXVisualizerCfg` (``--viz newton_rtx``) — an
  OVRTX path-tracer backend with studio lighting.  Shares the full Isaac Lab HUD with
  :class:`~isaaclab_visualizers.newton.NewtonGLVisualizer` via a common mixin.
  Visualization markers, live plots, and the streaming camera panel are not yet supported
  in this release.
* Added streaming camera panel to all visualizers (Newton GL, Kit, Rerun, Viser) via the
  ``streaming_view=True`` option on :class:`~isaaclab.visualizers.VisualizerCfg`.  The panel
  composites per-environment camera frames for RGB, depth (turbo colormap), segmentation
  (golden-ratio palette), and surface normals.
* Added ``origin_type``, ``origin_env_index``, and ``origin_track_path`` fields to
  :class:`~isaaclab_visualizers.kit.KitVisualizerCfg`. These replace the removed
  :class:`~isaaclab.envs.common.ViewerCfg` / ``ViewportCameraController`` and allow the Kit
  viewport camera to track a world origin, an environment origin, or an asset root / body
  across simulation steps.  Tracking path format: ``"robot"`` for asset root,
  ``"robot/panda_hand"`` for a specific body.
* Added right-click rigid-body dragging to the Newton visualizer with Newton
  rigid-body solvers.

Changed
^^^^^^^

* :class:`~isaaclab_visualizers.newton.NewtonGLVisualizerCfg` now defaults
  ``streaming_view=True`` so the streaming camera panel is active without explicit
  configuration.
* Newton GL sidebar layout: renamed the **Isaac Lab** section to **Simulation** and promoted
  **Streaming View** to a standalone top-level section (same level as Simulation, Live Plots,
  and Visualization Markers).  The section now opens expanded by default and contains a
  **Toggle** combo (open/hide the floating panel) and a **Source Camera** dropdown to switch
  between scene cameras at runtime.
* The streaming camera panel floating window now opens sized to the actual composite
  aspect ratio of the grid (e.g. 4:3 for 12 environments) rather than always square.
* Added runtime camera-selector dropdown (**Source Camera**) to the Newton GL streaming view,
  allowing users to switch between scene cameras (e.g. ``base_camera`` / ``wrist_camera``)
  without restarting the simulation.
* Renamed :class:`~isaaclab_visualizers.newton.NewtonVisualizer` to
  :class:`~isaaclab_visualizers.newton.NewtonGLVisualizer` and
  :class:`~isaaclab_visualizers.newton.NewtonVisualizerCfg` to
  :class:`~isaaclab_visualizers.newton.NewtonGLVisualizerCfg`.  The old names are kept as
  deprecated aliases.

Deprecated
^^^^^^^^^^

* :class:`~isaaclab_visualizers.newton.NewtonVisualizer` and
  :class:`~isaaclab_visualizers.newton.NewtonVisualizerCfg` are deprecated in favor of
  :class:`~isaaclab_visualizers.newton.NewtonGLVisualizer` and
  :class:`~isaaclab_visualizers.newton.NewtonGLVisualizerCfg`.


1.4.0 (2026-08-05)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``origin_type``, ``origin_env_index``, and ``origin_track_path`` fields to
  :class:`~isaaclab_visualizers.kit.KitVisualizerCfg`. These replace the removed
  :class:`~isaaclab.envs.common.ViewerCfg` / ``ViewportCameraController`` and allow the Kit
  viewport camera to track a world origin, an environment origin, or an asset root / body
  across simulation steps.  Tracking path format: ``"robot"`` for asset root,
  ``"robot/panda_hand"`` for a specific body.


1.3.1 (2026-08-02)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the missing Viser runtime error to recommend the uv-managed ``viser`` extra.


1.3.0 (2026-07-31)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added interactive sidebar controls to :class:`~isaaclab_visualizers.viser.ViserVisualizer`:
  **Pause Rendering** (freezes the 3D view without stopping physics), **Pause Simulation**
  (pauses the training/rollout loop via :meth:`~isaaclab.visualizers.BaseVisualizer.is_training_paused`),
  and **Reset Episode** (signals an episode reset via
  :meth:`~isaaclab.visualizers.BaseVisualizer.consume_reset_request`).
  Both pause buttons update their label and turn orange when active.

Fixed
^^^^^

* Deleted stale Newton-tiled golden images (``*-newton-tiled.png``) for all scenes. The golden
  images were invalidated by a Newton version bump in ``43187ba712`` which changed the Warp
  renderer's visual output. The test framework will regenerate the golden images on the next CI
  run, after which the new images should be reviewed and committed.


1.2.2 (2026-07-30)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added golden image correctness tests for :class:`~isaaclab_visualizers.kit.KitVisualizer` and
  :class:`~isaaclab_visualizers.newton.NewtonVisualizer` in both viewport and tiled-camera capture
  modes, covering PhysX and Newton MJWarp physics backends across four scenes (cartpole, shadow
  hand, AnymalD, and franka cloth).  Each combination is compared against a committed reference
  image using a dual-gate (per-pixel L2 norm + SSIM) system adapted from the renderer correctness
  tests, with per-visualizer pixel-diff and SSIM thresholds tuned to each backend's rendering
  determinism.

Fixed
^^^^^

* Fixed incomplete tiled camera renders for the PhysX physics backend in golden-image and
  tiled-camera integration tests.  :class:`~isaaclab_visualizers.newton.NewtonVisualizer` skipped
  ``_log_camera_sensor_image()`` when the Newton physics state was unavailable (PhysX backend),
  leaving all owned tiled cameras with zero renderer updates during physics warmup; only env 0
  rendered correctly.  The capture helper now pumps ``camera_sensor.update()`` for
  ``_TILED_CAMERA_SENSOR_WARMUP_UPDATES`` iterations before sampling, matching the warmup already
  applied to Kit viewport and Newton viewer paths.

* Fixed :class:`~isaaclab_visualizers.kit.KitVisualizer` silently skipping tiled camera sensor
  creation in headless mode even when ``--enable_cameras`` is active.  The camera sensor is now
  always created when camera rendering is available; only the interactive UI image window is
  suppressed in headless mode.

* Fixed cross-test contamination in golden image tests when tiled-camera and viewport captures
  run sequentially in the same process.  Three sources were addressed: (1) the stale
  :class:`~isaaclab_newton.physics.NewtonManager` shadow model from the tiled stage persisting
  into the viewport test on the PhysX backend (cleared in the between-test prepare step);
  (2) CUDA RNG state drift causing the initial cartpole pole angle to differ between isolated
  and suite runs (seed is now applied immediately before ``env.reset()``); and (3) test ordering
  in both golden test files reordered to run tiled captures before viewport captures to prevent
  RTX render-product state from contaminating tiled camera output.

* Fixed franka-cloth-with-kit-visualizer tiled and viewport golden image tests failing in heavily
  contaminated test suites (12 prior Newton tests before franka cloth) due to Newton body
  transforms never syncing to USD Fabric.  The ``_drain_until_newton_fabric_ready`` helper now
  uses a higher iteration ceiling (600 vs. 200) and more Kit app updates per iteration (4 vs. 2)
  for the tiled-camera path, and adds a ``torch.cuda.synchronize()`` before each ``SelectPrims``
  retry to help flush any queued Fabric CPU-to-GPU attribute propagation work.  The global per-pixel
  L2-norm difference threshold was raised from 10 to 20 to better reflect the magnitude of RTX
  global-illumination contamination in heavily loaded suites; the ``franka_cloth-kit-tiled``
  pixel-diff gate was correspondingly tightened from 40% to 20%.  SSIM thresholds for both
  captures remain unchanged and continue to detect structural pose regressions.

* Eliminated first-attempt flakiness in tiled-camera and Kit-viewport golden image tests by
  replacing the fixed renderer warmup loops (20 iterations) with a convergence-based pump that
  continues until two consecutive frames differ by fewer than 0.5% of pixels at L2 > 1, capped
  at 50 frames.  This ensures the RTX TAA accumulation buffer has genuinely settled before the
  golden-image comparison frame is sampled.  The ``anymal_d-kit-tiled`` SSIM threshold was also
  lowered from 0.945 to 0.910 to accommodate persistent RTX GI cold-start variability (~0.920
  observed vs warm) while preserving a large safety margin above wrong-pose regressions (~0.69
  observed for a completely missing body).  Previously ``anymal_d-kit-tiled``,
  ``shadow_hand-kit-viewport``, and ``franka_cloth-kit-tiled`` routinely required a second
  attempt; after these changes all 16 Newton tests pass on the first attempt consistently.

* Fixed false-passing golden image tests caused by ``np.frombuffer`` returning a read-only view
  of the annotator's internal buffer rather than an independent snapshot.  When Replicator reuses
  the same buffer in place, both the start-frame and end-frame captures reflected the same
  (current) buffer contents, producing zero pixel differences.  The frame capture helper now calls
  ``.copy()`` to take an independent snapshot at capture time.

* Fixed the PhysX visualizer integration test taking ~8 minutes instead of ~55 seconds.  Two
  independent bottlenecks were eliminated: (1) running Newton GL alongside Kit RTX on the PhysX
  backend caused GPU contention that pushed each ``env.step()`` from ~0.1 s to ~1.5 s across 165
  steps — the PhysX test now uses a Kit-only environment so Newton GL is absent; (2)
  ``_drain_until_newton_fabric_ready`` exhausted all 600 iterations per tiled capture on PhysX
  because ``NewtonManager._newton_fabric_ready`` is never set when Newton MJWarp physics is not
  simulating — a 20-iteration probe now detects the PhysX path and skips the remaining drain,
  letting ``_pump_tiled_until_stable`` handle frame convergence instead.


1.2.1 (2026-07-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added particle visualization toggle to :class:`~isaaclab_visualizers.rerun.RerunVisualizerCfg`, enabled by default.


1.2.0 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``physics_backend`` property to :class:`~isaaclab.visualizers.BaseVisualizer` and surfaced the active
  physics backend label across all visualizers: a non-interactive "Physics: <backend>" label in the Kit viewport
  menubar in :class:`~isaaclab_visualizers.kit.KitVisualizer`; a "Physics" collapsing section in the ImGui HUD
  panel in :class:`~isaaclab_visualizers.newton.NewtonVisualizer`; a sidebar markdown label in
  :class:`~isaaclab_visualizers.viser.ViserVisualizer`; and a ``TextDocumentView`` strip in the blueprint layout
  of :class:`~isaaclab_visualizers.rerun.RerunVisualizer`. When Newton MJWarp is active,
  :class:`~isaaclab_visualizers.kit.KitVisualizer` also hides the built-in "Simulation / PhysX" viewport menu
  item to avoid a misleading label.
* Added general USD mesh support for Newton/Rerun/Viser visualization markers via
  :func:`newton.usd.get_mesh`. Any :class:`~isaaclab.sim.spawners.UsdFileCfg` marker
  now loads geometry and material properties (color, texture) directly from the USD file,
  replacing the previous fallback that silently skipped unsupported USD paths.
  The hardcoded DexCube textured-box workaround has been removed.
* Added live-plot support to :class:`~isaaclab_visualizers.newton.NewtonVisualizer`,
  :class:`~isaaclab_visualizers.rerun.RerunVisualizer`, and
  :class:`~isaaclab_visualizers.viser.ViserVisualizer` via their native
  ``viewer.log_scalar`` APIs.  All three backends now return ``True`` from
  :meth:`~isaaclab.visualizers.BaseVisualizer.supports_live_plots` and override
  :meth:`~isaaclab.visualizers.BaseVisualizer._render_live_plots` to forward
  manager-term scalars each step.
* Added :meth:`~isaaclab_visualizers.kit.KitVisualizer.add_live_plots` to
  :class:`~isaaclab_visualizers.kit.KitVisualizer`, which creates
  :class:`~isaaclab.ui.widgets.ManagerLiveVisualizer` instances for the omni.ui panel path
  while also populating the general :attr:`_live_plot_sources` list.

Changed
^^^^^^^

* :class:`~isaaclab_visualizers.newton.NewtonVisualizer` now renders live plots in a dedicated
  ``Live Plots`` collapsing-header section (previously a sub-label inside ``IsaacLab Options``);
  plots are visible by default and can be toggled per manager.
* :class:`~isaaclab_visualizers.rerun.RerunVisualizer` now shows per-manager
  :class:`~rerun.blueprint.TimeSeriesView` panels as visible by default (was hidden, causing a
  blank white panel).
* :class:`~isaaclab_visualizers.viser.ViserVisualizer` now renders each scalar as its own
  collapsible folder named after the term, replacing the single shared ``Plots`` folder.  The
  viser server label is now ``Live Plots`` (was ``Isaac Lab Simulation``) and non-functional
  per-manager checkboxes have been removed.

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.

Fixed
^^^^^

* Fixed the contact-arrow origin fallback in the Newton visualizer to match the body-major
  ordering of the PhysX contact-sensor view (one view pattern per body).
* Fixed the Newton viewer silently running headless when no display is available: the implicit
  EGL fallback in :class:`~isaaclab_visualizers.newton.NewtonVisualizer` now prints a warning
  explaining that no window will open and how to enable one.
* Fixed Newton visualization marker cleanup during interpreter shutdown.
* Fixed headless Kit visualizer camera setup when no viewport window is available.


1.1.1 (2026-07-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the ``newton[sim]`` dependency pin of the visualizer extras to Newton
  commit ``c7ae7c7648cd0717df39e5c94b95d5a02c997320`` and added the
  ``newton-usd-schemas`` dependency required by Newton's USD parsing.


1.1.0 (2026-07-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab_visualizers.newton.NewtonVisualizer.render_rgb_array` to access the latest
  Newton viewer framebuffer.
* Added :attr:`~isaaclab_visualizers.newton.NewtonVisualizerCfg.world_spacing`
  to visually separate Newton worlds without changing their simulated poses.

Fixed
^^^^^

* Fixed Newton marker filtering for environment-major marker arrays and aligned marker
  overlays with visual world spacing.


1.0.4 (2026-07-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the ``newton[sim]`` dependency pin to Newton commit
  ``2064e3b79807dcc1679d1eb86ef7efd9ef0f28ee``. Projects that install Newton
  separately should use this commit with ``warp-lang==1.15.0.dev20260626``.


1.0.3 (2026-06-25)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :class:`~isaaclab_visualizers.kit.KitVisualizer` to skip authoring the
  ``omni:scenePartition`` attribute on the viewport camera by default. Set
  ``ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION=1`` to re-enable per-environment
  scene partitioning for the Kit viewport camera.


1.0.2 (2026-06-24)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the visualizer extras' ``newton[sim]`` dependency pin to use Newton
  commit ``79e95bf5571d70a0a46c8eaedc80644531d27368``, including the
  RenderContext triangle-mesh construction fix from `newton-physics/newton#3199
  <https://github.com/newton-physics/newton/pull/3199>`_.


1.0.1 (2026-06-14)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added an explicit ``pyglet>=2.1.6,<3`` dependency for the Newton visualizer
  extra so the OpenGL viewer does not rely on ambient transitive installs.


1.0.0 (2026-06-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the visualizer extras' ``newton[sim]`` dependency pin to use Newton commit
  ``811968bfb7cc7ff4e37b9260a2ba56930a3e605e``.


0.1.6 (2026-06-12)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* :class:`~isaaclab_visualizers.newton.NewtonVisualizer` now skips Newton's
  per-frame active-particle compaction (two device-to-host reads per render)
  when an MPM model's static particle flags are all active, and re-uploads the
  particle color buffer only when the point count grows or the configured color
  changes.


0.1.5 (2026-06-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Newton visualizer configuration options for showing particles and
  setting their color.

Fixed
^^^^^

* Fixed ``set_camera_view`` updates for the Newton visualizer.


0.1.4 (2026-06-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab_visualizers.newton.NewtonVisualizer.set_camera_view` so
  the Newton visualizer follows :meth:`~isaaclab.sim.SimulationContext.set_camera_view`
  camera updates.


0.1.3 (2026-06-06)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the visualizer tiled camera tutorial support to keep generated Kit
  tiled camera views synchronized with their target robots.

Fixed
^^^^^

* Fixed Newton visualizer contact rendering by logging Newton contact buffers
  when available and falling back to scene contact sensors for PhysX-backed
  scenes.
* Fixed Newton visualizer HUD dependency checks by requiring
  ``typing-extensions>=4.15.0`` for the Newton visualizer extra and failing
  integration tests when Newton reports that ``imgui_bundle`` could not be
  imported. Removed the legacy ``setup.py`` for ``isaaclab_visualizers`` now that
  ``pyproject.toml`` carries the package metadata.

* Fixed Rerun and Viser visualizers rendering Newton infinite ground planes too
  small by expanding non-positive plane extents to the same large finite size
  used by Newton GL.

* Fixed Viser visualizer ground-grid flickering by reusing unchanged plane grid
  line segments instead of removing and re-adding them every frame.


0.1.2 (2026-06-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Bumped the ``newton[sim]`` pin used by the visualizer extras from ``v1.2.0`` to ``v1.2.1rc2``.
* Removed the legacy ``setup.py`` packaging entry point now that ``pyproject.toml`` owns the visualizers package metadata.


0.1.1 (2026-06-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Switched the Newton install spec to ``newton[sim]`` in the ``newton``,
  ``rerun``, and ``viser`` extras so the MuJoCo solver dependencies are
  pulled in transitively. Required because pip resolves a git-URL
  requirement once for the URL; a bare ``newton @ git+...`` here would
  shadow the ``[sim]`` extra requested elsewhere.
* Bumped the ``newton[sim]`` pin in the ``[newton]``, ``[rerun]``, and
  ``[viser]`` extras to ``v1.2.0`` (stable) so the pin matches
  :mod:`isaaclab_newton`.
* Changed Rerun and Viser visualizers to avoid opening browser tabs by default and to show browser URLs in the startup logs instead.
* Changed visualizer initialization tables to debug-level logging to reduce default startup log noise.
* Added non-interactive tiled camera image views for Kit and Newton visualizers, with generated per-env cameras or existing Camera sensor support.
* Added clearer Kit visualizer errors when tiled camera views are enabled without camera rendering support.
* Split visualizer integration coverage into separate interactive and tiled camera cases.
* Renamed the Newton visualizer tiled camera control section to ``Tiled Camera View``.

Fixed
^^^^^

* Fixed ``test_visualizer_cartpole_integration::test_cartpole_newton_visualizer_viewergl_rgb_motion``
  returning a fully-black ``ViewerGL.get_frame`` buffer on the Newton 1.2.0rc2
  + warp 1.13 cohort. ``NewtonVisualizer._apply_camera_pose`` was assigning
  ``self._viewer.camera.pos = wp.vec3(*cam_pos)``, but Newton's
  ``Camera.translate()`` adds a ``pyglet.math.Vec3`` delta with ``+=``.
  warp 1.13's strict ``__add__`` rejects ``wp.vec3 + pyglet.math.Vec3``
  with ``TypeError``; the exception was silenced by the visualizer's
  ``try/except``, which prevented ``renderer.render()`` from ever running
  -- so the framebuffer stayed empty and read back as all zeros. The fix
  assigns ``pyglet.math.Vec3`` instead, matching what Newton uses internally.
* Re-enabled ``test_cartpole_newton_visualizer_viewergl_rgb_motion`` after the
  workaround skip in https://github.com/isaac-sim/IsaacLab/pull/5538.
* Updated ``configclass`` imports in :mod:`isaaclab_visualizers.kit`,
  :mod:`isaaclab_visualizers.newton`, :mod:`isaaclab_visualizers.rerun`, and
  :mod:`isaaclab_visualizers.viser` visualizer configs to import from
  :mod:`isaaclab.utils.configclass` directly, matching the lazy-import layout
  introduced in :mod:`isaaclab.utils`.
* Updated ``test_visualizer_cartpole_integration`` to read the tiled camera
  RGB output via the ``.torch`` accessor, matching the Warp-backed camera
  data API.
* Fixed :meth:`~isaaclab_visualizers.kit.KitVisualizer._set_viewport_camera`
  raising ``Boost.Python.ArgumentError: Matrix4d.Transform(Matrix4d, NoneType)``
  during ``sim.reset()`` when ``KitVisualizerCfg.eye`` / ``lookat`` were
  configured. The call was issuing ``ViewportCameraState.set_position_world(...,
  rotate=True)`` on a freshly-initialized viewport camera, which reads
  ``omni:kit:centerOfInterest`` from the camera prim and pipes it through
  ``world_xform.Transform(...)``; on an unauthored COI the attribute getter
  returns ``None`` and the C++ binding rejects it. The position set now uses
  ``rotate=False`` -- the subsequent ``set_target_world(..., rotate=True)``
  authors the COI and rotates the camera to the configured target.
* Added Kit RTX render-product and Newton viewer warm-up steps to reduce
  cold-start visualizer integration test flakes from stale frame captures.
* Fixed Kit visualizer viewport rendering when RTX scene partitioning is enabled.


0.1.0 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Initial version of the :mod:`isaaclab_visualizers` extension, providing
  visualizer backends for Isaac Lab across Kit, Newton, Rerun, and Viser.
