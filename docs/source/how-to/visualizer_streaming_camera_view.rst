:orphan:

.. _how-to-visualizer-streaming-camera-view:

Streaming a camera view in a visualizer
=======================================

.. currentmodule:: isaaclab

This guide shows how to show ground-truth camera frames from many environments in one live
panel of a visualizer, and how to add a view that follows a robot (see :ref:`how-to-visualizer-tracking-cameras`).
For how the view works and which visualizers support it, see :ref:`visualization-streaming-camera-view`.


Sharing a view with recording
-----------------------------

``ImageViewCfg`` selects pixels independently of their destination. A scene sensor name binds
an existing camera; its renderer and capture cadence remain owned by the scene. ``WindowCfg``
controls presentation independently through ``VisualizerCfg.window``. ``VisualizerCfg.view`` and
``VideoRecorderCfg.source`` can consume the same selection:

.. code-block:: python

   from isaaclab.envs import VideoRecorderCfg
   from isaaclab.visualizers import ImageViewCfg, VisualizerCfg, WindowCfg

   from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

   view = ImageViewCfg(source="front_camera", envs=(0, 2), channels=("rgb", "depth"))
   env_cfg.sim.visualizer_cfgs = VisualizerCfg(
       view=view, window=WindowCfg(size=(1280, 720)), backend=MultiBackendVisualizerCfg(),
   )
   env_cfg.video_recorders = [VideoRecorderCfg(source=view, output_dir="videos")]

Use ``--viz newton`` to display the window.
Omit ``--viz`` for recording alone. The scene must declare ``front_camera`` with both requested outputs.
The view preserves environment order and native tile dimensions, placing channels beside each other.
``channels`` selects existing outputs; ``depth_range`` only maps depth values to display colors.
Neither changes the source camera's outputs, measurements, or clipping planes.
``CameraCfg.width`` and ``height`` set sensor resolution. ``WindowCfg.size`` sets the initial window
dimensions; the window scales the composed image for display. Resizing a sensor's window leaves both
sensor and composed-image storage unchanged. The recorder encodes the native composed image.
Only encoding downloads pixels; display uses the device image. Invalid recording sources or channel
selections raise errors when the recorder binds its source after simulation reset; they do not silently
disable recording. Subsequent frames use the bound capture function without looking up the producer again.

Reusing the same ``ImageViewCfg`` shares one runtime frame within a simulation, including through
copies of the enclosing configuration. Use ``isaaclab.utils.replace(view, ...)`` for an independent
selection. Reading the shared view twice in one physics step reuses its frame and sensor acquisition.
Changing the view's selection rebuilds composition state; captured composition graphs must then be
recreated. This does not resize the sensor's render product.

A perspective declaration is displayed by the Newton window's own free camera:

.. code-block:: python

   from isaaclab.visualizers import PerspectiveCameraCfg, VisualizerCfg

   view = ImageViewCfg(source=PerspectiveCameraCfg(eye=(4.0, -4.0, 3.0)))
   env_cfg.sim.visualizer_cfgs = VisualizerCfg(
       view=view, window=WindowCfg(size=(960, 540)), backend=MultiBackendVisualizerCfg(),
   )
   env_cfg.video_recorders = [VideoRecorderCfg(source=view)]

Select ``visualizer=newton`` at the task entry point. With OpenGL rendering, perspective images follow the window
framebuffer dimensions. With RTX rendering, they keep the initial ``WindowCfg.size`` and resizing the window
scales the image.
The recorder reads the completed native render without requesting a second render for that step.
Perspective views currently provide one RGB image, so keep ``envs=(0,)`` and ``channels=("rgb",)``.
A recorded perspective view requires exactly one configured rendering visualizer. In headless runs,
the launcher retains that producer without opening a window; recording a sensor view needs no visualizer.

``VisualizerCfg.view`` is supported by the Newton visualizer. Existing ``cameras`` and
``streaming_*`` configurations and CLI recording source strings remain supported; they are translated
at initialization. Use ``view`` instead of combining it with legacy camera selection fields.

Quick Start
-----------

Run the ``run_tiled_camera_visualizer.py`` script in ``IsaacLab/scripts/tutorials/07_visualizers``:

.. tab-set::
   :sync-group: os

   .. tab-item:: :icon:`fa-brands fa-linux` Linux
      :sync: linux

      .. code-block:: bash

         uv run --extra ov python scripts/tutorials/07_visualizers/run_tiled_camera_visualizer.py \
             --task Isaac-Velocity-Rough-AnymalD --num_envs 256 --viz newton_rtx

   .. tab-item:: :icon:`fa-brands fa-windows` Windows
      :sync: windows

      .. code-block:: batch

         uv run --extra ov python scripts/tutorials/07_visualizers/run_tiled_camera_visualizer.py ^
             --task Isaac-Velocity-Rough-AnymalD --num_envs 256 --viz newton_rtx

.. dropdown:: Code for run_tiled_camera_visualizer.py
   :icon: code

   .. literalinclude:: ../../../scripts/tutorials/07_visualizers/run_tiled_camera_visualizer.py
      :language: python
      :linenos:

See `Examples`_ below for the two ways to run the script. For the ``VisualizerCfg`` fields that
customize streaming, see `Configuration`_, `Display sources`_, and `Troubleshooting`_.


.. raw:: html

   <style>
   .viz-cap { text-align:center; font-style:italic; margin-top:0.4em; font-size:0.9em; }
   </style>

Choose and control displayed views
----------------------------------

**Kit** launches the streaming view as a separate **Streaming View** viewport, selectable from
the Viewport tabs; it can also be placed side by side with the default interactive viewport
for dual monitoring.

The **Newton** visualizer has a **Camera Source** selector in the **Controls** tab. Selecting a scene camera displays
its tiled output in the main viewport instead of rendering a perspective view behind it.
Selecting a perspective camera restores interactive scene rendering and picking.
A tracking camera is listed as **Tracking Camera**; see :ref:`how-to-visualizer-tracking-cameras`.

Without an explicit ``cameras`` list, Newton starts in perspective and offers scene cameras
that provide every requested ``streaming_gt_types`` channel. An explicit
``streaming_sensor_prim_path`` starts with that scene camera selected. For example, set
``streaming_gt_types=("depth",)`` to offer depth-only cameras. The RGB view accepts RGB or RGBA
outputs; the display uses opaque alpha. No images are captured to
build the selector. Explicitly configured scene-camera choices must support the requested channels;
incompatible choices raise a configuration error during initialization, including inactive choices.

A **Renderer** selector switches the main perspective view between OpenGL and RTX when the scene has the OVRTX
viewer camera. It is off by default; launch with ``--viz newton_rtx`` or set ``NewtonGLBackendCfg.rtx_camera=True`` to add it (``ovrtx`` installed, physics
not PhysX), otherwise the selector is greyed out. Set ``NewtonGLBackendCfg.initial_renderer="rtx"`` to start in RTX. The RTX view follows the OpenGL camera pose and
renders only while selected.

Use ``cameras`` to declare a list of selectable views; the first starts active:

.. code-block:: python

   from isaaclab.visualizers import PerspectiveCameraCfg, SceneCameraCfg, VisualizerCfg

   from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

   viewer_cfg = VisualizerCfg(
       cameras=[
           SceneCameraCfg(prim_path="{ENV_REGEX_NS}/Robot/FrontCamera"),
           SceneCameraCfg(prim_path="{ENV_REGEX_NS}/Robot/BackCamera"),
           PerspectiveCameraCfg(eye=(4.0, -4.0, 3.0)),
       ],
       streaming_envs=list(range(16)),
       backend=MultiBackendVisualizerCfg(),
   )

The ``cameras`` field is shared across visualizers. Kit, Rerun, and Viser use the first scene
camera for their image panel; Newton provides the source dropdown shown above.
``SceneCameraCfg`` selects an existing sensor; ``PerspectiveCameraCfg`` configures the viewer's
interactive camera. Newton retains its native perspective camera, and ``launch_simulation(env_cfg, ...)``
adds the OVRTX viewer ``CameraCfg`` to the scene before any scene objects are constructed. The RTX view keeps
its render resolution fixed at the initial ``WindowCfg.size``; resizing its window scales the displayed image.
Sensor resolution remains controlled by ``CameraCfg``. Window resizing does not reallocate sensor or RTX
perspective image buffers. OpenGL perspective images follow the framebuffer dimensions.
Newton windows present at up to ``WindowCfg.fps`` (30 by default), measured in wall-clock time.
Changing the simulation timestep does not change that limit. Headless on-demand capture is
independent of the window update rate; Kit uses its application's update cadence.

The Newton window displays ordinary camera output, including RTX. Equal ``OVRTXRendererCfg``
configurations share one renderer and its scene. ``NewtonGLBackendCfg.rtx_renderer_cfg`` selects
the renderer of the viewer camera; explicitly selected scene cameras retain their own renderer. Newton's ``ViewerRTX`` and its borrowed-stage interface are not used.
``isaaclab_ov.stage.OvstageBackend`` remains available for downstream consumers that need an
independent native stage. Its ``populate(usda)`` method imports an exported USD scene and applies
the prepared clone operations.

The camera owns pose, calibration, image buffers, capture, and cleanup. Window navigation calls
``Camera.set_world_poses`` and ``Camera.set_intrinsic_matrices``; image reads use ``Camera.data``.
There is no separate perspective rendering entry point. No default lights are added: scenes
without authored lights remain unlit. Closing a window leaves its scene camera and renderer alive.

Scripts without an ``InteractiveSceneCfg`` use ``ReplicateSession`` to declare their scene before
spawning assets and cameras, including for a single environment:

.. code-block:: python

   from isaaclab.app import launch_simulation
   from isaaclab.assets import AssetBaseCfg
   from isaaclab.cloner import ReplicateSession
   from isaaclab.sensors import CameraCfg
   from isaaclab.sim import CuboidCfg, DomeLightCfg, PinholeCameraCfg, SimulationCfg, SimulationContext
   from isaaclab.utils import instantiate
   from isaaclab.visualizers import SceneCameraCfg, VisualizerCfg
   from isaaclab_ov.renderers import OVRTXRendererCfg
   from isaaclab_visualizers.newton import NewtonGLBackendCfg

   camera_cfg = CameraCfg(
       prim_path="/World/PerspectiveCamera", width=960, height=540,
       spawn=PinholeCameraCfg(focal_length=12.0), renderer_cfg=OVRTXRendererCfg(),
       offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 5.0), convention="opengl"),
       render_settings={"omni:rtx:quality": ("Int", 0)},
   )
   sim_cfg = SimulationCfg(
       visualizer_cfgs=[
           VisualizerCfg(
               cameras=[SceneCameraCfg(prim_path=camera_cfg.prim_path)], backend=NewtonGLBackendCfg()
           )
       ]
   )
   target_cfg = AssetBaseCfg(prim_path="/World/Target", spawn=CuboidCfg(size=(1.0, 1.0, 1.0)))
   light_cfg = AssetBaseCfg(prim_path="/World/Light", spawn=DomeLightCfg(intensity=1000.0))
   with launch_simulation(sim_cfg, {"physics": "ovphysx", "visualizer": ["newton"]}):
       sim = SimulationContext(sim_cfg)
       with ReplicateSession((target_cfg, light_cfg, camera_cfg), num_clones=1, env_spacing=0.0):
           instantiate(target_cfg)
           instantiate(light_cfg)
           camera = instantiate(camera_cfg)
       sim.reset()
       while sim.is_running():
           sim.step()
           camera.update(sim.get_physics_dt())

The script retains the camera and advances its sensor timing, just as it does for other directly
spawned sensors. ``SceneCameraCfg`` discovers it by prim path without an ``InteractiveScene``.

Display layout and channel mappings are compiled when the source, selection, resolution, or
color settings change. Composition writes into reusable device RGBA storage. Newton and Kit present CUDA images without downloading pixels. Recording through
``render_tiled_rgb_array()`` and the Rerun/Viser transports explicitly read back the composed
image. The GPU API, ``render_tiled_rgba_array()``, returns borrowed storage that is reused on the next
composition; consumers must copy it if they need to retain a frame.

Both scene cameras must already be declared as ``CameraCfg`` entries in the scene. Keyboard
and mouse navigation moves the selected sensor's copies by the same camera-local translation
and rotation across all environments, including copies not displayed. It does not move other
camera choices. These are real sensor pose changes, so policies and other viewers using that
sensor observe the new viewpoint too. Navigation reads the live sensor pose, including parent-body
motion, independently of ``CameraCfg.update_latest_camera_pose``. Pausing rendering freezes the
displayed image and sensor navigation; pausing training alone does not.

With ``InteractiveSceneCfg.lazy_sensor_update=True``, the viewer reads only the selected camera.
Unselected cameras are still allocated and may render if another consumer reads them or the
scene uses eager sensor updates. ``streaming_envs`` selects displayed tiles, not capture work.


.. _how-to-visualizer-tracking-cameras:

Tracking cameras that follow a robot
------------------------------------

A ``TrackingCameraCfg`` frames an environment or follows an asset in it. Its ``eye`` and ``lookat`` are
offsets [m] from the environment origin, or from the tracked asset, so it frames the robot wherever the scene puts
it. In the OpenGL renderer the visualizer renders it from its own camera, so nothing is added to the scene and the view
keeps the viewport's markers and shadows. In RTX the window follows it by moving the OVRTX viewer camera, which is a
camera in the scene, and OpenGL shadows do not apply.

.. code-block:: python

   from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

   env_cfg.sim.visualizer_cfgs = VisualizerCfg(
       cameras=[
           TrackingCameraCfg(
               eye=(1.8, -3.0, 1.1),
               lookat=(0.15, 0.0, 0.0),
               track_path="robot",
               follow_heading=True,
               heading_smoothing_time_constant=0.2,
           )
       ],
   )

* ``env_index``: the environment to frame or follow; defaults to the middle one.
* ``track_path``: a scene asset (``"robot"``) or one of its bodies (``"robot/base"``). Without it, the view stays
  fixed in the environment.
* ``follow_heading``: rotate the offsets with the asset's yaw, keeping the horizon level.
  ``heading_smoothing_time_constant`` [s] damps rapid turns.

A free view at the visualizer's own ``eye`` and ``lookat`` is added before the first tracking camera, so the
interactive camera stays free.

* **Newton:** **Camera Source** lists the tracking camera as **Tracking Camera** beside **Perspective**, and the
  window follows it in both the OpenGL and RTX renderers. A **Tracking Camera** group edits its environment, asset,
  body, eye, look-at, focal length and heading settings while it runs; **Reset to Task Default** restores the
  declaration. Record it with ``--video viz:newton:tracking``, whichever view the window shows. Plain
  ``--video viz:newton`` records whichever renderer the window shows.
* **Kit**, **Viser** and **Rerun** ignore tracking cameras.


Examples
--------

Running ``run_tiled_camera_visualizer.py`` demonstrates two ways to use the streaming camera
view:

- scene-declared cameras attached to AnymalD robot bases, shown in the Kit visualizer
- streaming from existing wrist-mounted robot cameras, shown in the Newton visualizer


Example 1: Following AnymalD Robots
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. tab-set::
   :sync-group: os

   .. tab-item:: :icon:`fa-brands fa-linux` Linux
      :sync: linux

      .. code-block:: bash

         uv run --extra ov python scripts/tutorials/07_visualizers/run_tiled_camera_visualizer.py \
             --task Isaac-Velocity-Rough-AnymalD --num_envs 256 --viz newton_rtx

   .. tab-item:: :icon:`fa-brands fa-windows` Windows
      :sync: windows

      .. code-block:: batch

         uv run --extra ov python scripts/tutorials/07_visualizers/run_tiled_camera_visualizer.py ^
             --task Isaac-Velocity-Rough-AnymalD --num_envs 256 --viz newton_rtx

The script adds a ``CameraCfg`` beneath each robot's base before constructing the environment.
Its offset defines the view relative to the base, so the camera follows the robot through the
normal sensor lifecycle. Of the 256 environments, 12 are sampled for display.

.. raw:: html

   <video autoplay loop muted playsinline controls preload="auto" style="width:100%; display:block;">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/visualizers/streaming_kit_anymal_interactive.mp4" type="video/mp4">
   </video>
   <p class="viz-cap">Kit visualizer: interactive viewport</p>
   <video autoplay loop muted playsinline controls preload="auto" style="width:100%; display:block; margin-top:1em;">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/visualizers/streaming_kit_anymal_tiled.mp4" type="video/mp4">
   </video>
   <p class="viz-cap">Kit visualizer: streaming camera view</p>


Example 2: Streaming from Robot-Mounted Cameras
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. tab-set::
   :sync-group: os

   .. tab-item:: :icon:`fa-brands fa-linux` Linux
      :sync: linux

      .. code-block:: bash

         uv run --extra teleop python scripts/tutorials/07_visualizers/run_tiled_camera_visualizer.py \
             --task IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor --num_envs 25 --viz newton

   .. tab-item:: :icon:`fa-brands fa-windows` Windows
      :sync: windows

      .. code-block:: batch

         uv run --extra teleop python scripts/tutorials/07_visualizers/run_tiled_camera_visualizer.py ^
             --task IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor --num_envs 25 --viz newton

The Galbot cube-stacking environment ships with wrist-mounted cameras giving an egocentric
view of the gripper, table, and cubes. The script streams from the scene's first ``CameraCfg``,
the right wrist camera at ``/World/envs/env_.*/Robot/right_arm_camera_sim_view_frame/right_camera``;
edit the script's ``cameras=[SceneCameraCfg(...)]`` selection to show a different camera. Of the
25 environments, 12 camera feeds are shown by default.

.. raw:: html

   <video autoplay loop muted playsinline controls preload="auto" style="width:100%; display:block;">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/visualizers/streaming_newton_galbot_interactive.mp4" type="video/mp4">
   </video>
   <p class="viz-cap">Newton visualizer: interactive viewport</p>
   <video autoplay loop muted playsinline controls preload="auto" style="width:100%; display:block; margin-top:1em;">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/visualizers/streaming_newton_galbot_tiled.mp4" type="video/mp4">
   </video>
   <p class="viz-cap">Newton visualizer: streaming camera view</p>


Configuration
-------------

Declare camera resolution, pose, renderer, and output types on ``CameraCfg`` in the scene.
Then choose what to display in ``VisualizerCfg``:

* ``cameras=[SceneCameraCfg(prim_path=...)]`` selects a scene camera; ``view=ImageViewCfg(source="name")``
  selects a named sensor and its image layout.
* For other viewers, ``streaming_sensor_prim_path`` selects a scene :class:`~isaaclab.sensors.Camera` by its configured
  prim path. The ``{ENV_REGEX_NS}`` macro uses the scene's environment template.
  If omitted, Newton starts in perspective mode and offers compatible scene cameras
  in the Camera Source dropdown. Kit and web viewers select the first compatible scene camera;
  without one, their panel stays empty.
* ``streaming_envs`` controls how many environment tiles are shown. Pass an ``int`` to randomly
  sample that many environments, or a ``list[int]`` to pin specific environment indices.
* ``streaming_gt_types`` selects which ground-truth types are shown, e.g.
  ``["rgb", "depth", "segmentation", "normals"]``.
* ``streaming_depth_min`` / ``streaming_depth_max`` set the depth colormap range in metres.

Image layouts and color tables are prepared when the selection or layout changes. Colorization and
tiling run on the source device and reuse the output buffer. Kit presents CUDA images directly;
recording and web consumers read back the composed RGB image through ``render_tiled_rgb_array()``.


Display sources
---------------

``VisualizerCfg.cameras`` accepts ``PerspectiveCameraCfg`` for the interactive view and
``SceneCameraCfg(prim_path=...)`` for a camera sensor already declared in the scene.
Newton provides a source dropdown; Kit, Rerun, and Viser use the first scene source
in their camera panel. Every explicit scene source must provide the requested
``streaming_gt_types`` channels.


Troubleshooting
---------------

``--video viz:newton:streaming_view`` records the selected scene-camera tiles, not a network
stream. Without ``--viz``, capture runs on demand without opening a window. Adding ``--viz newton``
displays the visualizer; it is not required to advance recorded frames. A new physics step refreshes
the image, while repeated captures within the same step reuse it.

* If a view reports no matching camera, declare a ``CameraCfg`` in the scene and select it
  with ``cameras=[SceneCameraCfg(prim_path=...)]`` or ``view=ImageViewCfg(source="name")``.
* Each ``streaming_gt_types`` entry must have a corresponding output in the selected
  camera's ``data_types``; ``rgba`` also satisfies an ``rgb`` request. Automatically offered
  cameras support every requested channel. Explicitly selecting an incompatible camera raises an error.
* If the depth panel shows a flat color, adjust ``streaming_depth_min`` and
  ``streaming_depth_max`` to bracket the expected depth range in your scene.
* If the view is too expensive, reduce ``streaming_envs``, ``--num_envs``, or the camera
  resolution.


Migrating from generated cameras
--------------------------------

Visualizers no longer create or destroy camera sensors. Replace
``streaming_cam_target_prim_path``, ``streaming_cam_eye``, and ``streaming_cam_renderer_cfg``
with a scene ``CameraCfg``: place its ``prim_path`` under the desired parent, set its
``offset``, and supply ``renderer_cfg`` there. Select that camera through
``cameras=[SceneCameraCfg(...)]``. This puts the camera
in the clone plan and the normal sensor initialization, update, and teardown lifecycle.
The full option mapping is in the
:doc:`3.0 migration guide </source/isaaclab/migrating>`.

Closing a visualizer does not affect the camera or other visualizers reading it.
``streaming_envs`` selects displayed tiles, not camera allocation or capture resolution.


See also
--------

* :ref:`visualization-streaming-camera-view`: how the streaming view works and which visualizers support it
* :doc:`/source/concepts/visualization`: visualizer configuration and UI controls
* :doc:`/source/how-to/record_video`: recording the streaming view to video
* :doc:`/source/how-to/configure_rendering`: customizing RTX rendering settings
