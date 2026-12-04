.. _concepts_renderers:
.. _overview_renderers:

Renderers
=========

Renderers produce camera images for policy observations and synthetic data.
:doc:`Visualizers <visualization>` provide interactive views for inspection and
recording. All renderers implement :class:`~isaaclab.renderers.BaseRenderer`.

Isaac Lab supports three rendering backends; the Newton renderer ray traces with Warp or, on RTX GPUs,
with OptiX (``renderer=newton_optix``). See :ref:`renderer-details` for their execution models,
output coverage, and limitations, and :ref:`camera-supported-annotators` for the output-by-backend
support matrix.

.. important::

   OVRTX is the recommended RTX renderer. Isaac RTX is the legacy RTX renderer: it remains available
   for workflows that must run inside Isaac Sim, but new RTX camera work should use OVRTX.

.. _renderer-selection:

Choosing a renderer backend
----------------------------

.. grid:: 1 1 3 3
   :gutter: 2

   .. grid-item-card:: Newton Warp :bdg-info:`Lightweight`

      .. image:: https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/renderers/camera_renderer_newton.webp
         :alt: Six material spheres falling onto a table in Newton Warp RGB output.
         :width: 100%

      Warp ray tracing with direct lighting. Use it when camera throughput and memory matter more than
      material and lighting fidelity.

      ``renderer=newton_warp``

      On RTX GPUs, ``renderer=newton_optix`` traces the same scenes in hardware with OptiX. Install it
      with ``uv sync --inexact --extra optix``. It requires Python 3.12 on Linux x86-64 or Windows x64;
      ARM64 systems, including NVIDIA DGX Spark, are not supported. It does not support particles or
      deformable surfaces.

   .. grid-item-card:: OVRTX :bdg-success:`Recommended`

      .. image:: https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/renderers/camera_renderer_ovrtx.webp
         :alt: Six material spheres falling onto a table in OVRTX RGB output.
         :width: 100%

      Kit-less RTX rendering with path-traced and Minimal modes. Use it for RTX image quality and
      RTX outputs without Isaac Sim.

      ``renderer=ovrtx``

   .. grid-item-card:: Isaac RTX :bdg-warning:`Legacy`

      .. image:: https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/renderers/camera_renderer_isaac_rtx.webp
         :alt: Six material spheres falling onto a table in Isaac RTX RGB output.
         :width: 100%

      RTX rendering inside Isaac Sim. Use it only when the workflow must run in an Isaac Sim
      process.

      ``renderer=isaacsim_rtx``

.. _renderer-visual-comparison:

Renderer outputs at a glance
----------------------------

Each renderer draws the same scene, camera, lights, and materials: six spheres with mirror-like,
transparent, semi-transparent, matte, glossy, and emissive materials. RGB is animated; the other
outputs are stills from the same run. Newton Warp and OVRTX use Newton physics while Isaac RTX uses
PhysX, so sphere poses can differ.

Minimal rows are the ``simple_shading_*`` outputs. Scalar, vector, and label outputs are color-mapped
for display: depth runs from near (purple) to far (red), normals map X, Y, and Z to red, green, and
blue, and motion-vector arrows show sampled image-space motion. Cameras return the raw tensors
described in :ref:`camera-output-types`.

.. include:: _renderer_gallery.rst

.. _renderer-details:

Renderer details
----------------

Open a renderer below for its runtime, physics pairing, output coverage, configuration, and typical
use case.

.. dropdown:: Newton Warp renderer

   - **Runtime and physics:** A lightweight, kit-less Warp ray tracer included in the base install.
     Pairs with Newton, OvPhysX, or Isaac Sim PhysX.
   - **Output coverage:** Produces RGB, albedo, depth, normals, semantic segmentation, and instance
     segmentation with direct lighting. It does not produce motion vectors or RTX material transport.
   - **Configuration:** :class:`~isaaclab_newton.renderers.NewtonWarpRendererCfg`
   - **Best for:** Training workflows where throughput matters more than full RTX fidelity.

.. dropdown:: Newton OptiX renderer

   - **Runtime and physics:** The Newton renderer ray traced in hardware with OptiX on RTX GPUs.
     Install it with ``uv sync --inexact --extra optix`` (Linux x86-64, Linux ARM64, and Windows x64)
     and select it with ``renderer=newton_optix``. Both Isaac Lab container images include it on
     x86-64 and ARM64. Pairs with the same physics backends as Newton Warp. OptiX 9.1 needs
     an NVIDIA driver of the 590 series or newer: with an older driver, importing it fails with
     ``ImportError: Unsupported ABI version``.
   - **Platform limitations:** Requires Python 3.12 and a compatible NVIDIA driver, including on
     NVIDIA DGX Spark. Use ``renderer=newton_warp`` on systems that cannot meet the driver requirement.
   - **Output coverage:** Same outputs and settings as Newton Warp. It does not render particles,
     deformable surfaces, or Gaussian splats, and it ignores ``use_cuda_graph``.
   - **Configuration:** :class:`~isaaclab_newton.renderers.NewtonOptixRendererCfg`
   - **Best for:** Rigid-body camera tasks on RTX GPUs, where it replaces Warp's software BVH traversal
     with hardware ray tracing.

.. dropdown:: OVRTX renderer

   - **Runtime and physics:** Provides kit-less RTX rendering through the ``isaaclab_ov`` extension
     and the ``ovrtx`` |ovrtx_docs_ref| runtime. Pairs with Newton or OvPhysX; it cannot share a
     process with Kit.
   - **Output coverage:** Provides RTX Minimal and photo-real rendering with geometry, motion, and
     label outputs, plus :ref:`asynchronous rendering <renderers-async-data-flow>`.
   - **Configuration:** :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`
   - **Best for:** RTX image quality without running Isaac Sim.

.. dropdown:: Isaac RTX renderer (legacy)

   - **Runtime and physics:** Runs NVIDIA's Omniverse RTX rendering pipeline inside Isaac Sim and
     pairs with Isaac Sim PhysX or Newton.
   - **Output coverage:** Provides RTX Minimal (Isaac Sim 6.0 or later) and photo-real rendering, plus
     the broadest camera-output coverage.
   - **Configuration:** :class:`~isaaclab_isaacsim.renderers.IsaacRtxRendererCfg`
   - **Best for:** Workflows that must run inside Isaac Sim or Kit.

Installing the OVRTX renderer
------------------------------

The OVRTX renderer is provided by the ``isaaclab_ov`` extension. The extension's
source package ships with the core install, but the renderer's ``ovrtx`` runtime
wheel (the `ovrtx <https://github.com/NVIDIA-Omniverse/ovrtx>`_ package, published
on public PyPI) is **not** installed by default. You must request it
explicitly — OVRTX does **not** require Isaac Sim.

Add the ``ovrtx`` extra to the uv environment:

.. code-block:: bash

   # Install the ovrtx runtime wheel on top of an existing install
   uv sync --inexact --extra ovrtx

.. note::

   The ``ov`` extra installs both the OV PhysX and OVRTX runtimes. Use the
   ``ovrtx`` extra to install only the OVRTX runtime. ``--inexact`` preserves
   packages already installed through other extras.

Or install the public ``ovrtx`` package directly from PyPI:

.. isaaclab-ovrtx-install::

Choosing a rendering capability
--------------------------------

Choose simplified rendering for training speed, RTX for realistic lighting, or
additional outputs for geometry and labels. These examples use
``Isaac-Cartpole-Camera``.

.. _renderer-simplified-rendering:

Simplified rendering
~~~~~~~~~~~~~~~~~~~~

Simplified rendering prioritizes throughput and predictable image formation over full light
transport. Newton Warp provides a lightweight ray-traced RGB path. OVRTX and Isaac RTX provide RTX
Minimal mode, which disables indirect lighting and offers three levels of material evaluation:

- **Constant diffuse** uses one constant surface color.
- **Diffuse MDL** is Isaac Lab's stable name for textured diffuse shading.
- **Full MDL** is Isaac Lab's stable name for diffuse, glossy, and emissive material evaluation.

Use the ``apply_render_mode`` and ``apply_minimal_shading_mode`` static methods on
``OVRTXRendererCfg`` or ``IsaacRtxRendererCfg`` to set per-camera render-product attributes.
Import the renderer config and enums from the corresponding backend's ``renderers`` package.
Shading levels are ``CONSTANT_DIFFUSE``, ``DIFFUSE_MDL``, and
``FULL_MDL`` (default). These helpers update ``camera_cfg.render_settings``; cameras can retain
one shared renderer while using different execution and shading modes.
Ordinary outputs respect these settings. In Minimal mode, ``rgb`` returns the image produced by
the configured shading mode (``FULL_MDL`` by default).

The ``simple_shading_*`` output names are shortcuts: they override the configured render mode
with Minimal and select their matching shading mode, even when path tracing was configured.
Different simple-shading modes cannot share one camera. OVRTX reads these outputs from Minimal's
LdrColor buffer; Isaac RTX uses its separate SimpleShadingSD AOV. A camera requesting RGB alongside
a simple-shading output uses Minimal for both. Other cameras and the Kit viewport retain their
own settings. Without a shortcut, the default execution mode is real-time path tracing.

OVRTX's ``enable_shadows`` controls Minimal hard shadows (default False); path tracing always
casts shadows. Isaac RTX retains Kit's Minimal shadow settings. HDR outputs and ISP require path
tracing and cannot be combined with a simple-shading shortcut. See
:doc:`../how-to/configure_rendering` for configuration examples and shortcut precedence.

RTX Minimal uses the first distant light in the scene. See
the :ovrtx-docs:`OVRTX Minimal mode <sensors/cameras/render_modes/minimal.rst>` and
`RTX Minimal renderer <https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_minimal.html>`_
documentation for the renderer-level settings and limitations.

.. tab-set::

   .. tab-item:: Newton Warp RGB

      .. grid:: 1 2 2 2
         :gutter: 2

         .. grid-item::

            .. figure:: https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/renderers/camera_renderer_newton_shadows_disabled.png
               :width: 100%
               :alt: Newton Warp RGB output with directional-light shadows disabled.

               Without shadows (default)

         .. grid-item::

            .. figure:: https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/renderers/camera_renderer_newton_shadows_enabled.png
               :width: 100%
               :alt: Newton Warp RGB output with directional-light shadows enabled.

               With shadows

      Newton Warp is the kit-less choice when a lightweight RGB observation is sufficient.

      .. code-block:: bash

         uv run isaaclab train --rl_library rsl_rl \
            --task Isaac-Cartpole-Camera \
            physics=newton_mjwarp renderer=newton_warp presets=rgb

      Enable directional-light shadows explicitly:

      .. code-block:: bash

         uv run isaaclab train --rl_library rsl_rl \
            --task Isaac-Cartpole-Camera \
            physics=newton_mjwarp renderer=newton_warp presets=rgb \
            env.scene.tiled_camera.renderer_cfg.enable_shadows=true

   .. tab-item:: OVRTX Minimal

      **Constant diffuse**

      .. code-block:: bash

         uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Camera \
            physics=newton_mjwarp renderer=ovrtx presets=simple_shading_constant_diffuse

      **Textured diffuse**

      .. code-block:: bash

         uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Camera \
            physics=newton_mjwarp renderer=ovrtx presets=simple_shading_diffuse_mdl

      **Diffuse, glossy, and emissive material evaluation**

      .. code-block:: bash

         uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Camera \
            physics=newton_mjwarp renderer=ovrtx presets=simple_shading_full_mdl

   .. tab-item:: Isaac RTX Minimal

      **Constant diffuse**

      .. code-block:: bash

         uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Camera \
            physics=isaacsim_physx renderer=isaacsim_rtx presets=simple_shading_constant_diffuse

      **Textured diffuse**

      .. code-block:: bash

         uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Camera \
            physics=isaacsim_physx renderer=isaacsim_rtx presets=simple_shading_diffuse_mdl

      **Diffuse, glossy, and emissive material evaluation**

      .. code-block:: bash

         uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Camera \
            physics=isaacsim_physx renderer=isaacsim_rtx presets=simple_shading_full_mdl

Photo-real rendering
~~~~~~~~~~~~~~~~~~~~

**Photo-real rendering** uses RTX Real-Time Path-Tracing (RTPT) for reflections,
transparency, and lighting. It is a rendering mode, not a preset name. OVRTX runs
it without Kit; Isaac RTX runs it inside Isaac Sim. See
:ovrtx-docs:`OVRTX Real-Time Path-Tracing <sensors/cameras/render_modes/real_time_path_tracing.rst>`
and `Isaac Sim rendering modes
<https://docs.isaacsim.omniverse.nvidia.com/latest/reference_material/rendering_modes.html>`_.

.. tab-set::

   .. tab-item:: OVRTX

      .. code-block:: bash

         uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Camera \
            physics=newton_mjwarp renderer=ovrtx presets=rgb

   .. tab-item:: Isaac RTX

      .. code-block:: bash

         uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Camera \
            physics=isaacsim_physx renderer=isaacsim_rtx presets=rgb

Advanced rendering outputs
~~~~~~~~~~~~~~~~~~~~~~~~~~

Beyond RGB, renderer-produced buffers expose material, geometry, motion, and labeling information:

- **Albedo** isolates the material base color from lighting.
- **Depth** measures optical-axis distance for geometric perception and reconstruction.
- **Normals** encode local surface orientation.
- **Semantic segmentation** groups pixels by class, while **instance segmentation** separates
  individual objects.
- **Motion vectors** encode image-space motion per pixel and require prior-frame history.

Request one or more buffers through :attr:`~isaaclab.sensors.CameraCfg.data_types`. See
:ref:`camera-configuration` for a configuration example and :ref:`camera-output-types` for the
available names, tensor shapes, data types, and meanings. Environment-level ``presets=...``
selectors are task-defined convenience shortcuts, not an exhaustive list of camera outputs.

Output availability differs by backend. Check the :ref:`camera renderer support matrix
<camera-supported-annotators>` before choosing a renderer; for example, OVRTX and Isaac RTX produce
motion vectors, while Newton Warp does not. The :ref:`renderer visual comparison
<renderer-visual-comparison>` above shows these outputs on the same scene.

.. note::

   Visualization markers are debug overlays provided by visualizers, not camera outputs. Their
   support is independent of the camera renderer: the Kit, Newton, Rerun, and Viser visualizers
   support markers, in both OpenGL and RTX rendering for Newton. See
   :doc:`/source/concepts/visualization` for the visualizer support matrix.

.. note::
   **Temporal information for camera-based RL.** Unlike RTX modes with temporal
   anti-aliasing (DLSS, DLAA, TAA), the Newton Warp renderer does not inject
   prior-frame information into the current image. Camera-control tasks that depend
   on velocity-like visual cues should add explicit temporal observations
   (e.g. task-local frame stacking) rather than relying on renderer-specific artifacts.

.. _renderer-performance:

Performance
-----------

The :ref:`environment benchmarks <environment-browser>` report throughput for each physics and
renderer pair. Select a camera task, such as ``Isaac-Cartpole-Camera``, then open the **Release** tab
under **Benchmarks**. These camera benchmarks compare Newton Warp ``rgb`` with OVRTX and Isaac RTX in
:ref:`RTX Minimal <renderer-simplified-rendering>` mode (``simple_shading_full_mdl``), the RTX mode
closest to Newton Warp's direct-lighting RGB. In the release benchmarks, Newton Warp has the highest
throughput, and OVRTX outperforms Isaac RTX.

Per-environment Isaac RTX scene partitioning
---------------------------------------------

The Isaac RTX renderer enables per-environment scene partitioning by default. It assigns
matching scene-partition tokens to each ``/World/envs/env_<index>`` hierarchy and its
camera so tiled views render only that environment's geometry.

Configure the behavior through :class:`~isaaclab_isaacsim.renderers.IsaacRtxRendererCfg`:

.. code-block:: python

   from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg

   renderer_cfg = IsaacRtxRendererCfg(enable_scene_partitioning=False)

Scene partitioning and the all-environment spectator view are separate controls.
:class:`~isaaclab_isaacsim.app.KitLauncher` enables spectator support before RTX startup only
when the Kit viewport is enabled or Kit visualization, recording, livestreaming, or XR
is requested. Regular headless training and camera-sensor runs keep it disabled so
tiled cameras are not exposed to the spectator mode's world-space layout constraints.

``global_settings.show_all_partitions_by_default`` maps to that same process-global RTX
setting; it is not a separate feature. Its default value of ``None`` preserves the
launch-time choice made by :class:`~isaaclab_isaacsim.app.KitLauncher`. An explicit value overrides
that setting when the Isaac RTX renderer is constructed. When enabled, environments must
remain spatially separated because overlapping partition bounds can make content leak into
another environment or disappear. When disabled, the Kit viewport displays only the
selected environment.

This setting does not affect OVRTX, which always partitions multi-environment scenes.

Prims outside the environment hierarchies remain in the shared background partition.
Non-instanced lights inside an environment hierarchy receive its matching scene-partition selector.
Lights inside USD instances do not receive a selector; make their light-containing ancestors
non-instanceable to partition them. Isaac RTX dome backgrounds may remain shared across tiled
views even when selectors match, so use analytic lights for independent per-environment illumination.
Keep a light outside the environment hierarchies to illuminate shared or viewport cameras.
Environment-owned ``PointInstancer`` markers can carry one matching scene-partition
token per instance; markers without that ownership information remain shared.

.. warning::

   The Isaac RTX and OVRTX renderers cap the number of scene partitions at 15625.
   Requesting more than 15625 environments with scene partitioning enabled discards
   the additional partitions, and ``rtx.scenedb.plugin`` logs ``SceneDbContext : Maximum
   number of scene partitions (15625) reached. Additional scene partitions will be
   discarded.`` Environments beyond that count then share a partition with another
   environment, so their tiled camera views can show another environment's geometry.
   See :ref:`known-issues-scene-partition-count-cap` for details.

.. _renderers-async-data-flow:

Asynchronous Rendering
----------------------

:attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.async_rendering` returns a camera's previous capture
while rendering its next image. This allows rendering to overlap simulation and Python work.
The first capture, including after reset, waits for a fresh image. The ovstage path stays synchronous.

Latency is one capture, not necessarily one physics or control step. State observations remain
current, so enabling this option changes the policy's observation timing; training may need to
account for that delay. Physics and policy computation may also use the GPU.

For a camera capturing once per environment step, steady-state operation is:

.. code-block:: text

   Synchronous:   physics k -> submit image k -> wait/read image k -> policy
   Asynchronous:  physics k -> submit image k -> wait/read image k-1 -> policy
                                   |                                 |
                                   +---- image k renders ------------+--> physics k+1

The first image is returned immediately after priming and repeated once on the next capture.

Each camera owns its pending observations. Reading camera A never changes camera B's pixels or
metadata, even when they share a native render submission. Reset discards that camera's pending
observations. A partial environment reset re-primes the whole tiled camera product, without
invalidating other cameras.

Live fields such as ``camera.data.pos_w`` and ``camera.data.intrinsic_matrices`` remain current.
Use the capture metadata when pairing delayed pixels with a pose or calibration, for example
when deprojecting depth:

.. code-block:: python

   data = camera.data
   depth = data.output["distance_to_image_plane"]
   capture = data.info["distance_to_image_plane"]["capture"]
   position, orientation = capture["pos_w"], capture["quat_w_world"]
   intrinsics, frame = capture["intrinsic_matrices"], capture["frame"]

Capture metadata remains unchanged on later captures. Direct renderer callers use
:meth:`~isaaclab.renderers.BaseRenderer.prepare_capture` before submitting a capture and
:meth:`~isaaclab.renderers.BaseRenderer.read_output` to publish it.

SDP fills renderer-owned transform and geometry buffers, including deformable meshes, particles,
and cables. Two buffers alternate per write and are reused only after OVRTX consumes them.
Physics can therefore update its live arrays while the previous capture renders.

Architecture Overview
---------------------

The renderer system consists of:

1. **BaseRenderer** — Abstract base class defining the rendering lifecycle and interface
2. **RendererCfg** — A ``BackendCfg`` subclass; each backend extends it with backend-specific options and declares
   its implementation in ``class_type``
3. **Concrete implementations** — Backend-specific renderers in extension packages
4. **SimulationContext** — Owns renderer instances in its backend registry and shares them across equal configurations
   of the same concrete type through ``get_or_create_backend(renderer_cfg)``.
5. **RenderContext** — Coordinates initialization, stage preparation, scene updates, and material writers using
   a filtered view of the simulation registry. It does not construct, cache, or close renderer instances.

.. code-block:: python

   import isaaclab.sim as sim_utils
   from isaaclab.renderers import BaseRenderer
   from isaaclab_newton.renderers import NewtonWarpRendererCfg

   # Create a Newton Warp renderer (no Isaac Sim required)
   sim_ctx = sim_utils.SimulationContext.instance()
   # Reuse a matching renderer or construct one through instantiate(cfg).
   renderer: BaseRenderer = sim_ctx.get_or_create_backend(NewtonWarpRendererCfg())
   assert isinstance(renderer, BaseRenderer)

For the RTX renderer (requires Isaac Sim):

.. code-block:: python

   import isaaclab.sim as sim_utils
   from isaaclab.renderers import BaseRenderer
   from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg

   # Create an RTX renderer
   sim_ctx = sim_utils.SimulationContext.instance()
   # Reuse a matching renderer or construct one through instantiate(cfg).
   renderer: BaseRenderer = sim_ctx.get_or_create_backend(IsaacRtxRendererCfg())

For RTX renderer settings, see
:doc:`/source/how-to/configure_rendering`.

.. _renderer-camera-batching:

Batching camera renders
-----------------------

:meth:`~isaaclab.renderers.BaseRenderer.render_batch` accepts a sequence of capture paths
registered with the same renderer. Prepare the camera poses, intrinsics, and shared scene state before
rendering, then read each camera's output. An empty sequence performs no rendering.

.. code-block:: python

   sim_ctx.render_context.update_scene_state(sim_ctx.get_physics_step_count())
   dt = sim_ctx.render_context.get_render_dt(renderer)
   renderer.render_batch([first_path, second_path], dt)
   renderer.read_output(first_path, first_camera_data)
   renderer.read_output(second_path, second_camera_data)

``dt`` is the simulated time [s] that the renderer's engine has not rendered yet. It advances the
engine once for the batch, not once per camera.
:meth:`~isaaclab.renderers.RenderContext.update_scene_state` publishes the current physics step to
the render context. :meth:`~isaaclab.renderers.RenderContext.get_render_dt` then returns ``dt``, and
returns zero when another capture already advanced the same engine at this simulated time. A call
without ``dt`` captures at the current engine time.

:meth:`~isaaclab.renderers.BaseRenderer.render` accepts a single capture path and the same ``dt``.
The default ``render_batch()`` implementation calls ``render()`` for each entry. OVRTX steps all
registered render products together and keeps the frames of the requested cameras. ``read_output()``
then copies the frame of a camera into its output buffers.

With eager sensor updates (``scene.cfg.lazy_sensor_update=False``), ``scene.update()`` advances
sensor clocks in scene order and collects batch-capable sensors. After the loop, the camera
batch implementation prepares the remaining due captures for submission.
:meth:`~isaaclab.renderers.RenderContext.capture` groups these requests by renderer
instance, renders each group, and reads its outputs. The context does not retain a pending-camera
queue. Each camera retains its own update period and reset state.

Rendered sensors of any type share this batch through
:meth:`~isaaclab.renderers.RenderContext.capture_sensors`. An OVRTX lidar joins it with its render
product path. Every camera writes its pose before the context steps the renderer, so one step renders
that renderer's cameras and scans the lidars. The sensors do not step the renderer themselves.

With lazy sensor updates, reading a camera's ``data`` refreshes only that camera's sensor buffers
and capture timestamps. It does not refresh peer camera sensors sharing the renderer.

Core concepts
-------------

- **Use the simulation registry**: Always acquire renderers with a renderer-specific config class through
  ``sim_ctx.get_or_create_backend(IsaacRtxRendererCfg())``. Do not import or instantiate concrete backend classes
  (e.g. ``IsaacRtxRenderer``, ``OVRTXRenderer``) directly—their names and package locations are
  implementation details and may change without notice.

- **Lightweight config imports**: Importing a renderer configuration class does not pull in backend-specific
  dependencies. ``class_type`` is resolved lazily when the renderer is constructed, and construction may fail
  if the backend is not installed.

  .. code-block:: python

     import isaaclab.sim as sim_utils
     from isaaclab.renderers import BaseRenderer
     # Lightweight: does not import OVRTX backend dependencies
     from isaaclab_ov.renderers import OVRTXRendererCfg

     # Lazily loads ovrtx when instantiated; may fail if isaaclab_ov / ovrtx is not installed
     sim_ctx = sim_utils.SimulationContext.instance()
     renderer: BaseRenderer = sim_ctx.get_or_create_backend(OVRTXRendererCfg())

- :meth:`~isaaclab.renderers.BaseRenderer.create_render_data` returns an absolute data path for the
  camera capture. Pass that path to subsequent calls on the same renderer, including cleanup.
  The path stays valid when a backend changes its native tile layout.

Migrating custom camera renderers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Return a unique absolute data path string from ``create_render_data(spec)`` for each live
registration, even when two captures share a camera. Accept that path for capture, readout,
reset and cleanup. Each renderer decides how to resolve the path to its resources. The path
stays valid until cleanup, including when the native tile layout changes.

Callers that already pass the registration result back unchanged can continue doing so. During
the transition, Camera forwards a custom renderer's legacy object unchanged and emits a
``FutureWarning``. Built-in renderers also accept their registered legacy objects with a warning,
including in ``OVRTXRenderer.drain_pending_renders``. Replace ``cleanup(None)`` with a guard
that calls ``cleanup(path)`` only after successful registration. Migrate before support for
legacy handles and ``cleanup(None)`` is removed in a subsequent major release.

Accept the ``dt`` argument in ``render(render_data, dt)`` and ``render_batch(render_data, dt)``.
The render context always passes it, so this change has no transition period. ``dt`` is the
simulated time [s] to advance before the capture. A renderer with a scene clock returns its last
accepted submission time from :attr:`~isaaclab.renderers.BaseRenderer.render_time`, the same value
for every renderer sharing an engine. A renderer without a clock keeps the default ``None`` and
ignores ``dt``.

Newton, OVRTX and OVXR generate renderer-local capture identifiers. Isaac RTX uses the USD
path of its Kit ``RenderProduct``. For an XR feed backed by Replicator, return that product path.
The feed can still attach through a legacy handle's ``render_product.path`` during this transition.

.. note::

   The :class:`~isaaclab.renderers.BaseRenderer` class is under active development and may change without notice.

.. raw:: html

   <span id="see-also"></span>

Where to go next
----------------

- :doc:`/source/concepts/scene_data_providers`: how scene data flows from physics backends to renderers
- :doc:`/source/concepts/visualization` — lightweight visualizer backends for interactive feedback
