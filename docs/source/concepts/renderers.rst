.. _concepts_renderers:
.. _overview_renderers:

Renderers
=========

Renderers produce camera images for policy observations and synthetic data.
:doc:`Visualizers <visualization>` provide interactive views for inspection and
recording. All renderers implement :class:`~isaaclab.renderers.BaseRenderer`.

Isaac Lab supports two rendering backends; the Newton renderer ray traces with Warp or, on RTX GPUs,
with OptiX (``renderer=newton_optix``). See :ref:`renderer-details` for their execution models,
output coverage, and limitations, and :ref:`camera-supported-annotators` for the output-by-backend
support matrix.

.. important::

   OVRTX is the RTX camera renderer.

.. _renderer-selection:

Choosing a renderer backend
----------------------------

.. grid:: 1 1 2 2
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

.. _renderer-visual-comparison:

Renderer outputs at a glance
----------------------------

Each renderer draws the same scene, camera, lights, and materials: six spheres with mirror-like,
transparent, semi-transparent, matte, glossy, and emissive materials. RGB is animated; the other
outputs are stills from the same run. Newton Warp and OVRTX both use Newton physics.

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
   - **Renderer messages:** The renderer writes its native messages to the log file at
     :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.log_file_path` and prints only fatal messages to the terminal.
     Set :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.log_to_terminal` to ``True`` to print all of them to the
     terminal.
   - **Best for:** RTX image quality without running Isaac Sim.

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
transport. Newton Warp provides a lightweight ray-traced RGB path. OVRTX provides RTX
Minimal mode, which disables indirect lighting and offers three levels of material evaluation:

- **Constant diffuse** uses one constant surface color.
- **Diffuse MDL** is Isaac Lab's stable name for textured diffuse shading.
- **Full MDL** is Isaac Lab's stable name for diffuse, glossy, and emissive material evaluation.

Use the ``apply_render_mode`` and ``apply_minimal_shading_mode`` static methods on
``OVRTXRendererCfg`` to set per-camera render-product attributes.
Import the renderer config and enums from ``isaaclab_ov.renderers``.
Shading levels are ``CONSTANT_DIFFUSE``, ``DIFFUSE_MDL``, and
``FULL_MDL`` (default). These helpers update ``camera_cfg.render_settings``; cameras can retain
one shared renderer while using different execution and shading modes.
Ordinary outputs respect these settings. In Minimal mode, ``rgb`` returns the image produced by
the configured shading mode (``FULL_MDL`` by default).

The ``simple_shading_*`` output names are shortcuts: they override the configured render mode
with Minimal and select their matching shading mode, even when path tracing was configured.
Different simple-shading modes cannot share one camera. OVRTX reads these outputs from Minimal's
LdrColor buffer. A camera requesting RGB alongside a simple-shading output uses Minimal for both.
Other cameras retain their own settings. Without a shortcut, the default execution mode is
real-time path tracing.

OVRTX's ``enable_shadows`` controls Minimal hard shadows (default False); path tracing always
casts shadows. HDR outputs and ISP require path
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

Photo-real rendering
~~~~~~~~~~~~~~~~~~~~

**Photo-real rendering** uses RTX Real-Time Path-Tracing (RTPT) for reflections,
transparency, and lighting. It is a rendering mode, not a preset name. OVRTX runs
it without Kit. See
:ovrtx-docs:`OVRTX Real-Time Path-Tracing <sensors/cameras/render_modes/real_time_path_tracing.rst>`.

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Camera \
      physics=newton_mjwarp renderer=ovrtx presets=rgb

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
<camera-supported-annotators>` before choosing a renderer; for example, OVRTX produces
motion vectors, while Newton Warp does not. The :ref:`renderer visual comparison
<renderer-visual-comparison>` above shows these outputs on the same scene.

.. note::

   Visualization markers are debug overlays provided by visualizers, not camera outputs. Their
   support is independent of the camera renderer: the Newton, Rerun, and Viser visualizers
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
under **Benchmarks**. These camera benchmarks compare Newton Warp ``rgb`` with OVRTX in
:ref:`RTX Minimal <renderer-simplified-rendering>` mode (``simple_shading_full_mdl``), the RTX mode
closest to Newton Warp's direct-lighting RGB. In the release benchmarks, Newton Warp has the highest
throughput.

Per-environment scene partitioning
----------------------------------

OVRTX always partitions multi-environment scenes so tiled camera views render only their own
environment's geometry.

.. warning::

   The OVRTX renderer caps the number of scene partitions at 15625.
   Requesting more than 15625 environments discards
   the additional partitions, and ``rtx.scenedb.plugin`` logs ``SceneDbContext : Maximum
   number of scene partitions (15625) reached. Additional scene partitions will be
   discarded.`` Environments beyond that count then share a partition with another
   environment, so their tiled camera views can show another environment's geometry.
   See :ref:`known-issues-scene-partition-count-cap` for details.

.. _renderers-async-data-flow:

Asynchronous Rendering
----------------------

OVRTX submits camera renders asynchronously, including when attached to OVStage. The first
access to ``camera.data.output`` or ``camera.data.info`` waits for the selected capture and
starts extracting its pixels into the registered buffers. Repeated accesses
reuse the same image and metadata. Camera tensor processors and foveated sampling count as
readers, so they can trigger extraction during a sensor update.

By default, readers get the current capture. Enable
:attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.async_rendering` to read the previous capture
while the current one renders. This delay of one camera capture may span several physics
or control steps. State observations remain current, so training may need to account for
the difference in timing.

For a camera capturing once per environment step, steady-state operation is:

.. code-block:: text

   Current frame:   physics k -> submit image k -> other work -> read image k   -> policy
   Previous frame:  physics k -> submit image k -> other work -> read image k-1 -> policy
                                   |                                           |
                                   +---- image k renders ----------------------+--> physics k+1

The first capture, including after reset, produces a fresh image. In previous-frame mode
the next capture offers that same image once more. A camera retains the current submission
and, in previous-frame mode, its predecessor. If submissions overtake the reader, releasing
a superseded operation can block submission. Its image is skipped without extracting pixels.

Startup may wait during submission to validate the render product layout. On OVStage a
committed ordinal sets the earliest scene state a render can see. The next stage writer
therefore waits for the queued step to consume the scene before changing it. This wait
does not extract camera images.

Each camera owns its pending observations. Reading camera A never changes camera B's pixels or
metadata, even when they share a native render submission. Reset discards that camera's pending
observations. A partial environment reset re-primes the whole tiled camera product, without
invalidating other cameras.

Reading live fields such as ``camera.data.pos_w`` and ``camera.data.intrinsic_matrices`` does
not trigger image extraction. Use the capture metadata when pairing delayed pixels with a
pose or calibration, as in this depth example.

.. code-block:: python

   data = camera.data
   depth = data.output["distance_to_image_plane"]
   capture = data.info["distance_to_image_plane"]["capture"]
   position, orientation = capture["pos_w"], capture["quat_w_world"]
   intrinsics, frame = capture["intrinsic_matrices"], capture["frame"]

The saved ``capture`` dictionary remains unchanged on later captures. If you keep an output
dictionary, buffer or tensor across captures, access ``camera.data.output`` before
reusing it. Reading a cached view directly bypasses the camera's accessors. GPU extraction
is ordered on the reader's current Warp and Torch streams.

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

For RTX renderer settings, see
:doc:`/source/how-to/configure_rendering`.

.. _renderer-camera-batching:

Batching camera renders
-----------------------

:meth:`~isaaclab.renderers.BaseRenderer.render` accepts zero or more capture paths
registered with the same renderer. Prepare the camera poses, intrinsics, and shared scene state before
rendering. Register output buffers and metadata destinations once after creating each capture.
Use ``CameraData.bind_outputs()`` to register the destinations and automatically complete
each observation when a reader accesses its pixels or metadata.
Calling ``renderer.render()`` performs no rendering.

.. code-block:: python

   first_camera_data.bind_outputs(renderer, first_path, first_camera_data.output)
   second_camera_data.bind_outputs(renderer, second_path, second_camera_data.output)

   # Before each submission, snapshot the metadata for renderers with delayed captures.
   renderer.prepare_capture(first_path, first_camera_data, first_frame)
   renderer.prepare_capture(second_path, second_camera_data, second_frame)
   renderer.render(first_path, second_path)
   first_pixels = first_camera_data.output

Pass a single path with ``renderer.render(first_path)`` or unpack a collection with ``renderer.render(*paths)``.
OVRTX steps all registered render products together and advances the requested cameras' observations.
Callers using plain buffers can register and read them directly.

.. code-block:: python

   renderer.set_outputs(path, buffers, output_info=info)
   renderer.render(path)
   # Other work can run here.
   renderer.read_output(path)
   depth = buffers["depth"]

Newton Warp enqueues writes directly into the registered buffers. Work on the same Warp stream
follows those writes automatically, so ``read_output(path)`` has no extra work to do.

With eager sensor updates (``scene.cfg.lazy_sensor_update=False``), ``scene.update()`` advances
sensor clocks in scene order and collects batch-capable sensors. After the loop, the camera
batch implementation prepares the remaining due captures for submission.
:meth:`~isaaclab.renderers.RenderContext.render_into_cameras` groups these requests by renderer
instance and submits each group. Each camera retains its own update period, output buffers
and reset state.

With lazy sensor updates, reading a camera's ``data`` refreshes only that camera's sensor buffers
and capture timestamps. It does not refresh peer camera sensors sharing the renderer.

Core concepts
-------------

- **Use the simulation registry**: Always acquire renderers with a renderer-specific config class through
  ``sim_ctx.get_or_create_backend(OVRTXRendererCfg())``. Do not import or instantiate concrete backend classes
  (e.g. ``OVRTXRenderer``) directly—their names and package locations are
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

- :meth:`~isaaclab.renderers.BaseRenderer.create_render_data` registers a camera capture at a
  caller-supplied absolute path. Use the same path for capture, readout, reset and cleanup.

  .. code-block:: python

     data_path = "/Render/Wrist"
     renderer.create_render_data(spec, data_path=data_path)
     renderer.render(data_path)
     renderer.cleanup(data_path)

Migrating custom camera renderers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Implement ``create_render_data(self, spec, *, data_path: str) -> None``. Store the capture under
the supplied path and reject an occupied path before allocating resources. The path stays valid
until cleanup, including when the backend changes its native tile layout. Camera sensors supply
a unique path for each registration, even when multiple sensors observe the same camera prim.

Accept the keyword-only ``output_info`` mapping in ``set_outputs`` and update it in place with
metadata matching the registered pixels. If reading requires additional work, implement
``read_output(self, render_data: str, camera_data=None) -> None`` to complete only that camera's observation.
Repeated calls must reuse the selected frame. Renderers that already order their writes on
the consuming stream can use the default implementation.

.. note::

   The :class:`~isaaclab.renderers.BaseRenderer` class is under active development and may change without notice.

.. raw:: html

   <span id="see-also"></span>

Where to go next
----------------

- :doc:`/source/concepts/scene_data_providers`: how scene data flows from physics backends to renderers
- :doc:`/source/concepts/visualization` — lightweight visualizer backends for interactive feedback
