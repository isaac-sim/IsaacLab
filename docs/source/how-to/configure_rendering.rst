:orphan:

Select and configure a Renderer
===============================

Renderers produce camera-sensor observations. They are distinct from visualizers, which provide
interactive views for people. Select a renderer for the images your policy or data pipeline needs,
then tune only the options that affect that workflow.

Choose a renderer
-----------------

For tasks that advertise renderer presets, choose a compatible physics and renderer pair at launch.
Use ``--task <task-name> --help`` to see the presets a task actually supports; renderer availability
is task-specific.

.. list-table:: Renderer choices
   :header-rows: 1
   :widths: 20 25 30 25

   * - Renderer
     - Choose it when
     - Trade-off
     - Typical command
   * - Newton Warp
     - You need the lowest VRAM use and high camera throughput for Newton training.
     - Lightweight ray tracing; it has a smaller output set and does not provide motion vectors
       or full RTX material transport.
     - ``physics=newton_mjwarp renderer=newton_warp presets=rgb``
   * - Newton OptiX
     - You want Newton Warp's outputs traced with hardware ray tracing on an RTX GPU.
     - Requires the ``optix`` extra; it does not render particles or deformable surfaces.
     - ``physics=newton_mjwarp renderer=newton_optix presets=rgb``
   * - OVRTX
     - You need scalable kit-less RTX rendering and higher visual fidelity.
     - Uses more VRAM than Newton Warp. Choose RTX Minimal outputs when throughput matters more
       than photo-real appearance.
     - ``physics=newton_mjwarp renderer=ovrtx presets=rgb``

For example, start a camera task with the low-VRAM Newton renderer:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl \
      --task Isaac-Cartpole-Camera \
      physics=newton_mjwarp renderer=newton_warp presets=rgb

Switch the same supported task to the higher-fidelity kit-less RTX renderer:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl \
      --task Isaac-Cartpole-Camera \
      physics=newton_mjwarp renderer=ovrtx presets=rgb

The :ref:`renderer details <renderer-details>` and the
:ref:`camera renderer support matrix <camera-supported-annotators>` are the authoritative references
for output availability and runtime requirements. Do not compare the renderer choices through a
camera-count heuristic: measure the complete task and observation configuration you intend to train.

Customize Newton Warp
---------------------

Newton Warp is the throughput-oriented choice. Begin with its defaults, then enable only the image
features that matter to the policy. Shadows, textures, ambient lighting, traversal order, and tile
dimensions are controlled by :class:`~isaaclab_newton.renderers.NewtonWarpRendererCfg`.

For a task with a camera renderer configuration, enable directional-light shadows with an override:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl \
      --task Isaac-Cartpole-Camera \
      physics=newton_mjwarp renderer=newton_warp presets=rgb \
      env.scene.tiled_camera.renderer_cfg.enable_shadows=true

When defining a camera in Python, configure the renderer directly:

.. code-block:: python

   from isaaclab_newton.renderers import NewtonWarpRendererCfg

   renderer_cfg = NewtonWarpRendererCfg(
       enable_textures=True,
       enable_shadows=True,
       render_order="tiled",
   )

Use ``render_order`` and the tile dimensions only after profiling a representative scene; they are
implementation-level throughput controls, not visual-quality settings.

Customize OVRTX
---------------

OVRTX provides RTX Minimal and photo-real paths without Isaac Sim. Use the regular ``rgb`` output
when material appearance, reflections, transparency, or the broader RTX output set matter. For
training that only needs simplified color, select a ``simple_shading_*`` preset instead:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl \
      --task Isaac-Cartpole-Camera \
      physics=newton_mjwarp renderer=ovrtx \
      presets=simple_shading_diffuse_mdl

When all declared OVRTX outputs can use Minimal, the engine skips allocating path-tracing
resources at startup. A lidar, an XR session, or a renderer without a declared camera keeps
all modes available. Declare every camera before launch. A later camera cannot request
path tracing if the engine started with only Minimal available.
A later simulation in the same process can use other modes after the earlier one closes.
See OVRTX's :ovrtx-docs:`startup render mode availability <core/renderer_configuration.rst#startup-render-mode-availability>`
for the native rules.

In RTX Minimal mode, :class:`~isaaclab_ov.renderers.OVRTXRendererCfg.enable_shadows` controls
directional-light shadow rays. They improve visual faithfulness but cost render time. Path-traced
OVRTX outputs always cast shadows, so this option does not affect regular ``rgb`` or other AOVs.

.. code-block:: python

   from isaaclab_ov.renderers import OVRTXRendererCfg

   renderer_cfg = OVRTXRendererCfg(enable_shadows=True)

RTX render modes
~~~~~~~~~~~~~~~~

OVRTX selects a mode for each camera from the outputs the renderer must supply, including
tensor processor inputs. For example, a camera requesting only depth uses Minimal with
color shading disabled. Adding RGB selects real-time path tracing to preserve lighting.
Newton Warp accepts the same camera outputs without any RTX settings.

.. code-block:: python

   from isaaclab.sensors import CameraCfg
   from isaaclab_ov.renderers import OVRTXRendererCfg

   camera_cfg = CameraCfg(width=640, height=480, data_types=["depth"], renderer_cfg=OVRTXRendererCfg())

Cameras sharing a renderer can override their own render modes independently. For example,
request Minimal explicitly to trade path-traced lighting for faster RGB rendering.

.. code-block:: python

   from isaaclab_ov.renderers import RtxMinimalShadingMode, RtxRenderMode, RtxRenderSettingsCfg

   camera_cfg = CameraCfg(
       width=640,
       height=480,
       data_types=["rgb", "depth"],
       renderer_cfg=OVRTXRendererCfg(enable_shadows=True),
       render_settings=RtxRenderSettingsCfg(
           render_mode=RtxRenderMode.MINIMAL,
           shading_mode=RtxMinimalShadingMode.DIFFUSE_MDL,
       ),
   )

Omit ``render_settings`` for automatic selection. Newton Warp and OptiX ignore RTX overrides,
so the same camera declaration works with a renderer preset when all backends support the requested outputs.

In Minimal mode, ``rgb`` returns the image produced by the selected shading level. ``CONSTANT_DIFFUSE`` uses
constant diffuse shading, ``DIFFUSE_MDL`` evaluates textured diffuse materials, and ``FULL_MDL``
evaluates full MDL materials (the default).

Set path-tracing options directly, for example ``RtxRenderSettingsCfg(quality=100, samples_per_pixel=4)``.
Use ``attributes`` for USD settings without a typed field. Isaac Lab 3.3 will remove support for legacy
dictionaries of USD attribute names and type-value pairs in camera and Newton viewer constructors.
Migrate these dictionaries to ``RtxRenderSettingsCfg`` before upgrading.

Simple-shading output shortcuts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``simple_shading_*`` camera outputs are a deliberate exception to configuration-driven mode
selection. They override **both** mode attributes in that camera's ``render_settings``:

* ``simple_shading_constant_diffuse`` selects Minimal and ``RtxMinimalShadingMode.CONSTANT_DIFFUSE``.
* ``simple_shading_diffuse_mdl`` selects Minimal and ``RtxMinimalShadingMode.DIFFUSE_MDL``.
* ``simple_shading_full_mdl`` selects Minimal and ``RtxMinimalShadingMode.FULL_MDL``.

For example, requesting ``simple_shading_diffuse_mdl`` from a camera configured for real-time
path tracing with full MDL still renders in Minimal mode with diffuse MDL. The shortcut changes
the effective render-product settings; it does not mutate the camera configuration object.
Requesting different simple-shading modes from the same camera is rejected; use separate cameras.

OVRTX reads these outputs from Minimal's ``LdrColor`` buffer. RGB and a simple-shading output can
share a camera, but that camera uses Minimal mode for both. Use a separate path-tracing camera when full path-traced RGB is needed.

HDR outputs and ISP require path tracing. They cannot be combined with a simple-shading shortcut,
because the shortcut always selects Minimal. Remove the shortcut and configure path tracing for
HDR or ISP, or request a non-HDR output instead.

RTX Minimal uses the first ``DistantLight`` prim, ignores ``DomeLight`` prims, and may use
configured ambient lighting. OVRTX's ``enable_shadows`` (default False) controls hard shadows
for all outputs in Minimal mode, including RGB. OVRTX path tracing always casts shadows.

Render a foveated camera
------------------------

The experimental :doc:`foveated camera </source/experimental-features/foveated_camera>` (``fovi`` extra) uses the
same renderer configurations as a regular camera.
