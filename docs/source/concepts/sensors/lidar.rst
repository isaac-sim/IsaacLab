.. _concepts_sensors_lidar:

OvRTX LiDAR
===========

``OVRTXLidar`` is an Isaac Lab :class:`~isaaclab.sensors.SensorBase` that measures a point cloud.
Core defines the common ``LidarCfg`` and ``LidarData`` types. The concrete ``OVRTXLidarCfg``
selects the sensor implementation and describes the firing pattern for the OvRTX renderer.

Each cloned environment gets an ``OmniLidar`` prim by default. At capture time the sensor composes
its offset with its parent's world pose. OvRTX renders the prims for that sensor as tiles of
one render product and returns a point cloud with one row of returns per environment.

Configure a scan
----------------

Add an ``OVRTXLidarCfg`` field to an interactive scene configuration. This example places a
sensor three meters above each environment origin and fires two rays per scan.

.. code-block:: python

   from isaaclab_ov.renderers import OVRTXLidarCfg

   from isaaclab.scene import InteractiveSceneCfg
   from isaaclab.utils import configclass


   @configclass
   class SceneCfg(InteractiveSceneCfg):
       lidar = OVRTXLidarCfg(
           prim_path="{ENV_REGEX_NS}/Lidar",
           offset=OVRTXLidarCfg.OffsetCfg(pos=(0.0, 0.0, 3.0)),
           scan_type="solidState",
           azimuth_deg=[0.0, 1.0],
           elevation_deg=[0.0, 0.0],
           fire_time_ns=[0, 0],
           channel_id=[0, 1],
           max_returns=1,
       )

Each index in the four firing-pattern lists describes one ray. Supply equally long,
nonempty lists of azimuths, elevations, firing times within the tick, and channel IDs.
A solid-state scan fires the pattern once. The default rotary scan repeats it across the
azimuth window in steps of ``rot_pattern_firing_res_deg``. Use ``cfg.num_rays()`` to get the
number of output slots per environment, including multiple returns and any tiled subsampling.

The default renderer configuration sets ``motion_bvh="auto"``. If you supply an explicit
:class:`~isaaclab_ov.renderers.OVRTXRendererCfg`, set ``motion_bvh`` to ``"auto"`` or ``"enable"``.

Read the point cloud
--------------------

In a standalone simulation loop, advance physics and the scene's sensor clocks before reading
the measurement. Reading ``data`` captures the scan when it is due. The default
``update_period=0.0`` makes the sensor due every physics step. Reads before the next capture is due
return cached data. The timing settings below apply when the sensor clocks advance and data is read
each step; a forced update can capture before the period expires.

.. code-block:: python

   sim.step()
   scene.update(sim.get_physics_dt())

   data = scene["lidar"].data
   points = data.points.torch        # (num_envs, num_slots, 3)
   intensity = data.intensity.torch  # (num_envs, num_slots)
   valid = data.valid.torch          # (num_envs, num_slots)

   # Select hits from environment zero, keeping points and intensities aligned.
   xyz = points[0, valid[0]]
   signal = intensity[0, valid[0]]

Points are Cartesian XYZ coordinates in meters, including when OvRTX supplies spherical
returns (``elements_coords_type="SPHERICAL"``). The default frame is the sensor frame. Set
``output_frame_of_reference="WORLD"`` for world coordinates. Tiled capture requires
``include_invalid_points=True`` (the default). A missed return keeps its slot,
has non-finite coordinates and zero intensity, and has ``valid=False``. The buffers live on
the simulation device. Use ``.warp`` for a Warp view, or clone the Torch view to retain a scan
across subsequent updates.

The scene key selects the sensor and the first tensor index selects the environment. To use
front and rear sensors on one robot, declare two fields with distinct prim paths and read
``scene["front_lidar"].data`` and ``scene["rear_lidar"].data`` independently.
Calling ``scene["front_lidar"].reset(env_ids=[0])`` clears that sensor's returns for
environment zero and preserves the other environments' returns.

Capture period, scan rate, and instant mode
------------------------------------------------------------

The three settings answer different questions:

* ``update_period`` is the interval in simulation seconds at which Isaac Lab makes a capture due.
  Zero uses every physics step; it does not enable instant mode.
* ``frame_rate`` is the renderer's scan frequency in Hz. The default ``None`` derives it from the
  capture interval: ``1 / update_period``, or ``1 / (sim.dt * sim.render_interval)`` when
  ``update_period`` is zero. That rendering time step is one environment step when the render interval
  equals the decimation, as a lazy lidar is read once per environment step. When they differ, set
  ``update_period`` to the environment step. For example, a 0.1 s capture interval gives 10 Hz.
  ``frame_rate=0`` is invalid.
* ``instant_lidar=True`` (the default) traces a complete scan at a single renderer-frame timestamp,
  with zero firing-time offsets. With ``False``, the renderer follows the firing schedule within
  the scan period. Both modes use the same Isaac Lab capture scheduling.

With ``frame_rate=None``, each capture spans exactly one scan period. Increasing ``update_period``
therefore reduces the capture frequency and lengthens the scan period. Instant mode still produces
snapshots. Scanned mode follows the configured firing pattern: rotary ticks are scheduled across
the scan, while explicit ``fire_time_ns`` values remain offsets in nanoseconds within each tick
and are not stretched to fill a longer scan.

.. list-table:: Example settings (read data every physics step)
   :header-rows: 1
   :widths: 15 15 35 35

   * - ``update_period``
     - ``frame_rate``
     - Instant on
     - Instant off
   * - ``0``
     - ``None``
     - Snapshot each physics step
     - One scan period equals the rendering time step
   * - ``0.1``
     - ``None``
     - Snapshot every 0.1 s
     - One 0.1 s scan per capture
   * - ``0.05``
     - ``10``
     - Complete snapshot per capture
     - One 0.1 s scan every second capture; the previous scan stays in between
   * - ``0.2``
     - ``10``
     - Two renderer snapshots; return the last
     - Two 0.1 s scans; return the last
   * - ``0.15``
     - ``10``
     - Complete snapshot in each renderer frame
     - The newest scan that ended in the capture

With ``instant_lidar=False``, each capture publishes the newest scan that ended during it. When no scan
ended, as on the first of two 0.05 s captures of a 10 Hz scan, the data keeps the previous complete scan.
A scan in progress is never published. In either mode Isaac Lab publishes one frame per capture; it does
not return all intermediate frames or combine their points.

Use one setting for the scan rate. With ``instant_lidar=True``, each capture is a complete scan, so
``update_period`` sets how often a new scan is taken and ``frame_rate`` can stay ``None``. With
``instant_lidar=False``, a scan ends every ``1 / frame_rate`` seconds, so set ``frame_rate`` to the
sensor's rate and keep ``update_period=0``, which steps the renderer every environment step.

When a scan spans several captures, its points show the scene at the capture on which the scan ends,
not at each ray's firing time. With ``instant_lidar=False``, a reset environment returns misses until
the next scan ends.

Captures run on demand. Each capture submits one renderer step with the configured interval
(``update_period`` or the rendering time step), rather than firing some rays on each intervening
Python-loop iteration. Physics-step alignment and how often data is read determine the observed
capture cadence; the configured renderer interval is not recomputed from a delayed read.

For example, with a solid-state pattern ``fire_time_ns=[0, 25_000_000]`` and a 0.1 s scan period,
scanned mode retains ray offsets of 0 and 25 ms. Instant mode gives both rays zero offsets at
one frame timestamp. This timing difference can affect moving scenes, but it does not by itself
establish motion-distortion accuracy in the Isaac Lab integration.

See the OvRTX `WPM output controls
<https://nvidia-omniverse.github.io/ovrtx/0.7.0/sensors/nonvisual/lidar_wpm/attributes.html#output-shaping>`_
and `point-cloud timestamps
<https://nvidia-omniverse.github.io/ovrtx/0.7.0/sensors/nonvisual/lidar_wpm/outputs.html#params>`_
for the underlying renderer semantics.

Run the Cartpole lidar example
------------------------------

The experimental ``IsaacContrib-Cartpole-Lidar`` and ``IsaacContrib-Cartpole-Lidar-Direct`` tasks
place a side-mounted OvRTX lidar aimed at the cart and pole. The policy receives two consecutive
range images of shape ``(49, 161)``. Each pixel holds the sensor-frame hit distance divided by
12 meters, with zero for a miss or an unsampled ray. The critic receives the four joint-state values.

Run the manager-based task for 32 steps on a CUDA device:

.. code-block:: bash

   uv run --extra ovrtx isaaclab random_agent --task IsaacContrib-Cartpole-Lidar --num_envs 4 --max_steps 32

Use ``--task IsaacContrib-Cartpole-Lidar-Direct`` to run the direct workflow.
