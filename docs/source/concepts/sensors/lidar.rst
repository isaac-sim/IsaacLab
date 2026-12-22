.. _concepts_sensors_lidar:

OvRTX LiDAR
===========

``OVRTXLidar`` is an Isaac Lab sensor that integrates the OVRTX `Lidar generic WPM model`_
to simulate lidar and capture a point cloud.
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
the measurement. Reading ``data`` captures the scan when it is due.
:ref:`Sampling and the frame rate <lidar-sampling>` covers ``update_period`` and ``frame_rate``.

.. code-block:: python

   sim.step()
   scene.update(sim.get_physics_dt())

   data = scene["lidar"].data
   points = data.points.torch        # (num_envs, num_slots, 3)
   intensity = data.intensity.torch  # (num_envs, num_slots)
   valid = data.valid.torch          # (num_envs, num_slots)

   # Select hits from environment zero, keeping points and intensities aligned.
   point = points[0, valid[0]]
   signal = intensity[0, valid[0]]

Points follow ``data.info["coordsType"]``. ``0`` is Cartesian XYZ in meters. ``1`` is spherical:
azimuth in degrees, elevation in degrees, and range in meters. The example above uses the default
Cartesian encoding. The default frame is the sensor frame. Set
``output_frame_of_reference="WORLD"`` for world coordinates. Tiled capture requires
``include_invalid_points=True`` (the default). A missed return keeps its slot,
has non-finite coordinates and zero intensity, and has ``valid=False``. The buffers live on
the simulation device. Use ``.warp`` for a Warp view, or clone the Torch view to retain a scan
across subsequent updates.

The scene key selects the sensor and the first tensor index selects the environment. To use
front and rear sensors on one robot, declare two fields with distinct prim paths and read
``scene["front_lidar"].data`` and ``scene["rear_lidar"].data`` independently.
Calling ``scene["front_lidar"].reset(env_ids=[0])`` clears that sensor's returns and scan
metadata for environment zero and preserves the other environments' observations.

Read scan metadata
------------------

``data.info`` is empty until the first complete scan. It then holds every PointCloud parameter
under its native OvRTX name. Each value is a CPU :class:`~isaaclab.utils.warp.ProxyArray` with
one row per environment, even when the points are on the GPU. See the `OvRTX output parameters`_
for the keys, units and coordinate conventions.

Product-wide values are repeated for the environments in that render product. For example,
``coordsType`` has shape ``(num_envs,)`` and ``modelToAppTransform`` has shape ``(num_envs, 4, 4)``.
Each ``tileFrame*`` row contains only that environment's tile. For example, ``tileFrameStartPosM``
holds world positions in meters and ``tileFrameStartOrientation`` holds XYZW quaternions.
``coordsType`` is the encoding of the points in the same rows: ``0`` for Cartesian and ``1`` for
spherical.

Tell whether a scan is new
--------------------------

Compare ``frameEndTimeStampNs`` across reads. Two consecutive scans can have identical points.
If an environment is not due or no complete scan is available, both the returns and the metadata
for that row stay unchanged. A complete scan with no hits still has a valid timestamp.

.. code-block:: python

   previous_end_ns = None
   for _ in range(100):
       sim.step()
       scene.update(sim.get_physics_dt())
       data = scene["lidar"].data
       if not data.info:
           continue  # No complete scan yet.

       end_ns = data.info["frameEndTimeStampNs"].torch
       new_scan = end_ns >= 0
       if previous_end_ns is not None:
           new_scan &= end_ns != previous_end_ns
       # The sensor updates the same buffers in place.
       previous_end_ns = end_ns.clone()

OvRTX reports integer **nanoseconds on its simulation clock**, not wall time, episode time,
or the time of the read. ``timestampNs`` is the scan start and the origin of the native
``TimeOffsetNs`` channel. ``frameStartTimeStampNs`` and ``frameEndTimeStampNs`` bound
the contributing frame window. For an instantaneous scan all three times are equal.
Timestamps use signed 64-bit integers so that ``-1`` can mark an unsampled or reset row.
Zero is a valid time. Other parameters are zero for those rows.

.. _lidar-sampling:

Sampling and the frame rate
---------------------------

``update_period`` and ``frame_rate`` are separate clocks. ``update_period`` decides when Isaac Lab
reads the cloud. ``frame_rate`` decides how many complete scans the modeled lidar is able to produce
in one second.

``update_period`` is this sensor's sampling period in simulated seconds.
``0.0`` marks the sensor due on every positive ``scene.update``. A positive value marks it due
once that much simulated time has elapsed since the previous sample. Reading ``data`` fills the
buffer when the sensor is due. A read that is not due keeps the previous cloud. Set it to how
often the task reads the cloud.

``frame_rate`` is a ``(numerator, denominator)`` pair in hertz.
``numerator / denominator`` is the number of scans per second. The default
``(10.0, 1.0)`` is 10 Hz, so one scan lasts 0.1 s. Set it to the frame rate
of the device being modeled.

With ``instant_lidar`` left false, rays are spread across that scan. The sensor step that closes
the scan publishes that complete cloud. A step that closes no scan leaves the previous cloud in
place. A step that spans more than one scan publishes the newest complete scan.

With ``instant_lidar=True``, one sensor step emits the whole pattern at the step timestamp and
publishes a complete scan.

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

References
----------

* `Lidar generic WPM model`_

.. _Lidar generic WPM model: https://nvidia-omniverse.github.io/ovrtx/0.7.0/sensors/nonvisual/lidar_wpm/index.html
.. _OvRTX output parameters: https://nvidia-omniverse.github.io/ovrtx/0.7.0/sensors/nonvisual/lidar_wpm/outputs.html#params
