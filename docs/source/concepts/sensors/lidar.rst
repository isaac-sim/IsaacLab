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
The sensor sends the composed pose to the renderer automatically. For direct renderer calls,
see :ref:`Updating camera and lidar poses <ovrtx-sensor-poses>`.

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

Navigate a warehouse with lidar
-------------------------------

In ``IsaacContrib-Navigation-Lidar``, NVIDIA's `Nova Carter`_ must navigate a 22 m aisle
in under 30 seconds without hitting a rack, pallet or barrier. The RSL-RL PPO actor
and critic see only the latest horizontal scan, with no map or waypoints.

.. image:: /source/_static/environment-previews/warehouse_lidar.jpg
   :alt: Nova Carter passing a pallet, with red lidar hits on the racks and striped concrete barrier.
   :width: 100%

Run these commands from the repository root on a CUDA device with OvPhysX and OvRTX.
Train first, then watch the latest checkpoint or evaluate it headlessly:

.. code-block:: bash

   uv run --extra ov isaaclab train --task IsaacContrib-Navigation-Lidar
   uv run --extra ov isaaclab play --task IsaacContrib-Navigation-Lidar --checkpoint latest --num_envs 1 --deterministic --viz newton --real-time
   uv run --extra ov isaaclab play --task IsaacContrib-Navigation-Lidar --checkpoint latest --num_envs 32 --seed 42 --deterministic --evaluate

In the Newton viewer, select **Camera Source → Tracking Camera** to follow Carter.
Red dots mark lidar hits. Checkpoints and TensorBoard logs are in
``logs/rsl_rl/nova_carter_lidar/``. For older unbounded-speed checkpoints, pass
``--agent legacy`` and a checkpoint path instead of ``latest``. Retrain policies from
the kinematic task because Carter's wheel dynamics and contact terminations differ.

From scans to wheel commands
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The OvRTX lidar sits 0.57 m above the chassis origin, directly over the drive axle.
At 30 Hz, ``instant_lidar=True`` produces a ``policy`` tensor of shape ``(num_envs, 360)``
with one range in meters per degree, starting straight ahead. At the entrance, the first
ray hits a pallet 2.6 m away. An 8 m reading can mean a miss **or** a surface closer
than the WPM model's 0.3 m minimum range.

The actor outputs a mean forward speed of ``1.6 * sigmoid(z)`` m/s and a mean yaw rate
in rad/s. The drive converts these commands to wheel speeds. OvPhysX checks for contact
with the eight obstacle boxes on each of four 120 Hz physics steps per command.
Ground contact does not end the episode.

Training and scoring
^^^^^^^^^^^^^^^^^^^^

Training defaults to 1,024 environments, 32 steps per rollout and 400 PPO updates.
Initially, half the resets start beside the last pallet to practice the final turn.
This fraction decreases linearly to zero between steps 1,600 and 6,400. To start every
episode at the entrance, append ``env.curriculum.exit_practice.params.modify_params.initial_value=0.0``.

The reward pays for signed progress along the aisle and charges 0.05 per second.
The corridor cost uses the previous scan and measured motion to encourage braking,
steering toward passable openings, pivoting when blocked and resuming travel.
It penalizes avoidable stops after 0.5 s without overriding wheel commands.
On the last step, a clean arrival earns 3, a collision or aisle departure costs 3
even if both occur, and a timeout earns no bonus.

Playback always starts at the entrance. ``--evaluate`` scores each robot's first episode
on the same layout. Termination percentages can overlap: crossing the line on step 900
counts as both ``reached_bay`` and ``time_out``, not a clean arrival.

Assets
^^^^^^

Isaac Lab downloads Carter and its dependencies from the Isaac Sim 6.3 catalog.
The SimReady scenery uses NVIDIA's `bulk storage rack A03`_ (2026.10.09) and
`sealed cardboard carton A01`_ (2026.10.08), and NdotLight's `concrete barrier`_
(2026.11.10), all under `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__.
For a :ref:`local mirror <manage-asset-downloads>`, set ``ISAACSIM_ASSET_ROOT`` to
the versioned root (for example, ``/path/to/Assets/Isaac/6.3``) and preserve the
relative paths of referenced layers, materials and textures.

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
.. _Nova Carter: https://dcb18d6mfegct.cloudfront.net/Assets/Isaac/6.3/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd
.. _bulk storage rack A03: https://dcb18d6mfegct.cloudfront.net/Assets/Isaac/6.3/Isaac/SimReady/Industrial/Warehouse/Racks/Sm_Rack_Bulk_Storage_A03_01/2026.10.09/sm_rack_bulk_storage_a03_01.usd
.. _sealed cardboard carton A01: https://dcb18d6mfegct.cloudfront.net/Assets/Isaac/6.3/Isaac/SimReady/Industrial/Warehouse/Containers/Sm_Box_Cardboard_A01_01/2026.10.08/sm_box_cardboard_a01_01.usd
.. _concrete barrier: https://dcb18d6mfegct.cloudfront.net/Assets/Isaac/6.3/Isaac/SimReady/OEMs/NdotLight/Concrete_Barrier/2026.11.10/concrete_barrier.usd
