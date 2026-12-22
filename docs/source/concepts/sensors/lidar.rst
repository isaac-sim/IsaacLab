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

In ``IsaacContrib-Navigation-Lidar``, a mobile base steers around six staggered obstacles
between storage racks. The roof-mounted lidar moves with the base. Both the scripted
controller and the trainable policy use only the latest horizontal scan, with no map or
waypoints. Run the commands below from the repository root on a CUDA device with OvPhysX
and OvRTX.

Run the scripted controller
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``GapFollower`` demo needs no checkpoint. In the Newton OpenGL viewer, select **Camera Source → Tracking Camera**.
The overview shows the layout. The tracking view follows the robot, and red dots mark actual
lidar hits. The robot starts a new pass when it reaches the loading bay.

.. code-block:: bash

   uv run --extra ov python scripts/environments/lidar_navigation.py --task IsaacContrib-Navigation-Lidar --num_envs 1 --num_steps 1200 --viz newton --real-time

.. image:: /source/_static/environment-previews/warehouse_lidar.jpg
   :alt: A mobile base passing a pallet with lidar hits on the warehouse racks and barriers.
   :width: 100%

Each control step produces one sensor-frame scan per environment. The ``policy`` tensor has
shape ``(num_envs, 360)`` and holds distances in meters, one per degree of azimuth starting
straight ahead. A miss stays invalid in the point cloud but gives the controller 8 m of free
space, the sensor's maximum range. Keep ``instant_lidar=True`` and the full, ordered scan
when overriding sensor settings.

The controller slows down near obstacles. If a close hit blocks every candidate path, it
can pivot toward the more open side. The task checks a 0.42 m radius around the base against
the rack and obstacle footprints instead of relying on physics contacts with the visual meshes.

Run a short headless check with two robots. The script reports the front, left, and right
ranges and the resulting speed and turn commands for robot zero:

.. code-block:: bash

   uv run --extra ov python scripts/environments/lidar_navigation.py --task IsaacContrib-Navigation-Lidar --num_envs 2 --num_steps 64

Run the same course with 1,024 robots in parallel (the default batch size):

.. code-block:: bash

   uv run --extra ov python scripts/environments/lidar_navigation.py --task IsaacContrib-Navigation-Lidar --num_envs 1024 --num_steps 64

Train and evaluate a neural policy
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The task's default agent uses RSL-RL PPO. The actor and critic each normalize the same 360 ranges
and process them with two 128-unit hidden layers. The actor maps its first output to a mean speed
of ``1.6 * sigmoid(z)`` m/s. A zero output therefore commands 0.8 m/s during playback rather
than a stop. The second output is the mean yaw rate in rad/s. During training, PPO samples
around these means and the drive enforces the physical limits. The scripted controller still
sends speed and yaw rate directly.

PPO learns without demonstrations. The task rewards net progress along the aisle over each
control step. Stopping or spinning in place costs 0.2 reward per second. This cost decreases
linearly to zero at 0.2 m/s of progress and does not apply on a termination.
Collisions and aisle departures incur penalties even on the last allowed step. A timeout
alone incurs no failure penalty. Reaching the 22 m bay earns a one-time **+10** bonus unless
the robot also collides, leaves the aisle, or times out on that step.

The default command trains headlessly with 1,024 environments, 32 control steps per rollout
and 400 PPO updates. Omitting ``--seed`` uses the agent's default seed (42).
The second example uses 512 environments and opens the Newton viewer.

.. code-block:: bash

   uv run --extra ov isaaclab train --task IsaacContrib-Navigation-Lidar
   uv run --extra ov isaaclab train --task IsaacContrib-Navigation-Lidar --num_envs 512 --max_iterations 400 --viz newton

Checkpoints and TensorBoard logs go under ``logs/rsl_rl/warehouse_lidar_bounded/``.
Replace ``latest`` with the path to a run's ``model_399.pt`` to evaluate its final policy.
For older checkpoints with an unbounded speed mean, supply ``--agent legacy`` and an explicit
checkpoint path under ``logs/rsl_rl/warehouse_lidar/``.

Compare the learned and scripted controllers from the same starting pose:

.. code-block:: bash

   uv run --extra ov isaaclab play --task IsaacContrib-Navigation-Lidar --checkpoint latest --num_envs 32 --seed 42 --deterministic --evaluate
   uv run --extra ov python scripts/environments/lidar_navigation.py --num_envs 32 --evaluate --deterministic env.seed=42

Both commands score only the first episode of each robot, up to 900 steps (30 seconds).
The reported percentages count each termination condition independently. A robot can
trigger ``reached_bay`` and ``time_out`` on the same step, so the percentages can sum to
more than 100% and do not generally give a clean-arrival rate. Without ``--evaluate``, the
scripted demo counts only clean finishes in ``Arrivals`` across all episodes in the rollout.
Use ``--real-time`` only for rollouts.

To compare returns using only progress and failure rewards, append
``env.rewards.stall.weight=0.0 env.rewards.arrival.weight=0.0`` to both commands.
The environments repeat the same warehouse layout, so this comparison does not test
generalization to new courses.

To watch the learned policy, replace ``--evaluate`` in the ``play`` command with
``--viz newton --real-time`` and set ``--num_envs 1``.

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
