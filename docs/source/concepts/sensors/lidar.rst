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

In ``IsaacContrib-Navigation-Lidar``, NVIDIA's `Nova Carter`_ drives 22 m between two
rack rows, steering around four pallet loads and two concrete barriers. The scripted
controller and the trainable policy each use only the latest horizontal lidar scan,
with no map or waypoints. Run the commands below from the repository root on a CUDA
device with OvPhysX and OvRTX.

On first use, Isaac Lab downloads the robot and its dependencies from the Isaac Sim 6.3
catalog. The scenery uses three SimReady assets:
NVIDIA's `bulk storage rack A03`_ (2026.10.09) and `sealed cardboard carton A01`_
(2026.10.08), and NdotLight's `concrete barrier`_ (2026.11.10). All three are licensed
under `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__.

To use a :ref:`local mirror <manage-asset-downloads>`, set ``ISAACSIM_ASSET_ROOT`` to the
versioned root (for example, ``/path/to/Assets/Isaac/6.3``) before starting Python.
Keep ``Isaac/Robots/NVIDIA/NovaCarter/``, the ground plane under ``Isaac/IsaacLab/Environments/Grid/``
and the versioned ``Isaac/SimReady/`` directories for the scenery. Preserve all referenced
layers, materials and textures at their original relative paths.

Run the scripted controller
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``GapFollower`` demo needs no checkpoint. In the Newton OpenGL viewer, select **Camera Source → Tracking Camera**.
The overview shows the layout. The tracking view follows the robot, and red dots mark actual
lidar hits. The robot starts a new pass when it reaches the loading bay.

.. code-block:: bash

   uv run --extra ov python scripts/environments/lidar_navigation.py --task IsaacContrib-Navigation-Lidar --num_envs 1 --num_steps 900 --viz newton --real-time

.. image:: /source/_static/environment-previews/warehouse_lidar.jpg
   :alt: Nova Carter passing a pallet, with red lidar hits on the racks and striped concrete barrier.
   :width: 100%

The robot's ``Sensors=None`` USD variant keeps the tower housing. The task places one
``OVRTXLidarCfg`` on ``chassis_link``, directly above the drive axle and 0.57 m above
the chassis origin. The scan clears the housing and measures 2.6 m to the first pallet
on the forward ray at reset.
Rack kick plates, wooden sheets between carton layers and the height of the barrier curbs
keep the scan from passing through gaps.

Each control step produces one sensor-frame scan per environment. The ``policy`` tensor has
shape ``(num_envs, 360)`` and holds distances in meters, one per degree of azimuth starting
straight ahead. The controller receives 8 m, the sensor's maximum range, for an invalid
return. This can mean either a miss or a surface closer than the WPM model's 0.3 m
minimum range. Keep ``instant_lidar=True`` and the full, ordered scan when overriding
sensor settings.

``GapFollower`` scores paths from the center of the drive axle. It slows
near obstacles and can pivot toward the more open side. At 30 Hz, the drive converts
forward speed and yaw rate into velocity targets for the two drive wheels. The casters
roll and swivel passively. OvPhysX advances four 120 Hz steps per command.

``NavigationLidarEnvCfg.scene`` defines both the scaled SimReady visuals and one static
box collider per rack row, pallet load and barrier. A contact with any of these eight
boxes during any physics step ends the episode. The contact filter excludes the floor
and the robot's own links. Contact forces are not policy inputs.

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

PPO learns without demonstrations. In training, evaluation and the scripted demo, Carter
must cross the 22 m line before the 30-second timeout. The reward uses the scan the policy
acted on and the resulting motion. Measured speed, heading and position are not policy inputs.

* ``progress`` pays for signed displacement along the aisle in meters. Backtracking
  subtracts displacement. ``elapsed`` charges 0.05 per second while the robot is active.
* ``corridor`` checks paths wide enough for Carter every 5 degrees from 80 degrees
  right to 80 degrees left. It scores clearance up to 4 m and favors smaller turns.
  With an obstacle ahead, it penalizes heading error relative to a high-scoring opening.
  If a close hit blocks every forward corridor, the preferred speed drops to zero and
  the turn cost favors a pivot toward the more open side of the scan, if one exists.
  Beyond 4 m of forward clearance, it instead favors straightening along the aisle so
  Carter does not steer out past the racks. Both costs project the measured turn over
  0.6 s. A pivot can reduce the error, but spinning in place never earns a bonus.

  The speed cost reserves room for the tires, steering response and braking. A shorter
  forward path or a sharper required turn lowers the speed at which the penalty starts.
  When a path is available, the reward also penalizes moving slower than 75% of that
  speed, capped at 0.8 m/s, to encourage Carter to accelerate again.
  When Carter has room to drive or pivot but does neither, an additional penalty
  starts after 0.5 s and reaches its full weight at 1 s. Moving or turning resets the timer.
  These estimates shape training; they do not override wheel commands or guarantee safety.
* ``outcome`` replaces progress and corridor shaping on the last step. Crossing the line
  before timeout earns 3 only if Carter stays in the aisle and avoids contact. A collision
  or aisle departure costs 3 once, even if both occur. A timeout alone earns no bonus.

During training, half of the resets initially place Carter at varied positions and headings
in the passage beside the last pallet. This lets PPO experience the turn into the bay early.
The probability decreases linearly from control step 1,600 to zero at step 6,400.
All subsequent resets start at the entrance. Early training arrival rates include short
episodes. Standard ``play`` and the scripted controller always start at the entrance.

To train without short starts, append ``env.curriculum.exit_practice.params.modify_params.initial_value=0.0``.
To isolate the stall penalty, append ``env.rewards.corridor.params.stall_weight=0.0``.

The default command trains headlessly with 1,024 environments, 32 control steps per rollout
and 400 PPO updates. Omitting ``--seed`` uses the agent's default seed (42).
The second example uses 512 environments and opens the Newton viewer.

.. code-block:: bash

   uv run --extra ov isaaclab train --task IsaacContrib-Navigation-Lidar
   uv run --extra ov isaaclab train --task IsaacContrib-Navigation-Lidar --num_envs 512 --max_iterations 400 --viz newton

Checkpoints and TensorBoard logs go under ``logs/rsl_rl/nova_carter_lidar/`` by default,
or ``logs/rsl_rl/nova_carter_lidar_legacy/`` for the unbounded speed actor.
Replace ``latest`` with an explicit checkpoint path to evaluate a particular run.
For older unbounded checkpoints, also pass ``--agent legacy``. The observation and
action dimensions are unchanged, but the wheel dynamics and contact
terminations differ from the kinematic task. Retrain on Carter before relying on a policy.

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
.. _Nova Carter: https://dcb18d6mfegct.cloudfront.net/Assets/Isaac/6.3/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd
.. _bulk storage rack A03: https://dcb18d6mfegct.cloudfront.net/Assets/Isaac/6.3/Isaac/SimReady/Industrial/Warehouse/Racks/Sm_Rack_Bulk_Storage_A03_01/2026.10.09/sm_rack_bulk_storage_a03_01.usd
.. _sealed cardboard carton A01: https://dcb18d6mfegct.cloudfront.net/Assets/Isaac/6.3/Isaac/SimReady/Industrial/Warehouse/Containers/Sm_Box_Cardboard_A01_01/2026.10.08/sm_box_cardboard_a01_01.usd
.. _concrete barrier: https://dcb18d6mfegct.cloudfront.net/Assets/Isaac/6.3/Isaac/SimReady/OEMs/NdotLight/Concrete_Barrier/2026.11.10/concrete_barrier.usd
