SuperMimic-style Motion Tracking
========================================

RSL-RL SuperMimic learns a world model from simulation and trains a
policy through predicted motion rollouts. It is based on
`SuperMimic <https://github.com/HybridRobotics/supermimic>`_ and uses Isaac Lab's
motion-tracking tasks and standard train/play commands.

How it works
------------

Training repeats three steps:

1. Run the current policy in simulation and store state transitions in a replay buffer.
2. Fit the world model to short sequences sampled from that buffer.
3. Predict short motion rollouts with the world model and improve the policy by
   backpropagating the tracking return through those predictions. A critic estimates
   the return beyond each rollout.

The world model stays fixed during each policy update and continues learning in
later iterations. Gradients pass through the learned model, not the simulator.
Tracking rewards and termination are computed from predicted states and the reference.

.. list-table:: Model inputs and outputs
   :header-rows: 1
   :widths: 20 50 30

   * - Model
     - Inputs
     - Output
   * - World model
     - Root height, projected gravity, root-frame velocities, joint state,
       actions, and body masses.
     - Root and joint velocity increments and self-collision events;
       poses follow by integration.
   * - Policy (actor)
     - Robot observations or observation history, and the reference joint command.
     - 29 normalized joint-position commands, scaled to joint targets.
   * - Critic
     - Full robot state, reference-motion goal, and simulation context.
     - Expected discounted return as a scalar.

The selected task and preset determine the state representation and observation
history. Playback uses only the policy; the world model and critic are needed for training.

Tasks and configuration
-----------------------

SuperMimic uses ``Isaac-Motion-Tracking-G1``, the same environment as PPO.
Select ``--agent rsl_rl_supermimic_cfg_entry_point presets=state_obs`` to enable
model-based learning. The default agent remains PPO.

The task controls 29 joints at 50 Hz, with four physics steps per control step.
The world model consumes 68 state features and predicts 35 velocity increments.

The agent uses Muon/Adam optimizers, one observation frame and 32-step policy
rollouts. Override individual options on the command line, for example:

* ``agent.algorithm.horizon=16`` for 16-step predicted policy rollouts.
* ``--logger wandb --log_project_name PROJECT`` for W&B logging.

For W&B logging, enable the ``wandb`` extra with ``uv run --frozen --extra wandb``
in the training command. Sign in once with ``uv run --frozen --extra wandb wandb login``.

.. raw:: html

   <video controls playsinline preload="metadata" style="width: 100%; height: auto;" aria-label="SuperMimic reference and real G1">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/9a75eb916950530105402bb21d698b84b82b3162/how_to/supermimic_reference_vs_real.mp4" type="video/mp4">
   </video>

Platform and resources
----------------------

The commands below use Bash on Linux and should be run from the Isaac Lab
repository root in the same shell. Multi-GPU training requires Linux and NCCL;
Windows is not supported for multi-GPU training (see :doc:`/source/features/multi_gpu`).
Tested hardware: Linux x86_64 with one NVIDIA RTX PRO 5000 Blackwell GPU
(48 GB VRAM).
SuperMimic-specific validation on Windows 11 and DGX Spark has not been completed.

GPU memory and runtime depend on the reference set, environment count, learner
batch sizes and hardware. Reduce ``--num_envs`` and learner batch sizes if needed.

Inputs
------

* The task's default floating-base, 29-joint G1 robot.
* A motion file or directory of clips in CSV, NPY, or NPZ format.
* The source frame rate and, for CSV files, the column mapping described below.

The official `G1 USD <https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Robots/Unitree/G1/g1_29dof.usd>`_
is configured by ``Isaac-Motion-Tracking-G1`` and downloaded automatically.
The task selects ``Physics=SimplifiedPhysX`` and ``left_hand=right_hand=None``.

Download your training dataset from its provider and follow its access and license terms:

* `LAFAN1 Retargeting Dataset
  <https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/ce1572906efe6157840e8474d5a0d7aa87481e74>`_:
  download ``g1/`` for the reference motions. ``robot_description/g1/`` contains
  the source robot description if you need to import a custom asset.
* `BONES-SEED <https://huggingface.co/datasets/bones-studio/seed>`_:
  request access with your own account, then download and extract ``g1.tar.gz``.

Download the LAFAN1 G1 reference motions from the Isaac Lab repository root:

.. code-block:: bash

   uvx --from huggingface-hub hf download lvhaidong/LAFAN1_Retargeting_Dataset \
       --repo-type dataset --revision ce1572906efe6157840e8474d5a0d7aa87481e74 \
       --include 'g1/*' --local-dir data/lafan1_download

The reference motions are saved in the following directory:

.. code-block:: text

   data/lafan1_download/
   └── g1/
       ├── dance1_subject1.csv
       ├── dance1_subject2.csv
       └── ...

Use ``data/lafan1_download/g1`` as the motion directory in the commands below.

After access to BONES-SEED is granted, sign in with the same Hugging Face account
and download the G1 archive from the dataset repository:

.. code-block:: bash

   uvx --from huggingface-hub hf auth login
   uvx --from huggingface-hub hf download bones-studio/seed g1.tar.gz \
       --repo-type dataset --local-dir data/bones-seed
   tar -xzf data/bones-seed/g1.tar.gz -C data/bones-seed

The extracted CSV clips are organized by date:

.. code-block:: text

   data/bones-seed/
   ├── g1.tar.gz
   └── g1/
       └── csv/
           └── <date>/
               ├── <motion>.csv
               └── ...

The loader searches subdirectories recursively. The full G1 dataset contains
over 140,000 CSV clips; loading them before the first training iteration can take
tens of minutes, depending on hardware and storage. To train on a smaller set,
set ``env.commands.motion.motion_file=data/bones-seed/g1/csv/<date>`` to an
extracted date directory, or select a single CSV file. Keep the CSV settings in
the BONES-SEED command below.

Training reads your local data without modifying it. For a custom robot description,
follow :doc:`/source/how-to/import_new_asset` and preserve the floating base and the
29 actuated joints. Headerless CSV/NPY and unnamed NPZ joint arrays must match the
loaded articulation's joint order; use named columns or named NPZ channels when
reordering is needed.

Motion formats
--------------

Each file contains one clip. Joint values follow the USD articulation's joint
order. The loader resamples CSV and NPY clips to the task's 50 Hz control rate.

* **CSV or NPY poses:** the default layout is root XYZ position in meters,
  root XYZW quaternion, then joint angles in radians. Set
  ``env.commands.motion.source_fps`` to the input frame rate.
* **Named CSV columns:** set ``env.commands.motion.csv.header=true`` and map
  the root and joint columns. The example below shows BONES-SEED's format.
* **NPZ references:** use 50 Hz float arrays ``joint_pos``, ``joint_vel``,
  ``root_pos_w``, ``root_quat_w`` (WXYZ), ``root_lin_vel_w``, and
  ``root_ang_vel_w``. Joint arrays have shape ``(frames, joints)``; root arrays
  have shape ``(frames, 3)`` or ``(frames, 4)`` for quaternions. Units are
  meters, radians, and per-second velocities; root velocities use world axes.
  An optional ``fps`` field must be 50. Directories containing NPZ files select
  those files; otherwise CSV and NPY files are loaded. Every NPZ in a directory
  must provide these root/joint fields.

A root/joint NPZ with a different frame rate raises
``ValueError: Reference clip <path> must be sampled at 50.0 Hz.``
Resample the motion to 50 Hz before loading it; changing only its ``fps`` metadata
or setting ``source_fps`` does not resample an NPZ.

Full-body NPZ files are accepted as a **single file**, not as a directory:
provide ``fps``, ``joint_names``,
``body_names``, joint positions/velocities and ``body_pos_w``, ``body_quat_w``
(WXYZ), ``body_lin_vel_w``, ``body_ang_vel_w``. Named channels are reordered to
the robot and tracked-body order.
A mismatched full-body NPZ frame rate raises
``Motion FPS must match the policy rate; resample the reference before training.``

Published examples are available for both NPZ layouts:

* `hiphop.npz <https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/PretrainedCheckpoints/model_based/assets/hiphop.npz>`_
  contains root/joint arrays.
* `g1_run.npz <https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Motions/G1/v1/g1_run.npz>`_
  contains full-body arrays. Pass the file path or URL directly to
  ``env.commands.motion.motion_file``.

For BONES-SEED CSV clips:

.. code-block:: bash

   uv run --frozen isaaclab train --rl_library rsl_rl \
       --task Isaac-Motion-Tracking-G1 \
       --agent rsl_rl_supermimic_cfg_entry_point presets=state_obs \
       --num_envs 4096 --max_iterations 40000 \
       env.commands.motion.motion_file=data/bones-seed/g1 \
       env.commands.motion.source_fps=120 \
       env.commands.motion.csv.header=true \
       'env.commands.motion.csv.root_position=["root_translateX","root_translateY","root_translateZ"]' \
       'env.commands.motion.csv.root_rotation=["root_rotateX","root_rotateY","root_rotateZ"]' \
       env.commands.motion.csv.rotation_format=euler_xyz \
       'env.commands.motion.csv.joint_column_template="{name}_dof"' \
       env.commands.motion.csv.position_scale=0.01 \
       env.commands.motion.csv.angles_in_degrees=true

For other CSV layouts, configure:

* ``root_position`` and ``root_rotation``: column names or zero-based indices.
* ``rotation_format``: ``xyzw``, ``wxyz``, or ``euler_xyz`` (extrinsic XYZ).
* ``joint_column_template`` or ``joint_columns``: joint-name mappings.
* ``position_scale``: scale source lengths to meters.
* ``angles_in_degrees``: convert Euler and joint angles from degrees.
* ``world_rotation``: XYZW rotation from source world axes to training axes.

Optional ``root_linear_velocity``, ``root_angular_velocity``, and
``joint_velocity_columns`` mappings provide per-second velocities. Root
velocities use source world axes. Missing velocities are estimated within each
clip. See :class:`isaaclab.utils.datasets.motion_loader.CsvMotionCfg` for all
CSV settings.

Dictionary overrides map target joint names to CSV column names or zero-based
indices. In Bash, quote the entire override with single quotes and use double
quotes around dictionary keys and string values. For example, append these
overrides to a training command for a CSV with named columns:

.. code-block:: bash

   env.commands.motion.csv.header=true \
       'env.commands.motion.csv.joint_column_template="{name}_pos"' \
       'env.commands.motion.csv.joint_columns={"left_hip_pitch_joint":"left_hip_pitch_pos","right_hip_pitch_joint":"right_hip_pitch_pos"}'

Unmapped position columns use ``joint_column_template``. Use the same quoted
dictionary syntax for ``joint_velocity_columns``, with an entry for every target
joint; omit it to estimate joint velocities from the poses.

Train
-----

Train on the full downloaded motion directory. Set ``env.commands.motion.motion_file``
to the dataset directory to load its clips, including subdirectories.

For LAFAN1 motions sampled at 30 Hz:

.. code-block:: bash

   uv run --frozen isaaclab train --rl_library rsl_rl \
       --task Isaac-Motion-Tracking-G1 \
       --agent rsl_rl_supermimic_cfg_entry_point presets=state_obs \
       --num_envs 4096 --max_iterations 40000 \
       env.commands.motion.motion_file=data/lafan1_download/g1 \
       env.commands.motion.source_fps=30

Training writes checkpoints, TensorBoard metrics and the resolved configurations to
``logs/rsl_rl/g1_motion_tracking/<timestamp>``. The final checkpoint is ``model_39999.pt``.

Training outputs
----------------

Outputs are saved under ``logs/rsl_rl/g1_motion_tracking/<timestamp>``:

* ``model_*.pt``: actor, critic, world-model weights and optimizer states.
* TensorBoard events with training losses, rewards and throughput.
* Saved environment and agent configurations under ``params/``.

Checkpoints are saved every 1,000 iterations (``agent.save_interval=1000``) and
when training finishes. For a new run, ``model_0.pt`` is the first checkpoint;
``--max_iterations 30`` also saves ``model_29.pt``. Use the final checkpoint for
playback or export. To change the save interval, add ``agent.save_interval=100``.

One iteration advances every environment by one control step. For example,
40,000 iterations with 4096 environments collect 163,840,000 transitions.
``iteration`` in the learner checkpoint reports the separate count of learning cycles.

Multi-GPU training
------------------

Use ``train_multigpu`` with environment and learner batch sizes specified
**per GPU**. For two GPUs and 4096 environments in total:

.. code-block:: bash

   uv run --frozen isaaclab train_multigpu --rl_library rsl_rl --num_gpus 2 -- \
       --task Isaac-Motion-Tracking-G1 \
       --agent rsl_rl_supermimic_cfg_entry_point presets=state_obs --num_envs 2048 \
       env.commands.motion.motion_file=/path/to/motions \
       agent.algorithm.world_model_cfg.batch_size=1024 agent.algorithm.policy_batch_size=2048

Each GPU samples the reference set in its own environments and stores local replay data.
Model updates are synchronized across GPUs; rank zero saves checkpoints and training metrics. The learning
rate is unchanged unless you override it. Playback uses the full reference set.

Play and record
---------------

Play a checkpoint using the same task, agent preset and motion inputs as training:

.. code-block:: bash

   uv run --frozen isaaclab play --rl_library rsl_rl \
       --task Isaac-Motion-Tracking-G1 \
       --agent rsl_rl_supermimic_cfg_entry_point presets=state_obs \
       --checkpoint /path/to/run/model_39999.pt \
       --num_envs 1 --visualizer newton_gl --real-time \
       env.commands.motion.motion_file=data/lafan1_download/g1 \
       env.commands.motion.source_fps=30

To record 30 seconds, add ``--video newton_gl --video_length 1500`` and use
``uv run --frozen --extra video``. If training used a non-default preset, pass the
same ``--agent`` and model overrides when playing its checkpoint.

Pretrained dance sample
-----------------------

The pretrained dance sample uses the BONES-SEED
``dance_hiphop_box_step_R_fast_001__A318_M`` motion. Download the
`checkpoint <https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Motion-Tracking-GenCoord-G1_newtonmjwarp_none_model_based.pt>`_,
`hiphop.npz reference <https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/PretrainedCheckpoints/model_based/assets/hiphop.npz>`_
and the G1 USD linked above, or pass their URLs directly as shown below. This sample
requires the ``model_based.pt`` checkpoint; the PPO motion-tracking checkpoint is
not interchangeable with it.

.. code-block:: bash

   ISAACLAB_ASSET_URL="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab"
   G1_USD_URL="${ISAACLAB_ASSET_URL}/Robots/Unitree/G1/g1_29dof.usd"
   HIPHOP_URL="${ISAACLAB_ASSET_URL}/PretrainedCheckpoints/model_based/assets/hiphop.npz"
   DANCE_CHECKPOINT_URL="${ISAACLAB_ASSET_URL}/PretrainedCheckpoints/rsl_rl/Isaac-Motion-Tracking-GenCoord-G1_newtonmjwarp_none_model_based.pt"

.. code-block:: bash

   uv run --frozen isaaclab play --rl_library rsl_rl \
       --task Isaac-Motion-Tracking-GenCoord-G1 \
       --checkpoint "${DANCE_CHECKPOINT_URL}" \
       --motion_dir "${HIPHOP_URL}" \
       --asset_path "${G1_USD_URL}" \
       --num_envs 1 --visualizer newton_gl --real-time

The reference lasts 7.5 seconds and restarts at clip boundaries.

G1 LEAPP deployment adapter
------------------------------

Export a trained policy using its task, agent and motion settings:

.. code-block:: bash

   uv run --extra leapp isaaclab leapp export --rl_library rsl_rl \
       --task Isaac-Motion-Tracking-G1 \
       --agent rsl_rl_supermimic_cfg_entry_point presets=state_obs \
       --checkpoint /path/to/run/model_39999.pt \
       env.commands.motion.motion_file=/path/to/motion.npz \
       --export_save_path exported

Export the pretrained dance checkpoint and one reference clip to a LEAPP bundle:

.. code-block:: bash

   uv run --extra leapp isaaclab leapp export \
       --task Isaac-Motion-Tracking-GenCoord-G1 --rl_library rsl_rl \
       --checkpoint "${DANCE_CHECKPOINT_URL}" \
       --motion_dir "${HIPHOP_URL}" --asset_path "${G1_USD_URL}" \
       --export_save_path exported

Pass a local checkpoint path or URL and select one reference clip. For a newly
trained policy, set ``env.commands.motion.motion_file``; for the dance sample,
use ``--motion_dir``.
The output directory contains an ONNX model, a pipeline YAML, initial feedback
state, and ``motion.npz``. Keep these files together. The exported policy outputs
joint targets and the checkpoint's PD gains.

Install Isaac ROS and the G1 driver as described in the
:doc:`visual locomotion deployment guide </source/policy_deployment/07_g1_sim2real/training_and_deploying_a_g1_visual_locomotion_policy>`.
The reference publisher also requires SciPy (``sudo apt-get install python3-scipy``).
After sourcing the ROS environment, run:

.. code-block:: bash

   python3 scripts/deploy/g1_deploy.py \
       --pipeline exported/<task>/<task>.yaml \
       --interface <iface>

The launcher starts the reference publisher when ``motion.npz`` is beside the
pipeline. Use ``--motion`` to select another exported clip with the same joint
order. Follow the existing guide's IMU calibration and operator enable/stop
procedure before engaging the controller.

The actor first tracks the clip's initial pose with zero reference velocity.
Start the motion after the robot is standing:

.. code-block:: bash

   ros2 service call /g1_policy/start_motion std_srvs/srv/Trigger '{}'

The controller blends into motion over one second, plays the clip once, then
blends back to tracking the final pose with zero reference velocity. Choose clips
whose initial and final poses support standing. Each deployment session plays the clip once;
reposition the robot before restarting deployment for another playback.
To return early to a stationary reference:

.. code-block:: bash

   ros2 service call /g1_policy/stand std_srvs/srv/Trigger '{}'

The reference publisher sends a timestamped ``isaac_ros_tensor_msgs/msg/TensorList``
on ``/g1_policy/motion`` at 50 Hz. Each float32 window has shape ``[10, 63]``:
29 joint positions, 29 joint velocities, a WXYZ root quaternion and a blend weight
per frame. Frames are spaced by five control steps, clamped at the clip boundary.
The graph receives pelvis orientation in XYZW order, pelvis-frame angular
velocity, and joint positions/velocities in the order declared in its YAML.
At motion start the publisher aligns the reference heading to the pelvis IMU.

To stop policy control, activate the driver's damping controller:

.. code-block:: bash

   ros2 control switch_controllers \
       --activate freeze_controller \
       --deactivate forward_joint_command_controller safety_controller
