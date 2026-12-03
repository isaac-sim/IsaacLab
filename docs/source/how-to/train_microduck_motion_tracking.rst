:orphan:

.. _microduck-motion-tracking:

Training a MicroDuck Motion-Tracking Policy
===========================================

``Isaac-Motion-Tracking-MicroDuck`` trains the 14-joint MicroDuck to follow a
reference motion using RSL-RL PPO, Newton's MuJoCo Warp solver, and native BAM actuators.
The default reference and pretrained policy are Hip-hop Shuffle. Each policy tracks one clip.

.. raw:: html

   <video autoplay loop muted playsinline controls preload="metadata" style="width:100%; display:block;">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/environments/previews/locomotion/microduck_shuffle.mp4" type="video/mp4">
   </video>

Train and play
--------------

Follow the :doc:`Isaac Lab installation </source/isaaclab/installation>` for Newton,
then install the training dependencies:

.. code-block:: bash

   uv sync --extra rsl-rl --extra video

The :ref:`Command Builder <environment-browser>` lists
``Isaac-Motion-Tracking-MicroDuck``. Select **Train** or **Play** with **rsl_rl**
and leave **presets** at **default**; for playback, **Use Pre-trained Checkpoint**
selects the Shuffle policy. The task uses a fixed Newton backend.

Train the default Shuffle reference:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl \
       --task Isaac-Motion-Tracking-MicroDuck \
       --num_envs 1024 --max_iterations 30000 --seed 42

Play the pretrained policy:

.. code-block:: bash

   uv run isaaclab play --rl_library rsl_rl \
       --task Isaac-Motion-Tracking-MicroDuck \
       --num_envs 1 --checkpoint pretrained --viz newton_gl

For local files, replace ``pretrained`` with the checkpoint path and append
``env.commands.motion.motion_file=/absolute/path/to/microduck_hiphop_shuffle.npz``.
The checkpoint and reference must match. Training outputs are saved under
``logs/rsl_rl/microduck_motion_tracking/<run>/``.

Record
------

Record the Shuffle clip without opening a viewer:

.. code-block:: bash

   uv run isaaclab play --rl_library rsl_rl \
       --task Isaac-Motion-Tracking-MicroDuck \
       --num_envs 1 --checkpoint pretrained --video --video_length 387 \
       env.commands.motion.sampling_mode=start env.commands.motion.debug_vis=False

Recordings are saved under the checkpoint's run directory in ``videos/play/``.
This starts at frame zero without changing the task's tracking termination conditions.
See :doc:`Recording Videos </source/how-to/record_video>` for camera and output options.

Assets
------

The default assets are downloaded and cached on first use from the Isaac Lab asset root:

* Reference: `Motions/MicroDuck/v1/microduck_hiphop_shuffle.npz
  <https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Motions/MicroDuck/v1/microduck_hiphop_shuffle.npz>`__.
* Pretrained policy: `PretrainedCheckpoints/rsl_rl/Isaac-Motion-Tracking-MicroDuck_newtonmjwarp_none_rsl_rl.pt
  <https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Motion-Tracking-MicroDuck_newtonmjwarp_none_rsl_rl.pt>`__.

The 50 Hz reference is retargeted from Bones / BONES-SEED's
``dance_hiphop_shuffle_square_R_fast_002__A318.bvh``,
released with `NVIDIA SOMA Retargeter <https://github.com/NVIDIA/soma-retargeter/tree/main/assets/motions/bvh>`__.
The motion samples retain the `NVIDIA Sample Data Evaluation License
<https://github.com/NVIDIA/soma-retargeter/blob/main/assets/motions/LICENSE.txt>`__ and source attribution,
separately from the Isaac Lab code license.
