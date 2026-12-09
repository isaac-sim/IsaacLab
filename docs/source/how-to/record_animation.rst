:orphan:

Recording Animations of Simulations
===================================

.. currentmodule:: isaaclab

Use Newton RTX to record rendered video or OVPhysX to capture physics data for inspection and playback.

Newton RTX video recording
---------------------------

Install the rendering and video extras, then run the recording tutorial:

.. code-block:: bash

   uv run --extra ov --extra video python scripts/tutorials/07_visualizers/run_video_recording.py \
      --example 1 --num_envs 4 --viz newton_rtx

This records the Newton RTX viewport as an MP4 video. The tutorial also demonstrates recording
scene-camera outputs and multiple views. See :doc:`/source/concepts/visualization` for recorder
configuration. Video recording captures rendered frames; it does not produce time-sampled
USD layers.


Live OVD capture with kit-less OVPhysX
--------------------------------------

Use ``OvPhysxCfg(ovd_recording_capable=True)`` before the first native PhysX instance is created.
By default, Isaac Lab inherits the SDK setting, which is off in a fresh process. After the scene's
initial reset completes, get the native OVPhysX handle with
``sim.backend_manager.get_physx_instance()``. Call ``start_recording()`` with an OVD destination and
``stop_recording()`` on the stepping thread between completed steps.

For multiple captures in a job, let the simulation code choose when to start and stop each capture.
Only one capture per process can be active at a time. After stopping, the simulation can keep stepping
and start another capture with a different destination.

See :ref:`ovphysx-live-ovd-recording` for a runnable headless example, destination options, and the
recording lifetime.

Inspect an OVPhysX capture
~~~~~~~~~~~~~~~~~~~~~~~~~~

A live capture is a physics recording for inspection. Use an external reader to examine the file.
With the PhysX SDK's ``ovd-inspect`` tool installed, summarize the recording to find its scenes and
completed frames.

.. code-block:: bash

   ovd-inspect summary captures/late.ovd

The `SDK inspection guide <https://nvidia-omniverse.github.io/PhysX/ovphysx/0.8.0/tutorials/omnipvd_recording.html#headless-capture-and-investigation>`_
shows how to inspect an object's recorded values.

Play an OVPhysX capture without Kit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run the :ref:`headless recording example <ovphysx-live-ovd-recording>` to create
``captures/late.ovd``. Download the Windows or Linux x86_64 archive from the
`standalone OVD Viewer release <https://github.com/NVIDIA-Omniverse/omniverse-labs/releases/tag/ovdnext-v0.2.21>`_
and extract it. Start ``OvdNext.cmd`` on Windows or ``./OvdNext.sh`` on Linux.

1. Choose **Open capture** and select ``captures/late.ovd`` from the directory where you ran the example.
   You can also pass the capture path as the launcher's first argument.
2. Select **Post-sim** and press **Play** to watch the cube fall. Press the same button again to pause.
3. While paused, drag the timeline marker forward or backward to inspect the cube at a different step.

The video shows how to play, pause, and scrub a Franka Panda recording in the standalone OVD Viewer.

.. raw:: html

   <video controls playsinline preload="metadata" style="width:100%;" aria-label="Franka Panda recording in the OVD Viewer">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/how_to/ovphysx/franka_ovd_playback.mp4" type="video/mp4">
   </video>

For visual playback in a compatible Kit application,
enable the OmniPVD extension and follow its `OVD import instructions <https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/ux/source/omni.physx.pvd/docs/dev_guide/physx_visual_debugger.html#loading-an-ovd-file-from-the-file-import-menu>`_.
