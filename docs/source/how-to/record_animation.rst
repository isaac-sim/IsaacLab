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

Kit-less OVPhysX can record physics state to an OVD file while the simulation keeps stepping.
See :ref:`ovphysx-live-ovd-recording` for the setup and a headless example that writes
``captures/late.ovd``.

Inspect an OVPhysX capture
~~~~~~~~~~~~~~~~~~~~~~~~~~

With the PhysX SDK's ``ovd-inspect`` tool installed, summarize a capture's scenes and completed frames:

.. code-block:: bash

   ovd-inspect summary captures/late.ovd

The `SDK inspection guide <https://nvidia-omniverse.github.io/PhysX/ovphysx/0.8.0/tutorials/omnipvd_recording.html#headless-capture-and-investigation>`_
shows how to inspect an object's recorded values.

Play an OVPhysX capture without Kit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Open the capture in the
`standalone OVD Viewer <https://github.com/NVIDIA-Omniverse/omniverse-labs/releases/tag/ovdnext-v0.2.21>`_
(``OvdNext.cmd`` on Windows, ``./OvdNext.sh`` on Linux), then use **Post-sim** playback to play,
pause, and scrub the timeline, as in this Franka Panda recording:

.. raw:: html

   <video controls playsinline preload="metadata" style="width:100%;" aria-label="Franka Panda recording in the OVD Viewer">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/how_to/ovphysx/franka_ovd_playback.mp4" type="video/mp4">
   </video>

For visual playback in a compatible Kit application,
enable the OmniPVD extension and follow its `OVD import instructions <https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/ux/source/omni.physx.pvd/docs/dev_guide/physx_visual_debugger.html#loading-an-ovd-file-from-the-file-import-menu>`_.
