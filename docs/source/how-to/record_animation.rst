:orphan:

Recording Animations of Simulations
===================================

.. currentmodule:: isaaclab

Use Newton RTX to record simulation videos without Isaac Sim. Kit-based USD animation recording has been removed. See
:ref:`kit-removal-migration` for the supported standalone workflows.

Newton RTX video recording
---------------------------

Install the rendering and video extras, then run the recording tutorial:

.. code-block:: bash

   uv run --extra ov --extra video python scripts/tutorials/07_visualizers/run_video_recording.py \
      --example 1 --num_envs 4 --viz newton_rtx

This records the Newton RTX viewport as an MP4 video. The tutorial also demonstrates recording
scene-camera outputs and multiple views. See :doc:`/source/concepts/visualization` for recorder
configuration. Video recording captures rendered frames; it does not produce the time-sampled
USD animation layers.
