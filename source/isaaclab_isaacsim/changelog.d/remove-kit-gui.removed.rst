* Removed the windowed Kit app from :class:`~isaaclab_isaacsim.app.KitLauncher`: Kit always starts headless, and the
  ``--livestream`` option and the ``HEADLESS``, ``LIVESTREAM`` and ``PUBLIC_IP`` environment variables are removed.
* Removed animation recording, which needed the windowed Kit app: the ``--anim_recording_enabled``,
  ``--anim_recording_start_time`` and ``--anim_recording_stop_time`` launcher options and the PhysX
  ``AnimationRecorder``.
* Removed ``isaaclab_isaacsim.renderers.visual_material``, whose Fabric material writer only the Kit visualizer used.
* Removed ``isaaclab_isaacsim.renderers.kit_viewport_utils``, which only the Kit visualizer used.
