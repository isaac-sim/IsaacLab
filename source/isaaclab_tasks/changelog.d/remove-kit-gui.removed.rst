* Removed the ``kit`` entry of :class:`~isaaclab_tasks.utils.presets.MultiBackendVisualizerCfg`, so the
  ``visualizer=kit`` preset is gone.
* Removed the Kit views of the contrib tasks: ``CoffeeKitBackendCfg`` and the Kit publication of the coffee demo,
  and the Kit spectator camera of the G1 terrain task with its ``camera_eye``, ``camera_target`` and
  ``camera_vfov`` fields; ``prepare_view`` no longer takes a Kit visualizer.
