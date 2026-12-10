* Removed the Kit environment windows and widgets: the ``isaaclab.envs.ui`` and ``isaaclab.ui.widgets`` modules,
  the ``ui_window_class_type`` field of the environment configs, and the ``manager_visualizers`` attribute of the
  environments. Live plots in the Newton, Rerun and Viser visualizers are unchanged.
* Removed the ``kit`` visualizer type: ``--viz kit``, the ``viz:kit`` video source and the ``kit`` choice of
  :class:`~isaaclab.benchmark.BenchmarkLauncherConfig` visualizers. Use ``--viz newton`` and ``viz:newton``.
* Removed livestreaming: the ``livestream`` launcher argument, the ``LIVESTREAM`` environment variable and the
  ``livestream`` field of :class:`~isaaclab.benchmark.BenchmarkLauncherConfig`. Use the Rerun or Viser visualizer
  for remote viewing.
