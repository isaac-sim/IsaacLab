* Changed :meth:`~isaaclab_isaacsim.app.KitLauncher.add_launcher_args` to add only the Kit options
  (``--livestream``, ``--experience``, ``--kit_args`` and the animation recording options). Use
  :func:`isaaclab.app.add_launcher_args`, which adds these and the device, logging, reproducibility and
  visualizer options.
