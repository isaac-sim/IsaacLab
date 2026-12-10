* Removed the windowed Kit app from :class:`~isaaclab_isaacsim.app.KitLauncher`: Kit always starts headless, and the
  ``--livestream`` option and the ``HEADLESS``, ``LIVESTREAM`` and ``PUBLIC_IP`` environment variables are removed.
* Removed ``isaaclab_isaacsim.renderers.visual_material``, whose Fabric material writer only the Kit visualizer used.
