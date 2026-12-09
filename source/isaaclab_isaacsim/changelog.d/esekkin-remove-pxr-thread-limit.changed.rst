* Stopped setting ``PXR_WORK_THREAD_LIMIT`` in :class:`~isaaclab_isaacsim.app.KitLauncher` during
  distributed launches, as ``SimulationApp`` manages the OpenUSD worker thread limit directly.
