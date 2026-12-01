* Deprecated acquiring an :class:`~isaaclab_ov.renderers.OVRTXBackendCfg` engine without the ``sim`` keyword.
  Pass the simulation as ``SimulationContext.get_or_create_backend(cfg, sim=sim)``; without it, the engine uses
  the current simulation.
