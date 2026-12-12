* Added :attr:`~isaaclab_newton.assets.MPMObjectCfg.streaming` with
  :class:`~isaaclab_newton.assets.StreamingCfg` and :class:`~isaaclab_newton.assets.ParticleCacheCfg`, and the
  :class:`~isaaclab_newton.sim.spawners.mpm.StreamingMPMGridCfg` spawner, to simulate a pool of MPM particles
  that follows anchor bodies and can keep the sand it leaves behind. The pool rests on the
  collision shapes named by ``StreamingCfg.surface_prim_path``, and ``ParticleCacheCfg.cache_property`` selects the
  particle properties that saved tiles keep. The object creates the pool when the solver is initialized,
  gives it as :attr:`~isaaclab_newton.assets.MPMObject.streaming_pool` and resets it with the object.
