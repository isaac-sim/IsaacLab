* Added :meth:`~isaaclab_newton.sim.spawners.mpm.MPMGridCfg.get_max_active_cell_count` and
  :meth:`~isaaclab_newton.sim.spawners.mpm.MPMGridCfg.get_max_surface_cell_count`, which estimate from the
  particle box the cells to reserve per environment for
  :attr:`~isaaclab_newton.physics.MPMSolverCfg.max_active_cell_count` and
  :attr:`~isaaclab_newton.sim.spawners.mpm.ParticleSurfaceCfg.max_grid_cells`, and
  :meth:`~isaaclab_newton.sim.spawners.mpm.MPMGridCfg.get_particle_count`.
* Added :attr:`~isaaclab_newton.assets.MPMObject.env_ids` and
  :meth:`~isaaclab_newton.assets.MPMObject.instance_ids`. An MPM object can now be given to only some of the
  environments of a scene through :attr:`~isaaclab.cloner.CloneCfg.clone_combinations`; its reset skips the
  environments that do not hold it.
