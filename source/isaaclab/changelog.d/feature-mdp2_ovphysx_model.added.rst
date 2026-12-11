* Added :meth:`~isaaclab.assets.BaseArticulation.invalidate_state_mask` and
  :meth:`~isaaclab.assets.BaseRigidObject.invalidate_state_mask`, which do the work that state writes skip with
  ``skip_forward``, so that several writes can share it.
* Added :class:`~isaaclab.envs.reset.BalancedStrataScore` and :class:`~isaaclab.envs.reset.BalancedStrataScoreCfg`,
  a sampling score that balances the weighted scores it wraps over the axes of the entries' strata, a metric, such as
  reset strategies and objects, by iterative proportional fitting inside CUDA graphs, with
  :attr:`~isaaclab.envs.reset.BalancedStrataScore.stratum_probabilities`.
* Added :meth:`~isaaclab.physics.PhysicsManager.supports_write_capture`, whether a CUDA graph can record the assets'
  masked state writes, and :attr:`~isaaclab.renderers.BaseRenderer.is_graphable`, whether it can record a renderer's
  resets and renders.
