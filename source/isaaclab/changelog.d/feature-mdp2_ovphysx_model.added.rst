* Added :meth:`~isaaclab.assets.BaseArticulation.invalidate_state_mask` and
  :meth:`~isaaclab.assets.BaseRigidObject.invalidate_state_mask`, which do the work that state writes skip with
  ``skip_forward``, so that several writes can share it.
* Added :class:`~isaaclab.envs.reset.BalancedStrataScore` and :class:`~isaaclab.envs.reset.BalancedStrataScoreCfg`,
  a sampling score that balances the weighted scores it wraps over the axes of the entries' strata, a metric, such as
  reset strategies and objects, by iterative proportional fitting inside CUDA graphs, with
  :attr:`~isaaclab.envs.reset.BalancedStrataScore.stratum_probabilities`.
* Added :meth:`~isaaclab.physics.PhysicsManager.supports_write_capture`, whether a CUDA graph can record the assets'
  masked state writes, and :attr:`~isaaclab.renderers.BaseRenderer.is_graphable` and
  :attr:`~isaaclab.renderers.BaseRenderer.is_reset_graphable`, whether it can record a renderer's renders and resets.
* Added :func:`~isaaclab.envs.mdp.events.actuator_gain_groups` and
  :func:`~isaaclab.envs.mdp.events.actuator_group_gains`, which resolve the actuator groups that have PD gains and
  read each group's gains where it keeps them, for :class:`~isaaclab.envs.mdp.events.randomize_actuator_gains` and
  its MDP2 counterpart.
* Added :func:`~isaaclab.envs.mdp.events.get_backend_events`, which selects the physics backend's event
  implementations from a simulation, for MDP1's backend-dispatched events and MDP2's.
