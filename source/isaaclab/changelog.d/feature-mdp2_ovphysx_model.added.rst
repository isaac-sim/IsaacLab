* Added :meth:`~isaaclab.assets.BaseArticulation.invalidate_state_mask` and
  :meth:`~isaaclab.assets.BaseRigidObject.invalidate_state_mask`, which do the work that state writes skip with
  ``skip_forward``, so that several writes can share it.
* Added ``strata`` to :class:`~isaaclab.envs.reset.ResetStateSampler` and
  :attr:`~isaaclab.envs.reset.ResetStateSamplerCfg.balance_iterations`, which balance the draws over the axes of the
  strata of the entries, such as reset strategies and objects, by iterative proportional fitting inside CUDA graphs,
  and :attr:`~isaaclab.envs.reset.ResetStateSampler.stratum_probabilities`.
