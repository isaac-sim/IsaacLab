* Added :meth:`~isaaclab.assets.BaseArticulation.invalidate_state_mask` and
  :meth:`~isaaclab.assets.BaseRigidObject.invalidate_state_mask`, which do the work that state writes skip with
  ``skip_forward``, so that several writes can share it.
* Added ``strata`` and ``balance_iterations`` to :class:`~isaaclab.envs.reset.ResetStateSampler`, which balance the
  draws over the axes of the strata of the entries, such as reset strategies and objects, by iterative proportional
  fitting inside CUDA graphs, and :attr:`~isaaclab.envs.reset.ResetStateSampler.stratum_probabilities`.
* Added :meth:`~isaaclab.physics.PhysicsManager.supports_write_capture`, whether a CUDA graph can record the assets'
  masked state writes, and :attr:`~isaaclab.renderers.BaseRenderer.is_graphable`, whether it can record a renderer's
  resets and renders.
