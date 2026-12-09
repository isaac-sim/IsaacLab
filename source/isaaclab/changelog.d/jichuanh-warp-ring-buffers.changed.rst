* Changed :class:`~isaaclab.actuators.DelayedPDActuator` and :class:`~isaaclab.actuators.DelayedImplicitActuator` to
  delay their position, velocity and effort targets together in one
  :class:`~isaaclab.utils.buffers.DelayBufferWarp`, so they are now
  :attr:`~isaaclab.actuators.ActuatorBase.capturable`.
* Changed :attr:`~isaaclab.managers.TerminationManager.dones` to return one tensor that each
  :meth:`~isaaclab.managers.TerminationManager.compute` writes in place.
* Changed :class:`~isaaclab.envs.ManagerBasedRLEnv` and :class:`~isaaclab.envs.ManagerBasedEnv` to reset the scene
  by an environment mask passed to ``_reset_idx``: the step passes
  :attr:`~isaaclab.managers.TerminationManager.dones_wp`, and :meth:`~isaaclab.envs.ManagerBasedEnv.reset` and
  :meth:`~isaaclab.envs.ManagerBasedEnv.reset_to` convert their indices to a mask once. An override of
  ``_reset_idx`` without an ``env_mask`` parameter is called with the indices alone, as before.
