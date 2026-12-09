* Changed :class:`~isaaclab.actuators.DelayedPDActuator` and :class:`~isaaclab.actuators.DelayedImplicitActuator` to
  delay their position, velocity and effort targets together in one
  :class:`~isaaclab.utils.buffers.DelayBufferWarp`, so they are now
  :attr:`~isaaclab.actuators.ActuatorBase.capturable`.
* Changed :attr:`~isaaclab.managers.TerminationManager.dones` to return one tensor that each
  :meth:`~isaaclab.managers.TerminationManager.compute` writes in place.
* Changed :class:`~isaaclab.envs.ManagerBasedRLEnv` to reset the scene by the termination mask. Its step passes the
  mask to an override of ``_reset_idx`` that takes ``env_mask`` and calls an override without it with the indices
  alone, as before; indices given alone are converted to a mask once.
