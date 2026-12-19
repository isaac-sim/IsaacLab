* Deprecated the ``positions_delay_buffer``, ``velocities_delay_buffer`` and ``efforts_delay_buffer`` attributes of
  :class:`~isaaclab.actuators.DelayedPDActuator` and :class:`~isaaclab.actuators.DelayedImplicitActuator`. They return
  the internal :class:`~isaaclab.utils.buffers.DelayBufferWarp` that delays all three targets as one
  ``(num_envs, 3, num_joints)`` sample.
