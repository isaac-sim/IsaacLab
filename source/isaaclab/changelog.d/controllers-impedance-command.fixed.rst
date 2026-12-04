* Fixed the ``"variable"`` and ``"variable_kp"`` impedance modes of
  :class:`~isaaclab.controllers.joint_impedance.JointImpedanceController` and
  :class:`~isaaclab.controllers.operational_space.OperationalSpaceController` clamping the commanded impedance
  parameters in place. This wrote the clamped values back into the caller's command tensor, and
  ``set_command`` raised for commands that are broadcast or carry a gradient. The command is now only read, without retaining its autograd graph in controller state.
* Fixed the ``"variable_kp"`` impedance mode of
  :class:`~isaaclab.controllers.joint_impedance.JointImpedanceController` ignoring
  :attr:`~isaaclab.controllers.joint_impedance_cfg.JointImpedanceControllerCfg.damping_ratio` and always using
  critical damping. A ``damping_ratio`` other than 1.0 now changes the velocity gains in this mode.
* Fixed :class:`~isaaclab.controllers.operational_space.OperationalSpaceController` synchronizing with the GPU on
  every :meth:`~isaaclab.controllers.operational_space.OperationalSpaceController.set_command` call in the
  ``"variable_kp"`` impedance mode.
