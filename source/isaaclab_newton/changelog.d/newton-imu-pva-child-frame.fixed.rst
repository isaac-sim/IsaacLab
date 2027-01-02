* Fixed scene creation failing when a Newton :class:`~isaaclab.sensors.Imu` or :class:`~isaaclab.sensors.Pva` is mounted
  on a fixed child frame below a rigid body. The child's fixed transform is composed with the configured offset.
