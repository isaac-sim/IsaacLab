* Added :class:`~isaaclab_newton.sensors.CoupledContactSensor` and
  :class:`~isaaclab_newton.sensors.CoupledContactSensorCfg`, a contact sensor for proxy-coupled solvers. It reports
  the force that the material of the other solver (MPM sand or snow, VBD cloth, cables or soft bodies) puts on each
  body, with the same data, history and air and contact times as
  :class:`~isaaclab_newton.sensors.ContactSensor`.
* Added :func:`~isaaclab_newton.physics.coupling.proxy_body_forces` to read the feedback wrenches of one proxy
  direction on its source bodies.
