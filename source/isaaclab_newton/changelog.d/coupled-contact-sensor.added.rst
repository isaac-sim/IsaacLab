* Added :class:`~isaaclab_newton.sensors.CoupledContactSensor` and
  :class:`~isaaclab_newton.sensors.CoupledContactSensorCfg`, a contact sensor for coupled solvers. It reports the
  force on each body as the sum of the force that the other entries of the coupled solver (MPM sand or snow, VBD
  cloth, cables or soft bodies) put on it and the force of the rigid contacts of the MJWarp entries, with the same
  data, history and air and contact times as :class:`~isaaclab_newton.sensors.ContactSensor`.
* Added :func:`~isaaclab_newton.physics.coupling.coupling_body_wrenches` to read the wrenches that the coupling put
  on the model's bodies in the last step.
