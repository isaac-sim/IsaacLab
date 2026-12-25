* Added :class:`~isaaclab_newton.sensors.MultiSolverContactSensor`,
  :class:`~isaaclab_newton.sensors.MultiSolverContactSensorCfg` and
  :class:`~isaaclab_newton.sensors.MultiSolverContactSensorData`, a contact sensor for bodies under a coupled
  solver. It reports the force that each solver of the coupled solver puts on each body
  (:attr:`~isaaclab_newton.sensors.MultiSolverContactSensorData.solver_forces_w`): the contact force from the
  body's source solver, the solver that owns it (for every solver that reports contact forces), and the force the
  other solver puts on it through the coupling (MPM sand or snow, VBD cloth, cables or soft bodies). Their sum is the net force, with the same data,
  history and air and contact times as :class:`~isaaclab_newton.sensors.ContactSensor`.
* Added :func:`~isaaclab_newton.physics.coupling.coupling_body_wrenches` to read the wrenches that the coupling put
  on the model's bodies in the last step.
* Added :attr:`~isaaclab_newton.physics.coupling.CouplerSolver.entry_bodies`, the bodies that each entry of a
  coupled solver owns.
* Added :meth:`~isaaclab_newton.physics.coupling.CouplerSolver.request_entry_contact_forces` to make an entry of a
  coupled solver report the forces of the contacts it resolves.
