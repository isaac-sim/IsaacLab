* Fixed the sign of the contact force feedback in :class:`~isaaclab.envs.mdp.actions.OperationalSpaceControllerAction`
  (``contact_wrench_stiffness_task``). The term passed the force acting on the end-effector to the controller instead of
  the force that the end-effector exerts, so the feedback pushed the contact force away from the command.
* Corrected the documented sign of ``current_ee_force_b`` in
  :meth:`~isaaclab.controllers.OperationalSpaceController.compute`. It is the force that the end-effector exerts, not
  the force acting on it.
