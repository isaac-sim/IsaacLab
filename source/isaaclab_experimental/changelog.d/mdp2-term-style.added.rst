* Added typed constructors to the MDP2 terms that read one entity, such as ``mdp.base_lin_vel(robot)`` and
  ``mdp.joint_torques_l2(robot.joints(".*"), weight=-1e-5)``. Binding their inputs explicitly still works.
