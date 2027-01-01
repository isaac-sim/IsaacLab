* Added typed constructors to all MDP2 terms, such as ``mdp.base_lin_vel(robot)`` and
  ``mdp.track_lin_vel_xy_exp(robot, mdp2.commands.base_velocity, std=0.5)``. Binding their inputs explicitly still works.
* Added support in :func:`~isaaclab_experimental.mdp2.typed_term` for terms that read commands, quantities, the scene
  or several entities.
* Added the ``normal_force_matrix_w`` argument to ``mdp.resting_on`` to judge support by the total force, with friction.
