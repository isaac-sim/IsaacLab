* Fixed :func:`~isaaclab.envs.mdp.rewards.body_ang_vel_xy_l2` returning a ``(num_envs, 3)`` tensor of mixed body
  rates when more than one body is selected, including with the default ``SceneEntityCfg("robot")``. The term now
  returns one value per environment, the squared roll and pitch rates summed over the selected bodies.
