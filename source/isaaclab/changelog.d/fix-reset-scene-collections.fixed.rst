* Fixed :func:`~isaaclab.envs.mdp.reset_scene_to_default` leaving every
  :class:`~isaaclab.assets.RigidObjectCollection` where the last episode ended. The event now restores the default
  poses and velocities of the collection's objects, as it does for the other assets.
