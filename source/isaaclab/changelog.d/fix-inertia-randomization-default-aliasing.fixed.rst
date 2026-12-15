* Fixed :class:`~isaaclab.envs.mdp.randomize_rigid_body_inertia` modifying its cached default inertia when called
  for all environments and bodies, which made repeated randomizations accumulate instead of starting from the defaults.
