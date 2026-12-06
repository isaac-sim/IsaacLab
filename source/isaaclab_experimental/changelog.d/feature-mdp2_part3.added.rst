* Added :attr:`~isaaclab_experimental.mdp2.ObservationGroup.shape`, which observes a concatenated group in a shape,
  such as stacked camera frames of shape ``(channels, height, width)`` for a convolutional policy.
* Added :data:`~isaaclab_experimental.mdp2.mdp.reset_joints`, which sets the joint state to its default times a
  uniform ``scale`` plus a uniform ``offset``, each a (position, velocity) pair of ranges.
* Added :attr:`~isaaclab_experimental.mdp2.Term.params`, defaults of params that a use may leave out, also for
  ``wp.func`` hooks.
