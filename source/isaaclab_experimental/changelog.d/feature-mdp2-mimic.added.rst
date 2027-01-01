* Added :attr:`~isaaclab_experimental.mdp2.Event.resample_interval_on_reset`. With False, an interval event keeps its
  countdown across resets, drawn first at startup, for intervals that may exceed the episodes, as MDP1's flag of that
  name does.
* Added the ``force_matrix_w_history`` field of MDP2 contact sensors with filter objects, the history of the total
  force against each filter object.
