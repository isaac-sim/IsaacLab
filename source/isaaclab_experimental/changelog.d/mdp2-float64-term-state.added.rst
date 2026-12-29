* Added :attr:`~isaaclab_experimental.mdp2.State.dtype`, so that terms can keep state in ``float64``, such as filter
  states and accumulators whose increments ``float32`` would lose. Observations, rewards, and actions stay
  ``float32``.
