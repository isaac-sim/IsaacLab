* Fixed :func:`~isaaclab_experimental.mdp2.restore` silently casting checkpointed state of another dtype; it now
  raises :class:`ValueError`. :func:`~isaaclab_experimental.mdp2.migrate` warns when a state that changed dtype starts
  over instead of dropping it silently.
