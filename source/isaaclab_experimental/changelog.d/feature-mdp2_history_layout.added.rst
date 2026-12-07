* Added :attr:`~isaaclab_experimental.mdp2.ObservationGroup.history_by_step` and
  :attr:`~isaaclab_experimental.mdp2.ObservationGroup.history_newest_first`, MDP1's ``history_order="time"`` and
  ``history_newest_first``: a concatenated group can hold its histories step by step, as
  ``(history_length, columns)``, and any group from the current step back. The spec's
  :class:`~isaaclab_experimental.mdp2.Columns` give the columns of the first step of a history in the buffer, the
  ``stride`` to the next step, and ``newest_first``, instead of ``size`` and the columns of the whole history. :meth:`~isaaclab_experimental.mdp2.MDPBuilder.add_observation` takes the group's settings as an
  :class:`~isaaclab_experimental.mdp2.ObservationGroup` instead of ``concatenate`` and ``shape``.
