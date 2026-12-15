* Fixed :meth:`~isaaclab.managers.ObservationManager.get_active_iterable_terms` reporting values from other terms
  for groups with ``history_order="time"``. Each term's values are now read through
  :attr:`~isaaclab.managers.ObservationManager.group_obs_term_layout`, oldest history sample first.
