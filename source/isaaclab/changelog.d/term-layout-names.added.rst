* Added :attr:`~isaaclab.managers.ObservationManager.group_obs_term_layout`, the position of each value of each
  observation term in its group's output, including history samples and time-major ordering.
* Added :attr:`~isaaclab.managers.ActionTerm.action_names`, the names of a term's action components in the order of
  its action vector, or None when the term leaves them unnamed. :class:`~isaaclab.envs.mdp.actions.JointAction`,
  :class:`~isaaclab.envs.mdp.actions.JointPositionToLimitsAction` and
  :class:`~isaaclab.envs.mdp.actions.FixedTendonPositionAction` name them by their resolved joints or tendons, as the
  task-space terms already name their coordinates.
