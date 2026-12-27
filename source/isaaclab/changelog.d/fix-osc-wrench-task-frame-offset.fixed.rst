* Fixed :class:`~isaaclab.controllers.OperationalSpaceController` adding the moment of the commanded force about
  the root-frame origin to an absolute wrench target when the task frame was offset from the root frame. The added
  moment made the commanded joint efforts depend on where the root-frame origin was.
