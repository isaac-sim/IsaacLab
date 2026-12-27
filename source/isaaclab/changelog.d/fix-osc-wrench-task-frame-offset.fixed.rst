* Fixed :class:`~isaaclab.controllers.OperationalSpaceController` adding the moment of the commanded force about
  the root-frame origin to an absolute wrench target when the task frame was offset from the root frame. The
  wrench acts at the end-effector, so the commanded joint efforts depended on where the root-frame origin was.
