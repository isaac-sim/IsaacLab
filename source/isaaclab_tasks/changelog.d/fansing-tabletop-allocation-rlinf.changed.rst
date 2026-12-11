* Changed :class:`~isaaclab_tasks.contrib.heterogeneous_tasks.mdp.task_success` to no longer require an upright
  target or, for containment, the object's bottom below the container's rim. An object that rests on a tilted
  target or on top of a container's rim now counts as placed.
* Changed :class:`~isaaclab_tasks.contrib.heterogeneous_tasks.mdp.task_success` to no longer refuse an object
  that also touches the table. Objects reach the table through thin bowl and tray floors, which refused
  placements that were inside the target.
