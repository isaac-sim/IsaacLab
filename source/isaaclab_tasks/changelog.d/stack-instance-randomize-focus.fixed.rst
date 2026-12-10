* Fixed the object-in-focus bookkeeping of the instance-randomized cube-stack task.
  :func:`~isaaclab_tasks.contrib.stack.mdp.stack_events.randomize_rigid_objects_in_focus` rebuilt
  ``env.rigid_objects_in_focus`` from the reset environments only, so a partial reset dropped the
  selections of the other environments and the instance-randomize observations raised an
  ``IndexError`` or read another environment's cubes. The placeholders that these observations return
  before the first reset now also have the shape, dtype and device of the real observations, so the
  observation manager no longer sizes ``object`` and ``cube_orientations`` as 9 values instead of 39 and 12.
