* Fixed the object-in-focus bookkeeping of the instance-randomized cube-stack task.
  :class:`~isaaclab_tasks.contrib.stack.mdp.stack_events.randomize_rigid_objects_in_focus` rebuilt
  ``env.rigid_objects_in_focus`` from the reset environments only, so a partial reset dropped the
  selections of the other environments and the instance-randomize observations raised an
  ``IndexError`` or read another environment's cubes. The event is now a class term that creates
  ``env.rigid_objects_in_focus`` as a ``(num_envs, num_collections)`` tensor before the observation manager
  sizes its terms, so ``object`` and ``cube_orientations`` are no longer sized as 9 values instead of 39 and 12.
