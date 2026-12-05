* Fixed :class:`isaaclab_tasks.core.lift.mdp.reset_to_grasp` failing when a sensor is declared on
  the object prim: such sensors share the object's path but spawn nothing, so they are no longer
  taken for object variants.
