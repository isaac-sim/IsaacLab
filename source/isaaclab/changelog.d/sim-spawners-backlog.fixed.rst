* Fixed :func:`~isaaclab.sim.utils.find_global_fixed_joint_prim` missing an MJCF fixed-base joint whose world
  endpoint targets the asset's non-rigid Xform, so ``fix_root_link=True`` no longer adds a second world joint.
* Fixed ``fix_root_link=True`` raising ``RuntimeError`` in :func:`~isaaclab.sim.schemas.modify_articulation_root_properties`
  when the root link's ``NewtonArticulationRootAPI`` properties come from a referenced layer. The former root's
  properties are now blocked instead of removed, which also hides referenced opinions.
* Fixed :func:`~isaaclab.sim.utils.resolve_matching_prims_from_source` traversing the whole stage without a clone
  plan. A concrete path is looked up directly, and an expression walks only its source instance.
* Fixed :meth:`~isaaclab.sim.SimulationContext.set_camera_view` passing non-tuple sequences to visualizers, and
  widened its type hints to float sequences.
* Fixed startup activity labels staying active when a :class:`~isaaclab.utils.timer.Timer` fails to start or stop.
* Fixed :func:`~isaaclab.utils.logger.configure_logging` truncating the log file when reconfigured within the
  same second.
