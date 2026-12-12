* Added :attr:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg.reflections`,
  :attr:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg.observations` and :attr:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg.actions`,
  which describe symmetry augmentation by reflection planes and the data pattern of each observation and action term,
  such as vector components, joints, bodies, rays or images. Joints take their signs from their asset's joint axes,
  and their axes and default positions must reflect onto their mirror joints'.
* Added :func:`~isaaclab_rl.rsl_rl.compile_symmetry`, which compiles them once from the environment's term layout into
  one gather per observation group and combination of reflections, and rejects patterns that do not match the terms.
