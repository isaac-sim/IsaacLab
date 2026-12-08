* Fixed :func:`~isaaclab.utils.io.dump_yaml` writing slices, such as the default index selections of
  :class:`~isaaclab.managers.SceneEntityCfg`, with the Python-specific ``!!python/object/apply:builtins.slice`` tag
  that :func:`~isaaclab.utils.io.load_yaml` could not read back, so the ``params/env.yaml`` written by the training
  scripts failed to load. Slices are now written as ``"slice(start,stop,step)"`` strings.
