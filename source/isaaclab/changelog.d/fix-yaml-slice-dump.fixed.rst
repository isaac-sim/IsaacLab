* Fixed :func:`~isaaclab.utils.io.dump_yaml` writing slices, such as the default index selections of
  :class:`~isaaclab.managers.SceneEntityCfg`, as pickled Python objects that :func:`~isaaclab.utils.io.load_yaml`
  could not read back, so the ``params/env.yaml`` written by the training scripts failed to load. Slices are now
  written as ``"slice(start,stop,step)"`` strings.
