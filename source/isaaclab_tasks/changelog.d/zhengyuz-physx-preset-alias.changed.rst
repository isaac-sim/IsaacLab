* Changed the ``physx`` preset name to select a preset's ``ovphysx`` field when the preset declares no ``physx`` field,
  so :class:`~isaaclab_tasks.utils.hydra.PresetCfg` subclasses declare only ``ovphysx`` instead of a
  ``physx = ovphysx`` alias. Selecting ``physx`` emits no warning.
