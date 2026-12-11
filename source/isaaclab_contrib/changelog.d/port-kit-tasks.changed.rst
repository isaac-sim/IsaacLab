* Changed :class:`~isaaclab_contrib.assets.Multirotor` to build on the OVPhysX articulation of ``isaaclab_ov``
  instead of the Isaac Sim one, so it runs without Kit. The thrust wrench now goes through the instantaneous wrench
  composer, so a wrench set on the permanent wrench composer is applied as well; before, it was ignored.
