* Fixed the joint friction writers of :class:`~isaaclab_isaacsim.assets.Articulation` leaving a preserved dynamic
  friction above a newly written static friction, which PhysX rejects: the dynamic friction is now clamped to the
  static friction.
