* Fixed the root state writers of :class:`~isaaclab_ov.assets.Articulation` and
  :class:`~isaaclab_ov.assets.RigidObject` refreshing their cached root state from the simulation before writing
  it. A stale cache overwrote the input when it was the asset's own data buffer, and the refresh cost a read.
* Fixed :meth:`~isaaclab_ov.assets.Articulation.write_joint_friction_coefficient_to_sim_mask` and its index variant
  leaving a preserved dynamic friction above a newly written static friction, which PhysX rejects: the dynamic
  friction is now clamped to the static friction.
