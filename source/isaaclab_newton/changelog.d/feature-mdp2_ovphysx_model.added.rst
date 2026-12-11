* Added :meth:`~isaaclab_newton.assets.Articulation.invalidate_state_mask` and
  :meth:`~isaaclab_newton.assets.RigidObject.invalidate_state_mask`.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.supports_write_capture`, which is ``True``, and
  :attr:`~isaaclab_newton.renderers.NewtonWarpRenderer.is_graphable`, which is ``True`` unless it ray traces with OptiX,
  and :attr:`~isaaclab_newton.renderers.NewtonWarpRenderer.is_reset_graphable`, which is ``True``.
* Added :func:`~isaaclab_newton.envs.mdp.events.rigid_body_material_bindings`, which binds the friction and
  restitution of an asset's collision shapes in Newton's model for
  :class:`~isaaclab_newton.envs.mdp.events.randomize_rigid_body_material`, and
  :class:`~isaaclab_newton.envs.mdp.events.RigidBodyMaterialWriter`, which writes them in the masked worlds inside
  CUDA graphs.
