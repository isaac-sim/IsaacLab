* Added :meth:`~isaaclab_ov.assets.Articulation.invalidate_state_mask` and
  :meth:`~isaaclab_ov.assets.RigidObject.invalidate_state_mask`.
* Added :func:`~isaaclab_ov.envs.mdp.events.write_material_properties`, which writes the materials of rows of a
  material binding and keeps the stiffness of compliant contacts, for
  :class:`~isaaclab_ov.envs.mdp.events.randomize_rigid_body_material`, and
  :class:`~isaaclab_ov.envs.mdp.events.RigidBodyMaterialWriter`, which writes the materials of an asset in the masked
  worlds.
