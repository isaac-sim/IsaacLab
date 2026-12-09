* Changed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_material` to draw from ``num_buckets`` evenly
  spaced values of each range, a required parameter as in MDP1, so that PhysX, which holds at most 64000 materials,
  can create them all. The friction sets both the static and the dynamic friction.
* Changed :class:`~isaaclab_experimental.envs.InteractiveSceneData` to commit the joint and root state on every
  backend through the assets' ``write_*_to_sim_mask`` methods, and ``gravity_w`` through
  :meth:`~isaaclab.physics.PhysicsManager.set_gravity_mask`, instead of writing Newton's solver state itself.
* Changed :meth:`~isaaclab_experimental.envs.InteractiveSceneData.commit` to write each field with
  ``skip_forward`` and invalidate each written asset once, through ``invalidate_state_mask``.
* Changed :meth:`~isaaclab_experimental.envs.InteractiveSceneData.refresh` to read only the asset fields that terms
  bind, on backends that read asset data from the simulation when it is read, such as OvPhysX.
