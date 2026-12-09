* Changed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_material` to draw one value per world and
  body, which every shape of the body takes, from ``num_buckets`` evenly spaced values of each range, a required
  parameter as in MDP1, so that PhysX, which holds at most 64000 materials, can create them all. It sets the materials
  through the assets' ``set_materials_mask``, so it randomizes any bodies on OvPhysX and runs inside CUDA graphs on
  Newton. The friction sets both the static and the dynamic friction.
* Changed the MDP builder to run hooks that take scene entities between the CUDA graphs on scenes whose commit cannot
  be captured, such as OvPhysX's, whose asset writes synchronize with the host.
* Changed :class:`~isaaclab_experimental.envs.InteractiveSceneData` to commit the joint and root state on every
  backend through the assets' ``write_*_to_sim_mask`` methods, and ``gravity_w`` through
  :meth:`~isaaclab.physics.PhysicsManager.set_gravity_mask`, instead of writing Newton's solver state itself.
* Changed :meth:`~isaaclab_experimental.envs.InteractiveSceneData.commit` to write each field with
  ``skip_forward`` and invalidate each written asset once, through ``invalidate_state_mask``.
* Changed :meth:`~isaaclab_experimental.envs.InteractiveSceneData.refresh` to read only the asset fields that terms
  bind, on backends that read asset data from the simulation when it is read, such as OvPhysX.
* Changed :data:`~isaaclab_experimental.mdp2.mdp.randomize_actuator_gains` to randomize the gains of explicit and
  Newton-executed actuator groups too, through :meth:`~isaaclab.actuators.ActuatorCollection.set_gains_mask`.
* Changed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_mass`,
  :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_inertia` and
  :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_com` to write through the assets' masked setters, so
  that they run inside CUDA graphs on Newton, also as reset events.
