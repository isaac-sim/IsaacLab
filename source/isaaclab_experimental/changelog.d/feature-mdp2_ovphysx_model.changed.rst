* Changed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_material` to draw from ``num_buckets`` evenly
  spaced values of each range, a required parameter as in MDP1, so that PhysX, which holds at most 64000 materials,
  can create them all. The friction sets both the static and the dynamic friction.
