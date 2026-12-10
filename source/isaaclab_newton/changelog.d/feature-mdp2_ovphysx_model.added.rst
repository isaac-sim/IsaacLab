* Added :meth:`~isaaclab_newton.physics.NewtonManager.set_gravity_mask`, which sets the gravity of the masked worlds
  in the model and can be captured in a CUDA graph.
* Added :meth:`~isaaclab_newton.assets.Articulation.invalidate_state_mask` and
  :meth:`~isaaclab_newton.assets.RigidObject.invalidate_state_mask`.
* Added :meth:`~isaaclab_newton.assets.Articulation.set_materials_mask` and
  :meth:`~isaaclab_newton.assets.RigidObject.set_materials_mask`, which write the model's shape materials on
  the device and can be captured in a CUDA graph.
* Added :meth:`~isaaclab_newton.assets.RigidObject.write_mesh_variant_to_sim_mask`, which selects the mesh variants of
  the masked environments and can be captured in a CUDA graph.
* Added :meth:`~isaaclab_newton.assets.Articulation.set_shape_materials_mask` and
  :meth:`~isaaclab_newton.assets.RigidObject.set_shape_materials_mask`, which set the materials of each shape, which can be captured in a CUDA graph, and
  their ``num_shapes``.
