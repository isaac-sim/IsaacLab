* Fixed the lift object point cloud (``sample_object_point_cloud``) sampling cylinder, capsule and cone prims along Z
  regardless of their authored ``axis``, and shifting cones by half their height along the object root's Z axis
  instead of their own. The point cloud now builds primitives with :func:`~isaaclab.utils.mesh.create_trimesh_from_geom_shape`,
  like the reset clearance collision meshes, and its sample cache distinguishes primitive axes. The unused
  ``create_primitive_mesh`` helper of the lift MDP utilities is removed.
