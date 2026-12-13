* Changed :class:`~isaaclab.sim.converters.MeshConverter` to read meshes with trimesh instead of Kit's asset
  converter, so mesh files convert without Isaac Sim. The meshes in a file are merged into one with their vertex or
  face colors. FBX files and texture maps are not converted. ``scripts/tools/convert_mesh.py`` previews the result
  on OvPhysX, and ``scripts/tools/convert_instanceable.py`` starts Kit only to convert URDFs without the standalone
  importers.
