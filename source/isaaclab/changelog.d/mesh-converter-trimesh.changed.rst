* Changed :class:`~isaaclab.sim.converters.MeshConverter` to read meshes with trimesh instead of Kit's asset
  converter, so mesh files convert without Isaac Sim. The meshes in a file are merged into one, and their vertex,
  face or material colors become display colors. ``scripts/tools/convert_mesh.py`` previews the result on OvPhysX,
  and ``scripts/tools/convert_instanceable.py`` starts Kit only to convert URDFs without the standalone importers.
  USD preview materials retain diffuse colors, base color textures, roughness and metallic factors.
  Each output USD has its own prototype and textures when several assets share an output directory.
* **Breaking:** :class:`~isaaclab.sim.converters.MeshConverter` no longer converts FBX files or complete material
  definitions such as normal maps and transparency. Export FBX assets to glTF or OBJ first.
