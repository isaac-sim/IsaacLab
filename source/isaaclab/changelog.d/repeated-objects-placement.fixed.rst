* Fixed :func:`~isaaclab.terrains.trimesh.mesh_terrains.repeated_objects_terrain` placing objects across the
  terrain edge and onto the center platform. Object footprints now stay inside the terrain and clear of the
  platform grown by its clearance about its center, instead of a keep-out that scaled the platform's world corners.
