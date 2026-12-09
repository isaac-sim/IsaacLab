* Fixed :func:`~isaaclab.sim.schemas.define_deformable_body_properties` overwriting the authored visual topology
  of Newton volume deformables and invalidating their texture coordinates.
* Fixed volume deformable visual embedding rejecting every tetrahedron of sub-millimeter bodies, failing for
  large meshes with vertices far outside the simulation hull, and warning for vertices only marginally outside it.
* Fixed pre-tetrahedralized volume deformables with an authored but empty visual mesh failing setup; the mesh now
  takes the tetrahedral surface.
