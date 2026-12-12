* Changed :func:`~isaaclab.sim.schemas.apply_rigid_body_properties`,
  :func:`~isaaclab.sim.schemas.apply_collision_properties` and :func:`~isaaclab.sim.schemas.apply_mass_properties`
  to validate every fragment before authoring, so fragments passed to them directly are checked like fragments in a
  validated spawner configuration.
