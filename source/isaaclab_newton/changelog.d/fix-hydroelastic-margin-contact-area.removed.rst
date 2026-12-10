* **Breaking:** Removed ``margin_contact_area`` from :class:`~isaaclab_newton.physics.HydroelasticSDFCfg`.
  Newton no longer accepts this option, so every hydroelastic configuration, including the default one,
  raised a ``TypeError`` when the collision pipeline was built. Delete the argument from configurations
  that set it.
