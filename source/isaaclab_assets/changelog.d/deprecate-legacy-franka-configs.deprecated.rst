* Deprecated ``FRANKA_PANDA_LEGACY_CFG`` and ``FRANKA_PANDA_LEGACY_HIGH_PD_CFG``. They will be removed in 3.2.
  Migrate to ``FRANKA_PANDA_CFG`` and ``FRANKA_PANDA_HIGH_PD_CFG`` respectively.
  Select the flat asset's physics and collider variants, update arm actuator overrides to
  ``panda_arm``, and revalidate controllers and saved policies with the new asset.
