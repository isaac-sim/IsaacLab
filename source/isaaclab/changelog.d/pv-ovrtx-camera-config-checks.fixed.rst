* Fixed a late and unclear error for a camera render setting that is not a pair of a USD type name and a value.
  :meth:`~isaaclab.sensors.camera.CameraCfg.validate_config` now rejects such a setting and names it when the
  configuration is validated, before the camera starts. An example is the string ``"[Int,100]"``, which a shell gives
  when it removes the inner quotes of a command-line override.
