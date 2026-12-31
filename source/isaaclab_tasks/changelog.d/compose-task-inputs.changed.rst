* **Breaking:** Replaced task playback hooks with ``preset(default=..., play=...)`` and playback scene defaults.
  The SO101 keyboard task now applies its 36-environment playback size to the scene.
* **Breaking:** Grouped UR10 particle push settings under ``reset`` and ``heightmap``. For example,
  ``reset_pose_count`` became ``reset.pose_count`` and ``heightmap_shape`` became ``heightmap.shape``.
* Switched multitask manipulation to ``ManagerBasedRLEnv`` and the scene's partial view mappings.
