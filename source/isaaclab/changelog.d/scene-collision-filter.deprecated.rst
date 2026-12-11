* Deprecated ``InteractiveSceneCfg.filter_collisions``, ``InteractiveScene.filter_collisions()``,
  ``isaaclab.cloner.filter_collisions()``, ``AssetBaseCfg.collision_group``, and
  ``TerrainImporterCfg.collision_group``. They are ignored: cloned worlds are always isolated during assembly.
  Declare other collider relationships with :attr:`~isaaclab.scene.InteractiveSceneCfg.collision_filter`.
