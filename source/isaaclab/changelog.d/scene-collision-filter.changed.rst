* **Breaking:** Added scene-owned ``InteractiveSceneCfg.collision_filter`` declarations with whole-path
  collider selectors and symmetric deny/allow group rules, passed directly to physics during assembly.
* **Breaking:** Removed ``InteractiveSceneCfg.filter_collisions``, ``InteractiveScene.filter_collisions()``, and
  ``isaaclab.cloner.filter_collisions()``. Cloned worlds are always isolated; put interacting assets in one world
  and declare shared assets outside the environment namespace. Filtering applies when the scene is assembled, so
  declare every asset in the scene configuration; there is no call to filter assets added later.
* **Breaking:** Removed ``AssetBaseCfg.collision_group`` and ``TerrainImporterCfg.collision_group``. Shared assets
  are derived from the clone plan.
