* **Breaking:** Added scene-owned ``InteractiveSceneCfg.collision_filter`` declarations with whole-path
  collider selectors and symmetric deny/allow group rules, passed directly to physics during assembly.
* **Breaking:** Removed ``InteractiveSceneCfg.filter_collisions`` and ``InteractiveScene.filter_collisions()``.
  Cloned worlds are always isolated; put interacting assets in one world and declare shared assets outside
  the environment namespace. Shared assets are derived from the clone plan.
* Deprecated the per-asset ``collision_group`` flag and standalone ``cloner.filter_collisions()``.
