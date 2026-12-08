* **Breaking:** Added scene-owned ``InteractiveSceneCfg.collision_filter`` declarations with whole-path
  collider selectors and symmetric deny/allow group rules. The clone plan carries the policy to physics.
* **Breaking:** Replaced ``InteractiveSceneCfg.filter_collisions`` and ``InteractiveScene.filter_collisions()``
  with ``InteractiveSceneCfg.clone_cfg.isolate_environments``; shared assets are derived from the clone plan.
* Deprecated the per-asset ``collision_group`` flag and standalone ``cloner.filter_collisions()``;
  declare shared assets outside the environment namespace and configure isolation through ``CloneCfg``.
