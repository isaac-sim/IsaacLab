* **Breaking:** Added scene-owned ``InteractiveSceneCfg.collision_filter`` declarations with whole-path
  collider selectors and symmetric deny/allow group rules, passed directly to physics during assembly.
* **Breaking:** Removed ``InteractiveSceneCfg.filter_collisions`` and ``InteractiveScene.filter_collisions()``.
  Cloned worlds are always isolated; put interacting assets in one world and declare shared assets outside
  the environment namespace. Shared assets are derived from the clone plan. Filtering applies when the scene is
  assembled, so declare every asset in the scene configuration; there is no call to filter assets added later.
* Added the shared PhysX USD collision compiler ``isaaclab.physics.physx_collision_filter``, used by OVPhysX
  and Isaac Sim PhysX.
* Deprecated the per-asset ``collision_group`` flag, which is now ignored with a warning, and standalone
  ``cloner.filter_collisions()``.
