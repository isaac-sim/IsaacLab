* **Breaking:** Moved scene selection from ``SceneEntityCfg`` into manager preparation. Standalone callers
  now use ``resolve_scene_entity(cfg, scene)`` and ``finalize_scene_entities([cfg], device)``.
* Added ``play_num_envs`` and ``play_view`` to customize the default ``play_mode()`` scene and camera settings.
* Added ``InteractiveScene.entity_rows`` to map partial physics views to global environment IDs.
* Changed ``clone(cfg)`` and ``cfg.copy()`` to preserve resolved values without repeating construction hooks.
  Use ``replace(cfg, ...)`` to run initialization again.
