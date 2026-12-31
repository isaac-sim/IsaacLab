* **Breaking:** Moved scene selection from ``SceneEntityCfg`` into manager preparation. Standalone callers
  now use ``resolve_scene_entity(cfg, scene)`` and ``finalize_scene_entities([cfg], device)``.
* **Breaking:** Moved RL playback out of config methods. Pass ``play_mode=True`` to ``parse_env_cfg`` or
  ``resolve_presets`` in ``isaaclab_tasks.utils``.
* Added ``InteractiveScene.entity_rows`` to map partial physics views to global environment IDs.
* Changed ``clone(cfg)`` and ``cfg.copy()`` to preserve resolved values without repeating construction hooks.
  Use ``replace(cfg, ...)`` to run initialization again.
