* **Breaking:** Use ``SceneEntityCfg`` instead of ``SceneEntitySelectionCfg`` for multitask manipulation.
  The environment exposes the resolved ``env_ids`` and ``instance_ids`` under ``env.selections[name]``.
  Remove ``root_asset_cfgs`` from calls to ``reset_multitask_scene`` as each articulation now resets
  its root and joints together.
