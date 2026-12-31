* **Breaking:** Use ``SceneEntityCfg`` instead of ``SceneEntitySelectionCfg`` for multitask manipulation.
  Use ``env.selections[name].env_ids`` for global environment IDs and ``env.selections[name].instance_ids[other]``
  to read another asset in the same order.
  Remove ``root_asset_cfgs`` from calls to ``reset_multitask_scene`` as each articulation now resets
  its root and joints together.
