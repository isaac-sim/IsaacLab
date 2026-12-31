* **Breaking:** Multitask manipulation now uses ``ManagerBasedRLEnv`` and ``SceneEntityCfg`` in
  place of ``MultitaskManipulationEnv`` and ``SceneEntitySelectionCfg``. The task's scene exposes
  ``scene.selection[name].env_ids``. Reset events no longer need a separate ``root_asset_cfgs`` list.
