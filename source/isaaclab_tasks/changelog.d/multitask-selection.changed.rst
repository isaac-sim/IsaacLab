* The multitask manipulation reset event now clears each asset and writes its root and joints with the same
  selected instances. Remove the redundant ``root_asset_cfgs`` argument from custom calls to ``reset_multitask_scene``.
* Use ``asset_name`` with ``object_name`` or ``body_name`` in ``SelectedUniformPoseCommandCfg`` in place of
  ``reference_cfg`` and ``tracked_cfg``.
