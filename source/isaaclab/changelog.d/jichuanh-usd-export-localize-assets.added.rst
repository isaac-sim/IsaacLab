* Added :attr:`~isaaclab.scene.InteractiveSceneCfg.export_usd_localize_assets` to download the remote assets of a
  USD export into ``<name>_files/`` next to it and reference the downloads, so that an import that reads local
  files only, such as Newton's, opens the export on the machine that wrote it.
