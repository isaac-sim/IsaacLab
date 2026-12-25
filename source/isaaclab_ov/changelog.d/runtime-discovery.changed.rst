* **Breaking:** Removed ``isaaclab_ov.app.OvrtxLauncher``. Launch registers schemas automatically.
  Launch validation now rejects incompatible RTX camera modes before native initialization.
* **Breaking:** Replaced the static mode setters on ``OVRTXRendererCfg`` with
  ``RtxRenderSettingsCfg`` for use in ``CameraCfg.render_settings``.
* OVRTX automatically skips color shading for data-only camera outputs, including depth and segmentation.
  RGB and RGBA retain path-traced lighting by default. Simple-shading outputs still select Minimal.
