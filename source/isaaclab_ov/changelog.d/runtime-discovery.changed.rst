* **Breaking:** Removed ``isaaclab_ov.app.OvrtxLauncher``. Launch registers schemas automatically.
  Launch validates rendering GPUs, stage ownership and camera modes before native initialization.
* **Breaking:** Replaced the static mode setters on ``OVRTXRendererCfg`` with
  ``RtxRenderSettingsCfg`` for use in ``CameraCfg.render_settings``.
  Isaac Lab 3.3 will remove support for legacy USD setting dictionaries in cameras and Newton viewers.
* OVRTX automatically skips color shading for data-only camera outputs, including depth and segmentation.
  RGB and RGBA retain path-traced lighting by default. Simple-shading outputs still select Minimal.
* OVRTX cameras and OVXR sessions now use the same native engine implementation.
  Both check the process GPU selection before startup and retain separate scene resources.
