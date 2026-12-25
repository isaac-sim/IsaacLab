* **Breaking:** Removed ``isaaclab_ov.app.OvrtxLauncher``. Launch registers schemas automatically.
  Launch validation now rejects incompatible RTX camera modes before native initialization.
* **Breaking:** Import ``apply_render_mode`` and ``apply_minimal_shading_mode`` directly from
  ``isaaclab.renderers.rtx_renderer_cfg``. Removed both static methods from ``OVRTXRendererCfg``.
* OVRTX automatically skips color shading for data-only camera outputs, including depth and segmentation.
  RGB and RGBA retain path-traced lighting by default. Simple-shading outputs still select Minimal.
