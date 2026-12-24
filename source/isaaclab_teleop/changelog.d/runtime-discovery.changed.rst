* **Breaking:** Replaced ``OvxrRendererCfg.launcher_type`` with ``runtime``.
  Use ``cfg.runtime.class_type`` to inspect the OVRTX implementation requested by the renderer.
* OVXR checks only viewers selected for launch and filters replay cameras once.
