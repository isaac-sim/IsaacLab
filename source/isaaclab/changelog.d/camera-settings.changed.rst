* **Breaking:** Replaced ``apply_render_mode`` and ``apply_minimal_shading_mode`` with ``RtxRenderSettingsCfg``.
* **Breaking:** Renderer configs declare ``supported_outputs``. Query layouts on the renderer instance.
* Keep class variables out of serialized configuration and normalize declared field values on dictionary updates.
