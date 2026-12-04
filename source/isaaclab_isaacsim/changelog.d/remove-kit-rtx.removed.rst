* Removed the Isaac RTX camera renderer: ``IsaacRtxRendererCfg``, ``IsaacRtxRenderer`` and the
  ``RtxRenderMode`` and ``RtxMinimalShadingMode`` exports of :mod:`isaaclab_isaacsim.renderers`. Use
  :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`, or :class:`~isaaclab_newton.renderers.NewtonWarpRendererCfg`
  in runs that start Kit. :class:`~isaaclab_isaacsim.renderers.IsaacRtxRendererGlobalSettingsCfg` remains for the
  Kit visualizer, recording, livestreaming and XR.
