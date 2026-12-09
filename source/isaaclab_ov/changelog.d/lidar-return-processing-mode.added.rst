* Added :attr:`~isaaclab_ov.renderers.OVRTXLidarCfg.return_processing_mode` for the LidarWpm return pipeline.
  ``waveform`` keeps the existing point-cloud split. ``directDetector`` and ``directMaterial`` stay one render
  product, including when ``ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT`` requests a smaller group.
