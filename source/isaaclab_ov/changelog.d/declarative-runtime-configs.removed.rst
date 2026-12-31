* **Breaking:** Removed ``OVRTXLidarCfg.num_rays()``. Read ``scene["lidar"].num_rays`` after initialization.
  Buffer sizing now follows the authored scan and applies subsampling before counting multiple returns.
