* Fixed the OvRTX lidar scan rate, which was fixed at 10 Hz. A scan now lasts one capture interval, or follows
  :attr:`~isaaclab_ov.renderers.OVRTXLidarCfg.frame_rate` when set, so ``instant_lidar=False`` returns
  complete scans. Each capture publishes the newest scan that ended during it and keeps the previous scan
  when none ended, instead of failing to read a scan in progress. The scan and the capture step are whole
  nanoseconds, the unit OvRTX times lidar frames in, so 1/60 s captures work.
* Fixed the OvRTX lidar renderer step with ``update_period=0``, which used the physics time step although a
  lazy lidar is read once per environment step. It now uses the rendering time step, so decimation no longer
  slows the lidar clock.
