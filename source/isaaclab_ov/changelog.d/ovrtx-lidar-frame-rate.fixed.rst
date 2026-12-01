* Fixed the OvRTX lidar scan rate, which was fixed at 10 Hz. A scan now lasts one capture interval, or follows
  :attr:`~isaaclab_ov.renderers.OVRTXLidarCfg.frame_rate` when set, so ``instant_lidar=False`` returns
  complete scans. Each capture publishes the newest scan that ended during it and keeps the previous scan
  when none ended, instead of failing to read a scan in progress. The scan and the physics step are whole
  nanoseconds, the unit OvRTX times lidar frames in, so 1/60 s captures work.
* Fixed the default scan period with ``update_period=0`` to use ``sim.dt * sim.render_interval``.
  A lazy lidar read once per environment step therefore completes a scan each read when the render interval
  matches the decimation. The shared engine advances by the physics time elapsed between submissions.
