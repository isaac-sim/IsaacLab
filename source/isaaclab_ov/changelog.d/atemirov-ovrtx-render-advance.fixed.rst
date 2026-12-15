* Fixed OVRTX lidar sampling to retain completed scans independently of reads. Each timed submission consumed
  elapsed physics time once for all registered products. Adding a lidar preserved pending camera time.
  Custom loops must call ``scene.update(dt)`` or ``lidar.update(dt)`` after each physics tick.
