* Fixed OVRTX sensor timing by sampling engines with lidars after each physics tick, independently of reads.
  Each timed step included all products and current mount poses, retained completed scans and peer camera frames,
  and derived elapsed time from the simulation's physics counter. Lidar reads only published retained scans.
  Camera-only engines continued to capture on demand. Custom loops must call ``scene.update(dt)`` or
  ``lidar.update(dt)`` after each physics tick, even when skipping reads, to preserve intermediate motion.
