* Fixed false motion in the first OVRTX camera image after a partial reset. The motion vectors of the reset
  environments are zero in that image, and an image rendered again at the time of the reset keeps the motion vectors
  of the other environments.
* Fixed OVRTX lidar scans that mixed a sweep from before a partial reset with one from after it. A reset environment
  publishes the first sweep that starts after the first step following the reset, and the other environments keep
  publishing every sweep. Instant lidars publish the first scan after the reset as before.
