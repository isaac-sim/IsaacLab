* Fixed OVRTX sensor timing by sampling engines with lidars after each physics tick, independently of reads.
  Each timed step included all products and current mount poses, retained completed scans and peer camera frames,
  and derived elapsed time from the simulation's physics counter. Lidar reads only published retained scans.
  Removing the last lidar stopped automatic sampling. Camera-only engines continued to capture on demand.
  Unread lidars now incurred the simulation work needed to preserve intermediate motion; custom outer graph
  loops needed a host boundary per physics tick instead of one end-of-replay notification.
