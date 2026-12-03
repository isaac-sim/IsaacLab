* Fixed cameras and lidars counting the same physics time more than once on a shared OVRTX engine,
  and scanned lidars losing complete scans when sensors run at different rates. Every positive engine
  step now refreshes all lidar poses, includes all registered lidars, and retains completed scans in GPU
  buffers until each sensor is read. Camera and lidar reads share one clock, including asynchronous
  cameras and renderers with different settings on shared OVStage. Partial resets clear cached returns
  using the environment mask.
* Aligned lidar scan periods and engine steps to a common whole-nanosecond physics step, independent of
  capture order. Repeated and forced lidar reads in one physics step reuse the latest complete scan;
  advance physics before capturing a changed pose.
