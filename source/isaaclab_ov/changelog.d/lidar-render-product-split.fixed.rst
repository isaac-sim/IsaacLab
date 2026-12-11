* Fixed an OVRTX lidar whose point cloud would exceed a 4 GiB buffer by splitting it into smaller groups
  before the first capture.
  Each published point uses 2048 bytes, and tiled subsampling reduces how many slots one environment contributes.
  Unset, ``ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT`` uses the largest tile count inside that budget
  and does not search after a failed frame.
  A split reserves the first lidar of each product for the source lidar, so each product has one fewer
  environment than that tile count. That extra tile is not copied into the sensor buffers.
  An integer is that tile count, including past the budget and when the capture fails.
  ``all`` keeps one render product.
