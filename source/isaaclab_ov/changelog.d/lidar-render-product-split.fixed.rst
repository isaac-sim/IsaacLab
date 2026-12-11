* Fixed an OVRTX lidar whose point cloud would exceed a 4 GiB buffer by splitting it into smaller groups
  before the first capture.
  Each published point uses 2048 bytes, and tiled subsampling reduces how many slots one environment contributes.
  Unset, ``ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT`` uses the largest tile count inside that budget
  and does not search after a failed frame.
  The first product holds that many environments. Each later product reserves one tile for the source lidar,
  so it has one fewer environment. That extra tile is not copied into the sensor buffers.
  An integer is that tile count, including past the budget and when the capture fails.
  ``all`` keeps one render product.
