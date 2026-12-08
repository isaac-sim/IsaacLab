* Fixed an OVRTX lidar whose point cloud would exceed a 4 GiB buffer by splitting it into smaller groups
  before the first capture.
  Each published point uses 2048 bytes, and tiled subsampling reduces how many slots one environment contributes.
  Unset, ``ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT`` uses the largest count inside that budget
  and does not search after a failed frame.
  Every later render product also includes the source lidar. That tile is not copied into the sensor buffers,
  and the group size leaves room for it so the product stays inside the budget.
  An integer that stays one product is honored even if the capture fails.
  An integer that splits is lowered the same way, and ``all`` keeps one render product.
