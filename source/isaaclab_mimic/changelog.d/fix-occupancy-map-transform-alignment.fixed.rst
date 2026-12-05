* Fixed :func:`~isaaclab_mimic.locomanipulation_sdg.occupancy_map_utils.transform_occupancy_map` and
  :func:`~isaaclab_mimic.locomanipulation_sdg.occupancy_map_utils.merge_occupancy_maps` shifting or dropping
  obstacle cells. Grid construction and coordinate conversion now preserve the declared resolution;
  merges sample occupancy cells without interpolating obstacles or stretching fractional source extents.
