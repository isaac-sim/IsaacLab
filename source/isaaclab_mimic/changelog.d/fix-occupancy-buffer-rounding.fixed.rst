* Fixed :meth:`~isaaclab_mimic.locomanipulation_sdg.occupancy_map_utils.OccupancyMap.buffered_meters` and
  the ``clearance`` of :func:`~isaaclab_mimic.locomanipulation_sdg.path_utils.plan_path` growing obstacles by one cell
  too few for some whole multiples of the map resolution, such as 0.15 m and 0.7 m on a 0.05 m grid.
