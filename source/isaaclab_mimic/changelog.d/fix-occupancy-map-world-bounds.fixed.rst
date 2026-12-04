* Fixed occupancy-map bounds checks and path planning accepting points just outside the left or top edge.
  World-to-cell conversion now floors once in ``OccupancyMap.world_to_pixel_indices``; fractional pixel
  coordinates remain available for map transforms.
