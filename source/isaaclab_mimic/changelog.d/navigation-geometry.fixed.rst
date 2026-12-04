* Fixed occupancy-map bounds and navigation queries accepting points outside the left or top edge by
  sharing integer cell conversion in ``OccupancyMap.world_to_pixel_indices``.
* Fixed asymmetric obstacle clearance and unwanted growth at zero buffer radius with a centered dilation kernel.
* Fixed nearest-path distances disagreeing with the returned endpoint and interpolation shortening segments.
  Path queries now share batched segment projection and cumulative lengths, including zero-length segments.
