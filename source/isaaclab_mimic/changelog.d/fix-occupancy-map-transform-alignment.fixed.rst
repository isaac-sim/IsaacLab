* Fixed occupancy-map transforms and merges dropping, shifting, or stretching obstacles by using
  the declared grid resolution and covering cell areas instead of sampling images. Merges use a
  world-aligned grid so repeated unions at a fixed resolution preserve obstacle coverage. Rotations
  conservatively cover transformed cell bounds; unknown cells remain blocked for navigation.
  Intersections cover only shared bounds and return an empty map when disjoint, avoiding
  full-background work during randomized placement.
