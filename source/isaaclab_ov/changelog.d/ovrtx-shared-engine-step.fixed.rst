* Fixed OVRTX cameras and lidars on one engine each stepping its clock on their own reads, which counted the same
  physics time more than once and left lidars out of each other's steps. A read now steps the engine only when the
  render context published a later simulated time than its last step, by that time instead of the rendering time
  step, with every camera and lidar product. The renderer no longer queries physics. Each lidar keeps its scan from
  that step until its sensor reads it.
