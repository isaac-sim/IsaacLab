* Fixed OVRTX cameras and lidars on one engine counting the same simulation time more than once and leaving
  lidars out of each other's steps. The render context now passes the elapsed interval explicitly to captures,
  using the engine's shared last accepted submission time. Every timed submission includes all camera and lidar
  products, and each lidar keeps its latest complete scan until captured. The renderer no longer queries physics.
* Preserved legacy direct OVRTX captures without ``dt`` with a deprecation warning. Pass elapsed simulation
  seconds explicitly before the next major release; an explicit zero advances no lidar scan.
