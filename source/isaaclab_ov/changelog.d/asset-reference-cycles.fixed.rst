* Fixed removed articulations, with their GPU buffers, staying alive until a cyclic garbage collection. An
  articulation now hands its actuator control a weak proxy of itself.
