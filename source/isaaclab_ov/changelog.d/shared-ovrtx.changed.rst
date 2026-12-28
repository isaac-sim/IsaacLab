* OVRTX cameras and OVXR sessions now use the same native engine implementation.
  Both check the process GPU selection before startup and retain separate scene resources.
  Native scenes assign environment and light visibility during cloning, including copies deferred for physics.
