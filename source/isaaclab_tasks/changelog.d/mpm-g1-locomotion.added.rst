* Added the ``IsaacContrib-Velocity-MPM-Rough-G1-29dof`` and ``IsaacContrib-Velocity-MPM-Flat-G1-29dof`` tasks:
  velocity tracking of a Unitree G1 with box feet on a layer of Newton MPM particles. ``presets=streaming``
  (the default) simulates a pool that follows each robot, ``presets=full`` a bed in every environment, and
  ``presets=mixed`` gives the particles to a random half of the environments and leaves the rest on rigid ground.
