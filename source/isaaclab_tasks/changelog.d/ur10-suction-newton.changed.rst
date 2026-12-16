* **Breaking:** ``IsaacContrib-Stack-Cube-UR10-Long-Suction-IK-Rel`` and
  ``IsaacContrib-Stack-Cube-UR10-Short-Suction-IK-Rel`` now require Newton and run on the default device.
  The tasks use 4.7 cm boxes to avoid tilted block colliders. To resize the cubes, set
  ``scene.cube_1.spawn.size`` and the equivalent fields for cubes 2 and 3. The ``cube_scale`` field was removed.
