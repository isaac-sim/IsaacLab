* Added the ``IsaacContrib-Velocity-MPM-Flat-AnymalC`` and ``IsaacContrib-Velocity-MPM-Rough-AnymalC`` tasks:
  ANYmal C velocity tracking on a plane and on rough terrain covered with snow. The snow is a streaming Newton
  MPM particle pool, drawn as a surface, with a tile cache by default and none under ``presets=no_cache``. In
  the flat task ``presets=testbed`` puts the snow of every environment on a test bed of its own. The tasks run
  policies of ``IsaacContrib-Velocity-Flat-AnymalC`` and ``IsaacContrib-Velocity-Rough-AnymalC`` trained with
  ``physics=newton_mjwarp``.
