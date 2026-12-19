* Added :attr:`~isaaclab_newton.physics.KaminoSCCCfg.use_schur_complement` to eliminate the bilateral rows from
  Kamino's contact solve through a Schur complement. On an articulated quadruped with explicit actuators and 5 PGS
  sweeps per step, alternating solves left about a quarter of the ground's normal force on contacts that push while
  they separate; Schur elimination brought that under 1 % for about 3 % more step time at 4096 environments. The
  default ``None`` keeps Newton's choice, which enables it only for models with bounded implicit-PD drives.
