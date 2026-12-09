* Added MJWarp capacity-overflow diagnostics in ``NewtonCfg.debug_mode`` that name the exhausted
  ``nconmax``, ``njmax``, or collision-pipeline contact buffer, and each other MuJoCo Warp
  overflow buffer, once per solver instance. Retained failures from every substep and checked them after
  completed steps and outer CUDA graph replays.
