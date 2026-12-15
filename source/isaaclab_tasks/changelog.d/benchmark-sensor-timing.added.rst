* Added rotary and solid-state lidar presets (``presets=lidar_rotary`` and ``presets=lidar_solid_state``) and a
  ``num_cameras`` setting to ``Isaac-RenderBenchmark-Franka-Cabinet``, so cameras and lidars can be benchmarked
  together. ``scripts/benchmarks/benchmark_sensor_timing.py`` sweeps them across engine sharing, update modes, and
  update rates.
