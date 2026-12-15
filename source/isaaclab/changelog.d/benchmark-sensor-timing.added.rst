* Added opt-in lidar-capture and transform-upload timing to :func:`~isaaclab.benchmark.stepping.profile_renderers`, and
  :func:`~isaaclab.benchmark.stepping.profile_environment_steps`, which times each environment step so the renderer
  and physics samples between two steps can be grouped by step.
* Added ``environment_step_dt_s`` to the runtime benchmark's profiling summaries, and ``renderer_count`` and each
  lidar's ``<sensor>_valid_return_fraction`` when rendering is profiled, so a sweep can report wall time per
  simulated second, see how many renderer engines a run created, and flag a lidar whose scan hit nothing.
* Added :func:`~isaaclab.benchmark.stepping.lidar_valid_return_fractions`, which reads the share of each lidar's ray
  slots that hold a return in its latest scan.
