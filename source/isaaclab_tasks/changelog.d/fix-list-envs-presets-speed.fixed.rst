* Accelerated :func:`~isaaclab_tasks.utils.hydra.resolve_task_runs` by loading the task once and
  materializing the active branches once per distinct selection for configs without interpolations.
