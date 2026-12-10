* **Breaking:** ``--device`` now defaults to ``None``, so a task's ``SimulationCfg.device`` selects the simulation
  device unless ``--device`` is given; macOS still runs on the CPU when it is omitted. Scripts that copy
  ``args_cli.device`` into a configuration before :func:`~isaaclab.app.launch_simulation` should drop the copy, since
  launching applies an explicit ``--device``, and read the device from ``env.device`` or after launch instead.
