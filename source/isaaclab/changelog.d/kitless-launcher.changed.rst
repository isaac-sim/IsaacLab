* Defined the ``--device``, ``--viz``, ``--verbose``, ``--info``, ``--deterministic`` and ``--max_visible_envs``
  launcher options in :mod:`isaaclab.app` instead of the Kit launcher. :func:`~isaaclab.app.add_launcher_args`
  adds the same options as before.
* Changed ``--viz`` to no longer set ``visualizer_explicit`` on the parsed arguments. Nothing reads it, and it
  was already documented as removed; check ``args_cli.visualizer`` instead.
