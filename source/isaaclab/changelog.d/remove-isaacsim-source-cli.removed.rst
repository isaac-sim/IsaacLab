* **Breaking:** Removed ``isaaclab --isaacsim_source``, ``isaaclab --sim`` and the handling of a linked ``_isaac_sim``
  directory. Python commands always run in the active environment; delete any existing ``_isaac_sim`` link.
* **Breaking:** Removed the ``--isaac_path`` option of ``isaaclab --editor`` and the Isaac Sim parameters of
  :func:`~isaaclab.utils.editor.setup_editor` and :func:`~isaaclab.utils.editor.build_extra_paths`.
  Omit simulator paths and pass ``verbose`` by keyword.
* **Breaking:** Removed ``extract_isaacsim_exe``, ``is_isaac_sim_source_build`` and ``runs_isaac_sim_python`` from
  ``isaaclab.cli.utils``, and ``resolve_isaacsim_dir`` and ``read_isaacsim_extra_paths`` from
  :mod:`isaaclab.utils.editor`. Remove calls to them; Isaac Sim is no longer supported.
