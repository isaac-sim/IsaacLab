* **Breaking:** Removed ``--isaacsim_source``, ``--sim`` and ``--editor --isaac_path``. The CLI ignores
  ``_isaac_sim`` and uses the active Python environment. Pass ``verbose`` by keyword to ``setup_editor``.
* **Breaking:** Removed ``extract_isaacsim_exe``, ``extract_isaacsim_path``, ``is_isaac_sim_source_build``,
  ``runs_isaac_sim_python``, ``resolve_isaacsim_dir`` and ``read_isaacsim_extra_paths``. Omit simulator paths
  from editor calls and use ``sys.executable`` in place of ``extract_python_exe``.
