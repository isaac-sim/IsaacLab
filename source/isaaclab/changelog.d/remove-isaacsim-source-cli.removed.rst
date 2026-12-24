* **Breaking:** Removed ``isaaclab --isaacsim_source``, ``isaaclab --sim`` and the handling of a linked ``_isaac_sim``
  directory. Python commands always run in the active environment; delete any existing ``_isaac_sim`` link.
* **Breaking:** Removed the ``--isaac_path`` option of ``isaaclab --editor`` and the Isaac Sim parameters of
  :func:`~isaaclab.utils.editor.setup_editor` and :func:`~isaaclab.utils.editor.build_extra_paths`. Omit them.
