* Fixed :func:`~isaaclab.utils.assets.retrieve_file_path` leaving rewritten USD layer directories behind in the
  temporary directory after runs, while preserving caller-supplied ``download_dir`` outputs and guarding USD exports
  against referencing process-owned temporary layers.
