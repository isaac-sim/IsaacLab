* Fixed :func:`~isaaclab.utils.assets.retrieve_file_path` leaving rewritten USD layer directories behind in the
  temporary directory after normal process or simulation exit while preserving caller-supplied ``download_dir``
  outputs.
