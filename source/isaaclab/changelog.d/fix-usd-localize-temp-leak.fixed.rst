* Fixed :func:`~isaaclab.utils.assets.retrieve_file_path` leaving rewritten USD layers in the temporary
  directory after exit. They are now removed at process exit unless ``download_dir`` is given.
