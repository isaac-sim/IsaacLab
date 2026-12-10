* Changed :meth:`~isaaclab_isaacsim.app.KitLauncher.close`, and the exit handler the launcher registers, to release the
  files :func:`~isaaclab.utils.assets.retrieve_file_path` lends until exit before Kit exits without running exit
  handlers.
