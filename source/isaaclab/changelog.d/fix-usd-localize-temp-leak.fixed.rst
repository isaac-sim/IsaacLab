* Fixed :func:`~isaaclab.utils.assets.retrieve_file_path` leaving a folder of rewritten USD layers in the
  temporary directory after every run. A process now removes its folder at exit, and folders left by processes
  that ended without exit handlers (Kit's fast shutdown, a kill or a crash) are removed by the next retrieval.
