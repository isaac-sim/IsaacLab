* Changed the OVRTX renderer to print the native OVRTX warnings and errors with the Python logger. The messages of a
  failed first frame print only if no smaller group of environments renders. The log file at
  :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.log_file_path` keeps every message.
