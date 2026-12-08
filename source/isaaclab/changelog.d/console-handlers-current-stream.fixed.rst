* Fixed the console logging handlers installed by :func:`~isaaclab.app.launch_simulation` to write to the current
  ``sys.stdout`` / ``sys.stderr``. A handler installed while the notebooks hid simulation output in a temporary file
  kept that file after it closed, so a later log record, such as the cached checkpoint notice on a notebook rerun,
  printed a ``ValueError: I/O operation on closed file`` logging traceback.
