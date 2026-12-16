* Fixed :func:`~isaaclab.utils.logger.configure_logging` writing ANSI color codes into redirected output, both in the
  log records and in the "Logging to file" banner. It now prints in color only on a terminal.
* Fixed the deprecation warnings of ``rerender_on_reset`` containing ANSI color codes, which reached log files and
  pipes. The console logging now colors warnings itself.
* Removed decorative ANSI colors from standalone benchmark, installation, training, and Docker scripts.
