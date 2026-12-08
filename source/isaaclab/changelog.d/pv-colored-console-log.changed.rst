* Changed the console output of Isaac Lab without Kit to print warnings in yellow and errors in red on a terminal,
  so that they stand out from the output of native libraries. Redirected output stays plain. The ``NO_COLOR``
  environment variable turns the colors off, and ``FORCE_COLOR`` turns them on for output such as CI logs.
* Changed :class:`~isaaclab.utils.logger.ColoredFormatter` and the ``isaaclab`` CLI to print warnings and errors in the
  bold bright yellow and red of the native Omniverse logs. The normal yellow and red were hard to see next to them.
