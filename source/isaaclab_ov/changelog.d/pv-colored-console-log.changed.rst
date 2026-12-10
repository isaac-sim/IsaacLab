* Changed the render product split search to log a warning after each failed try of the first frame. A try can take
  many seconds, so the warning says that the renderer errors before it are expected and names the layout that the
  search tries next. The warning after a successful split no longer repeats the failure.
