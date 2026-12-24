* Removed the relaxed CUDA graph capture used under Kit: the ``relaxed`` argument of ``capture_graph`` and the
  ``relaxed_capture`` argument of ``init_solver``. Graphs are always captured in thread-local mode.
