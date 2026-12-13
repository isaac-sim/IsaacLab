* **Breaking:** Removed Kit-specific relaxed capture from Newton. CUDA graphs use Warp's thread-local capture mode.
  Omit the ``relaxed_capture`` argument to ``NewtonBackend.init_solver()`` and the ``relaxed`` argument
  to ``newton_backend.capture_graph()``.
* **Breaking:** Removed ``NewtonManager.is_fabric_enabled()``. Newton does not use Fabric.
