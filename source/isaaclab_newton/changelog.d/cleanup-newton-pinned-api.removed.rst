* **Breaking:** Removed Kit-specific relaxed capture from Newton. CUDA graphs use Warp's thread-local capture mode.
  Omit the ``relaxed_capture`` argument to ``NewtonBackend.init_solver()`` and the ``relaxed`` argument
  to ``newton_backend.capture_graph()``.
* **Breaking:** Removed ``NewtonManager.is_fabric_enabled()``. Newton does not use Fabric.
* Removed the CUDA error drain at simulation startup and the garbage collection pause during graph capture.
  Warp 1.20 retains parent graph allocations released inside conditional capture until the owning graph is destroyed.
