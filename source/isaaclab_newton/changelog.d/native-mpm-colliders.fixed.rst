* Preserved authored kinematic mass and inertia outside rigid proxy coupling to MPM. The proxy path still
  clears kinematic inertia so Newton sees the scaled masses of dynamic colliders.
* Enabled CUDA graph replay for bounded sparse MPM grids with a ``"B3"`` velocity basis and kept uncapped ``"pic"``
  strain and collider bases eager to avoid host reads during capture.
