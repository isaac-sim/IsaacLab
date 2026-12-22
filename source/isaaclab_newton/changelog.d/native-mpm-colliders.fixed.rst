* Preserved kinematic body mass and inertia in shared models by letting Newton apply zero effective mass for MPM contacts.
* Enabled CUDA graph replay for bounded sparse MPM grids with a ``"B3"`` velocity basis and kept uncapped ``"pic"``
  strain and collider bases eager to avoid host reads during capture.
