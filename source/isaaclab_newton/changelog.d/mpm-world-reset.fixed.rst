* Preserved pending joint and particle writes across separate graphs regardless of recording order.
  Refreshed nonfinite-state detection after replay.
* Fixed a CUDA fault when resetting MPM after the first physics step. Newton now records its MPM
  step graph just before the first replay so the initial warm-start data stays valid until then.
* Preserved VBD particle positions and velocities when resetting MPM history through asset writes
  in a coupled scene.
