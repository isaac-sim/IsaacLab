* Preserved pending state writes across separate graph recordings and refreshed nonfinite-state detection after replay.
* Fixed a CUDA fault when resetting MPM after the first physics step. Newton now records its MPM
  step graph just before the first replay so the initial warm-start data stays valid until then.
