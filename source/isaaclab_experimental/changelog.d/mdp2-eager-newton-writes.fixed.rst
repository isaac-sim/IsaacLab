* Fixed MDP2 scenes with eager Newton resets to keep live asset views, mesh variants and per-world gravity
  and to run Torch actuators outside CUDA graphs.
* Checked replayed physics before automatic resets can clear a solver failure, including the first
  replay when generating reset states.
