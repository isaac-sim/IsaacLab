* Added ``ovphysx`` physics presets to the MDP2 Cartpole, Reach, and locomotion tasks, with the values of their core
  counterparts, and the renderer presets of core, ``ovrtx`` among them, to ``Isaac-Cartpole-Camera-MDP2``. The Lift and
  velocity tasks still run on Newton only, as their material and gravity events write Newton's model.
* Added an RSL-RL configuration of ``Isaac-Cartpole-Camera-MDP2`` to the MDP2 package, with 32-step rollouts, in place
  of the core one. The task films the cart-pole on a black background with neutral exposure, and OVRTX renders it in
  RTX Minimal mode with full MDL shading.
