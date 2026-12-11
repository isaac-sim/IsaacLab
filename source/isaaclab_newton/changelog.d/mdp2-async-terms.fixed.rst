* Fixed CUDA graph capture running a full garbage collection after every capture, which made each capture slower the
  more objects the process held.
* Fixed the Newton backend keeping the CUDA graph of its own step after an enclosing capture recorded the step, which
  held the memory of a graph that nothing replays.
* Fixed :class:`~isaaclab_newton.physics.NewtonManager` closing its backend through the current simulation instead of
  its own.
