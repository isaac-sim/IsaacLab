* Fixed an eager solver reset and forward kinematics in every :meth:`~isaaclab_newton.physics.NewtonBackend.forward`
  call after any outer CUDA graph recorded a state write. Such a reset could fault on Newton MPM before its
  step graph first replayed. Forward now runs after replays only when a graph leaves its writes unapplied.
  When a graph leaves particle writes pending, the next forward pass resets the selected worlds'
  particle history on every replay.
