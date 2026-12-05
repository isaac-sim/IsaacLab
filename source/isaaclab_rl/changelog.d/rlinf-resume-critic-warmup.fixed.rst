* Fixed RLinf PPO resume from post-warmup checkpoints by restoring the actor and critic optimizer layout
  before DCP loading, and rejected warmup checkpoints whose progress could not be restored safely.
