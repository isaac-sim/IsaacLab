* Added :class:`~isaaclab_experimental.simulators.BatchedSimulator`, a base for simulator backends that keep their
  own state on any device and in any precision, with ``float32`` views or mirrors of their fields, and
  :class:`~isaaclab_experimental.simulators.Stream`, per-world time series read from a bank of replayed or
  pre-generated series at a cursor that the scene keys start. Writable mirrors pass back only the elements that the
  MDP wrote, so ``float64`` simulator state keeps its precision.
