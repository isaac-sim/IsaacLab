* Added ``IsaacContrib-Franka-Pour-MDP2`` for learning to pour granular material with a Franka arm.
  The task generates eight stages of reset states with MDP2 or loads a saved bank. It uses a
  sparse transfer reward and samples starts by recent progress. Relaxed particle feedback
  keeps the filled cup stable on the table. The delivery fraction must be in (0, 1].
  Failed episodes report finite terminal observations even when joint state is nonfinite.
