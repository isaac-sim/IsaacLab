* Added ``Isaac-Pour-Franka-MDP2`` for learning to pour granular material with a Franka arm.
  The task uses a sparse transfer reward and samples reset states by recent learning progress.
  Relaxed particle feedback keeps the filled cup stable on the table. The reset generator
  builds the same Newton scene directly.
