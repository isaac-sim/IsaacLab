* Kept physics outside MDP2's outer CUDA graphs when a sensor needed a host update after each physics tick.
  MDP2 refreshed bound sensor views for kernels without forcing unused snapshots to publish.
