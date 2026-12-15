* Kept physics with host sensor-sampling callbacks outside MDP2's outer CUDA graphs, preserving intermediate
  measurements during decimation. MDP2 refreshed bound sensor views for kernels without forcing unused
  snapshots to publish.
