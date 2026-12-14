* Kept physics with host sensor-sampling callbacks outside MDP2's outer CUDA graphs, preserving intermediate
  measurements during decimation. On-demand sensors no longer forced publication during eager scene updates.
