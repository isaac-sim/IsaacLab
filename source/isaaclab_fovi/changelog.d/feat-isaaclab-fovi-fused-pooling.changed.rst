* Changed grid-style retinal pooling to hand uint8, float16 and float32 outputs to fovi 2.7's
  :class:`~fovi.arch.pooling.GridPoolingLayer` in their own dtype, which on CUDA fuses gathering, the sensor mask and
  rounding for ``"avg"`` and ``"max"`` pooling instead of pooling a float copy of every output.
* Changed segmentation's modal pooling to fovi 2.7.1's :func:`~fovi.arch.modal.modal_pool`, which replaces Isaac Lab's
  copy of the same vote and, on CUDA with up to 16 neighbours, votes over the strided buffer in one kernel without
  sorting or scratch tensors.
