* Fixed the RSL-RL training benchmark running with ``torch.backends.cudnn.benchmark`` off, which slowed
  convolutional policies. Environment seeding used to turn it on implicitly; the benchmark now enables it explicitly,
  as the regular trainer does, and ``--deterministic`` still disables it.
