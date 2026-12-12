* Removed the Kit PhysX hard simulator reset from MCAP replay and from OVXR recording; physics keeps its solver
  between episodes.
* Removed ``use_fabric`` from the replay summary's ``env_cfg.sim`` record.
