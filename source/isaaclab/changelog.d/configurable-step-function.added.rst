* Added ``ManagerBasedRLEnvCfg.step_fn`` for explicit custom steps and ``autoreset=False`` for workflows that capture completed transitions before exporting and resetting episodes.
* Made custom steps own physics substep scheduling; the default step alone delegates compatible actions and decimation to the backend.
