* Configured LEAPP export with an explicit step and empty training terms before environment construction, replacing action-manager wrappers and runtime no-ops while preserving per-substep action updates.
* Moved terminal-observation requests to environment construction in rollout entry points, using the runner requirement for RSL-RL and enabling capture for TorchRL, SB3, and skrl AMP.
