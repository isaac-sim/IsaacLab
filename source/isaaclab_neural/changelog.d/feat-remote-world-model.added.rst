* Added ``RemoteWorldModel``, a client of a world model served by another process through
  ``isaaclab_world_model_server``, so a model's framework does not need to be installed next to Isaac Lab. On the
  service's machine, chunks reach the simulation device through CUDA IPC.
* Added ``Cosmos3Model``, the client of the Cosmos3 service ``isaaclab-cosmos-world-model-server``, which maps joint
  targets to Cosmos3 controls with the task's ``JointMappingCfg``.
