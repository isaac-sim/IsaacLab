* Added the ``isaaclab_world_model_server`` package. Its service runs a world model in its own process and Python
  environment, keeps the weights loaded between sessions, and serves any model that declares its inputs and returns
  RGB chunks. Frames reach a client on the same Linux machine through CUDA IPC, and otherwise travel through a Unix
  or TCP socket. ``isaaclab-cosmos-world-model-server`` serves Cosmos3 from the Cosmos Framework's environment.
