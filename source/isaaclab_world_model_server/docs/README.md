# Isaac Lab: World-model services

Install this package only in the server environment. The Isaac Lab client uses the optional
`isaaclab_world_model_transport` package; shared model contracts live in `isaaclab_world_model`.

This package runs a world model in its own process and Python environment, so Isaac Lab does not install the model's
framework, and serves it to `RemoteWorldModel` clients of `isaaclab_neural`.

- `service.serve` serves any model that provides `ServedModel`: it declares its chunk length, frame rate, image size
  and the inputs a step needs, and returns RGB chunks.
- `isaaclab-cosmos-world-model-server` serves Cosmos3 from the Cosmos Framework's environment.

On one Linux machine, frames reach the simulation's GPU through CUDA IPC; otherwise they travel through the socket.
See the "Neural (World Models)" page under Physics Backends in the Isaac Lab documentation.
