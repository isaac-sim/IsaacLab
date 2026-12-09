# World-model contract

`WorldModel`, `WorldModelSpec`, `WorldModelAttribute` and `TensorSpec` are shared by local and remote implementations. This package has no runtime dependencies. It does not import Isaac Lab, Torch, a transport or a server. Providers can implement the lifecycle and choose their own client or run locally. Isaac Lab retains model configuration and reset-manifest loading in `isaaclab_neural.world_model`, which also re-exports these types.
