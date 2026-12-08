* **Breaking:** Removed the automatic Torch inference fallback from neural actuators. ``ActuatorNetLSTMCfg`` and
  ``ActuatorNetMLPCfg`` gain a required ``loader`` field, ``"warp"`` or ``"torch"``, with no default. ``"warp"`` runs
  the network with Warp-NN (ONNX, or TorchScript exported to ONNX) and fails at initialization on unsupported
  operators or shapes; ``"torch"`` runs a TorchScript file with Torch and is not CUDA graph capturable. Add
  ``loader="warp"`` to existing configurations that rely on Warp-NN.
