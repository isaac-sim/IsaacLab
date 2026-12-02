* Changed :class:`~isaaclab.actuators.ActuatorNetLSTM` and :class:`~isaaclab.actuators.ActuatorNetMLP` to reset by a
  Warp kernel when given an environment mask, so a CUDA graph can record the reset.
* Changed :class:`~isaaclab.actuators.ActuatorNetLSTM` and :class:`~isaaclab.actuators.ActuatorNetMLP` to run their
  networks with Warp-NN, a new dependency. The network file may be an ONNX model whose inputs and outputs carry the
  names the actuator looks up (the LSTM's ``input``, ``h0`` and ``c0``, and ``torque``, ``h1`` and ``c1``; the MLP's
  single input and output under any names), or a TorchScript module, which is exported to ONNX each time the actuator
  loads, with a warning; ``scripts/tools/convert_actuator_net_to_onnx.py`` exports it once. ``network`` is now the
  Warp-NN runtime instead of the TorchScript module. Warp kernels write the network input (for the MLP, after
  updating the joint history) and scale the torque and clip it to the DC motor limits; the LSTM's hidden and cell
  states carry over in Warp buffers, whose Torch views keep the ``sea_*`` attributes. A Warp graph alone can therefore
  record the whole torque computation, and both actuators are now :attr:`~isaaclab.actuators.ActuatorBase.capturable`.
* Changed the network actuators to reject a network that uses an operator Warp-NN does not support, with an error
  that names the network file and the operator; Torch ran such networks before. A common case is an LSTM head that
  takes its time step by indexing, ``out[:, -1]``, which exports to ``Gather``: take the step with ``out.squeeze(1)``
  and save the network again.
* Changed :class:`~isaaclab.actuators.DCMotor` to clip its effort in the Warp kernel that the network actuators use;
  its ``applied_effort`` is now a view of a preallocated buffer that every step writes in place.
* Changed the ray-caster drift resampling on reset to draw from per-environment Warp random states, so a reset
  recorded in a CUDA graph resamples the drift of the selected environments on every replay. The states are seeded
  from the environment seed when the sensor initializes and again by every
  :func:`~isaaclab.utils.seed.configure_seed`, including the one ``env.reset(seed=...)`` makes, so a seeded reset
  repeats the drift and unseeded resets keep advancing it. Ray casters with different configurations draw different
  drift; identical configurations draw the same drift. Drift no longer draws from Torch's generator. The drift ranges
  are unchanged; the drawn values differ.
