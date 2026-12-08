* **Breaking:** Removed the automatic Torch inference fallback from neural actuators, and the export of TorchScript
  files to ONNX. The network file's extension selects the runtime: an ``.onnx`` file runs with Warp-NN and fails at
  initialization on unsupported operators or shapes; any other file is a TorchScript module that Torch runs, which a
  CUDA graph cannot record. Replace the legacy ANYdrive ``anydrive_3_lstm_jit.pt`` asset with
  ``anydrive_3_lstm.onnx`` in the same directory to keep Warp-NN.
