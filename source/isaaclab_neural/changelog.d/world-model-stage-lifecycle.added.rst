* Added optional ``NeuralCfg.data`` bindings that ran world models through the simulation-owned OVStage, with
  committed command reads, camera chunks, physical sample times and device-mask reset publication during forward.
* Fixed full simulation resets to rebind assets and cameras and restart the world-model chunk clock.
