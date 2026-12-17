* Fixed the AgiBot mug grasp signal for RMPFlow and Mimic by monitoring both left finger pads instead of the right hand.
* Moved the shared mug scene configuration to ``place_upright_mug_env_cfg``. Import the observation, event and termination
  configurations from that module and ``ActionsCfg`` from ``place_toy2box_env_cfg``.
