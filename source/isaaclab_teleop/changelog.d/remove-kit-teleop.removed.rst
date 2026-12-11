* Removed the ``--max_stage_load_wait_s`` option of ``teleop_replay_agent.py``. Only the removed Kit stage-load wait
  read it.
* Removed the Kit-only paths from the teleoperation scripts: the RTX/DLSS global settings that ``record_demos.py``,
  ``teleop_se3_agent.py`` and ``teleop_replay_agent.py`` applied under Kit, the Kit instruction window of
  ``record_demos.py`` (instructions are logged), and the Kit stage-load wait and frame-timing check of
  ``teleop_replay_agent.py``.
* Removed the Kit pre-shutdown cleanup and the Kit renderer GPU lookup from ``TeleopSessionLifecycle``. An MCAP replay
  retargets synchronously unless the task sets :attr:`~isaaclab_teleop.IsaacTeleopCfg.retargeting_execution`.
* Removed the Kit Fabric read of :attr:`~isaaclab_teleop.IsaacTeleopCfg.target_frame_prim_path` from
  :class:`~isaaclab_teleop.IsaacTeleopDevice`. A target frame needs an OVXR session, as it already did without
  Kit; a session without one now raises a :class:`ValueError` that says so.
