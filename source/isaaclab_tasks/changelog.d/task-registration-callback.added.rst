* Added task-owned registration callbacks for downstream environments, allowing task selection
  without an explicit ``--external_callback`` in RSL-RL train/play and teleop run/record/replay.
  Registration runs before preset parsing so task-specific help can read the completed configuration.
