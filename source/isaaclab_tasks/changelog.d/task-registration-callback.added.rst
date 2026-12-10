* Added task-owned registration callbacks for downstream environments, allowing task selection
  without an explicit ``--external_callback`` in RSL-RL train/play and teleop run/record/replay.
  Workflow entrypoints load external task plugins before running callbacks; the callback helper
  uses the existing registrations. Registration runs before preset parsing so task-specific help
  can read the completed configuration.
