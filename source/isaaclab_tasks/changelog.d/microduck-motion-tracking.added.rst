* Added MicroDuck whole-body motion tracking with native BAM actuators
  and in-memory source body-name and link-origin velocity adaptation without
  modifying reference files or the shared motion loader.
* Added a unified MicroDuck foot-and-head-tracking task with independent foot and head
  height-error limits, reusing the shared tracking observations and PPO configuration.
* Added optional body selection and per-body averaging to the shared position-tracking
  reward while preserving its whole-body defaults.
* Added the default Shuffle reference, Command Builder entry, and MicroDuck motion-tracking guide.
