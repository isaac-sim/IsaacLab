* Fixed OVRTX cameras and lidars on one engine counting the same simulated time more than once and leaving
  lidars out of each other's steps. A capture reads the physics step count from its owning simulation and steps the
  engine once to that step for every camera and lidar product. An idle engine starts counting time when its first
  sensor registers. Each lidar keeps its newest complete scan until it publishes its due environments, and the step
  samples every lidar's current mount pose. A lidar now has no returns before the first physics step, and after a reset
  until a step of simulated time completes a new scan,
  because the engine no longer adds simulated time to scan it.
