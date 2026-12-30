* Fixed body acceleration spikes after resets and velocity writes. Newton reports the average acceleration over
  the last backend step, including internal decimation. Skipping asset updates no longer averages multiple backend
  steps together. Velocity writes preserve the last completed step until the next step.
  To include a prescribed velocity jump, difference velocities across the write and divide by elapsed time.
