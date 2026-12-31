* Motion tracking now reads the reference frame from the sampled clip and elapsed control steps.
  Captured observations follow frame changes and partial resets. Tracking errors are measured at reset
  before writing the next reference.
* Keyboard input and command metrics now include the completed physics step, including the last step
  before reset. Handover and reorientation keep the active goal through rewards and terminal observations.
  Reorientation counts each reached target once and divides by the number of targets issued.
