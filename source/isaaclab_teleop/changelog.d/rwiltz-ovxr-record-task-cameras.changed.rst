* Changed ``isaaclab teleop record --ovxr`` to keep the task's camera sensors and record their observations on a
  CUDA device, for example for VLA training. It removes the cameras that render with OVRTX, and logs a warning naming
  them, when the simulation runs on the CPU or the session renders on other GPUs than the simulation.
  ``--disable_external_cameras`` records without cameras.
