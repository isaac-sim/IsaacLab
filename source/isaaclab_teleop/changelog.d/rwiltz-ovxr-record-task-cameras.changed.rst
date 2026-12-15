* Changed ``isaaclab teleop record --ovxr`` to keep the task's camera sensors and record their observations on a
  CUDA device, for example for VLA training. On a CPU device it removes the cameras that render with OVRTX, which
  needs a CUDA device, and logs a warning naming them. ``--disable_external_cameras`` records without cameras.
