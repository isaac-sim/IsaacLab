* Fixed ``isaaclab teleop record`` resetting the environment endlessly after a successful
  demonstration with ``--ovxr``. The success reset now only notifies the Isaac Capture device,
  as ``isaaclab teleop run`` does, instead of sending a reset through the control channel that
  returned as an operator reset.
