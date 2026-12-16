* Fixed keyboard, gamepad, SpaceMouse and replay sessions leaving a detached CloudXR service running after they
  exit, which made the next OVXR session fail with ``A CloudXR runtime is already serving``. A session now stops
  the runtime it started, and attaches to a CloudXR service that was already running without stopping it.
