* Fixed keyboard, gamepad, SpaceMouse and replay sessions leaving a detached CloudXR service running after they
  exit, which made the next OVXR session fail with ``A CloudXR runtime is already serving``. A session now stops
  the runtime it started, so a second session that attached to that runtime ends with it. To keep one runtime
  across sessions, start it first with ``python -m isaaccapture.cloudxr.service start``; these sessions attach to
  a running service without stopping it.
