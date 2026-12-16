* Fixed Kit XR, keyboard, gamepad, SpaceMouse and replay sessions leaving a detached CloudXR service running after
  they exit, which made the next OVXR session fail with ``A CloudXR runtime is already serving``. A session now
  stops the runtime it started, as in Isaac Lab 3.0, so a headset connects again on the next run and a second
  session that attached to that runtime ends with it. To keep one runtime across sessions, start it first with
  ``python -m isaaccapture.cloudxr.service start``; these sessions attach to a running service without stopping it.
