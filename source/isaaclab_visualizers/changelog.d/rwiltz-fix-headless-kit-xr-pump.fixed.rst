* Fixed Kit XR teleoperation without ``--visualizer kit`` showing nothing in the headset. ``--xr`` adds a headless
  Kit visualizer, which skipped ``app.update()``, so Kit XR never advanced. The Kit visualizer now updates the app
  on every step while XR is enabled, as a windowed Kit visualizer does, and an RGB capture from a headless XR
  session renders a new frame.
