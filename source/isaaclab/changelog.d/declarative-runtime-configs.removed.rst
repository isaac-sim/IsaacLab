* **Breaking:** Removed ``WindowCfg.fit_to_display()``. Set ``WindowCfg.size`` to the requested dimensions.
  The Newton RTX viewer now fits the window and camera together at launch.
* Removed the private ``_post_spawn`` hook. Asset spawning now authors actuators on each source articulation before cloning.
* Preserved the original ``prim_path`` when constructing assets and sensors from reusable declarations.
