* Changed ``--ovxr`` to accept tasks that leave ``sim.physics`` unset, which now run the Kit-free Newton default.
* Changed isolated XR camera picture-in-picture (``XrCameraFeedLayoutCfg(use_scene_partition=True)``) to be
  unavailable, since it required the removed Isaac RTX camera renderer.
