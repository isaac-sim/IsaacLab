* **Breaking:** Changed :obj:`~isaaclab_assets.robots.unitree.G1_CFG` and
  :obj:`~isaaclab_assets.robots.unitree.G1_MINIMAL_CFG` to the 29-DOF Unitree G1 without hands and with the BeyondMimic
  motor gains, which has been tested in sim-to-real transfer. It has no fingers and different elbow, wrist and waist
  joints: update joint names and actuator overrides, and retrain policies. Use ``G1_LEGACY_CFG`` and
  ``G1_LEGACY_MINIMAL_CFG`` to retain the original assets, gains and collision settings. Until 3.2, using the changed
  configurations warns about this change.
