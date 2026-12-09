* Fixed the simulation clock to count the physics steps integrated: :meth:`~isaaclab.physics.PhysicsManager.step` and
  ``after_replay`` return them, so a Newton step folding the decimation loop counts each one, an idle step none, and
  :meth:`~isaaclab.physics.PhysicsManager.get_simulation_time` (count times ``dt``) is no longer 0 on PhysX.
