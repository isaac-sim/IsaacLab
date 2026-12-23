* **Breaking:** Changed the Newton ray caster to hit only the collision shapes at or below
  :attr:`~isaaclab.sensors.RayCasterCfg.mesh_prim_paths`, matching the PhysX ray caster, instead of
  every collision shape. To keep hitting every collision shape, set ``mesh_prim_paths=[]``.
