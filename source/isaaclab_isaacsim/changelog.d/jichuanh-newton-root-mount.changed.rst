* Changed the PhysX backend to check the root joints when the asset is created: a root joint PhysX loads
  differently from Newton (one with DoFs, one with a frame on the articulation side, one attached to a kinematic or
  disabled body, or a fixed one whose rigid body carries the root schema) logs a warning. With
  :attr:`~isaaclab.assets.ArticulationCfg.strict_root_matching`, a root schema on the fixed joint's body moves onto
  the joint, which fixes the base as Newton does, and the others are rejected with an error that says how to fix the
  asset; an :attr:`~isaaclab.assets.ArticulationCfg.articulation_root_prim_path` that names that body must then name
  the joint.
* **Breaking:** Changed a fixed base to follow the articulation root definition: its root center-of-mass pose is its
  root pose, because the root joint's world mount has no mass, and root velocity writes are ignored. Read the first
  body's center of mass from :attr:`~isaaclab_isaacsim.assets.ArticulationData.body_com_pose_w`.
* **Breaking:** Changed :attr:`~isaaclab.sim.spawners.from_files.UsdFileCfg.fix_root_link` to move a root link's
  articulation root schema onto the world joint it enables or creates, as above, instead of onto the root link's
  parent; an :attr:`~isaaclab.assets.ArticulationCfg.articulation_root_prim_path` that names that parent must name the
  joint instead.
