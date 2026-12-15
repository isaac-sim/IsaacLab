* **Breaking:** Changed the PhysX backend to load a fixed root joint the way Newton does: when the asset is created, a
  root schema on the joint's rigid body moves onto the joint, which fixes the base; an
  :attr:`~isaaclab.assets.ArticulationCfg.articulation_root_prim_path` that names that body must name the joint
  instead. A root joint PhysX would still load differently is rejected: one with DoFs, one with a frame on the
  articulation side, or a fixed one inside a USD instance whose body carries the root schema, which cannot move
  there. The error says how to fix the asset.
* **Breaking:** Changed a fixed base to follow the articulation root definition: its root center-of-mass pose is its
  root pose, because the root joint's world mount has no mass, and root velocity writes are ignored. Read the first
  body's center of mass from :attr:`~isaaclab_isaacsim.assets.ArticulationData.body_com_pose_w`.
* **Breaking:** Changed :attr:`~isaaclab.sim.spawners.from_files.UsdFileCfg.fix_root_link` to move a root link's
  articulation root schema onto the world joint it enables or creates, as above, instead of onto the root link's
  parent; an :attr:`~isaaclab.assets.ArticulationCfg.articulation_root_prim_path` that names that parent must name the
  joint instead.
