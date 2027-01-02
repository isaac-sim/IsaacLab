* Added :data:`~isaaclab.utils.assets.ISAACLAB_CONSOLIDATED_ASSET_DIR`, the directory of the consolidated asset
  modules (bases, attachments and options), set through the ``ISAACLAB_CONSOLIDATED_ASSET_DIR`` environment
  variable while the modules are staged. It is temporary: it is removed once the modules are published.
* Added :class:`~isaaclab.sim.spawners.from_files.AssemblyCfg` and :class:`~isaaclab.sim.spawners.from_files.PartCfg`
  to assemble a robot from a base asset and named parts, such as a hand or a gripper. The parts weld at mount points
  selected by the same prim path expressions as spawner property mappings. Each part selects its own variants;
  :attr:`~isaaclab.sim.spawners.from_files.PartCfg.pos` and
  :attr:`~isaaclab.sim.spawners.from_files.PartCfg.rot` offset a part from its parent's mount point when needed.
  The weld uses a temporary, Kit-free copy of the core of Isaac Sim's Robot Assembler. The copy is internal and is
  removed once Isaac Sim ships the assembler without Kit.
