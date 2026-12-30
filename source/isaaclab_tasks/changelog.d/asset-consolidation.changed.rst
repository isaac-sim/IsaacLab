* Changed the ANYmal-D and Go2 rough-terrain velocity tasks to select the ``Collision`` variant set (was
  ``Colliders``) of their robot assets.
* Changed the stacking tasks' cubes to load one block asset, ``Props/Blocks/block.usda`` under
  :data:`~isaaclab.utils.assets.ISAACLAB_CONSOLIDATED_ASSET_DIR`, and pick each cube's colour through
  ``visual_material_bindings`` instead of loading one Isaac Sim file per colour.
* Changed the GR1T2 exhaust-pipe and nut-pour tasks and the Franka bin-stack task to load one sorting bin asset,
  ``Mimic/nut_pour_task/nut_pour_assets/sorting_bin.usda``, with the black bin's colour chosen through
  ``visual_material_bindings``; the exhaust-pipe task now loads the nut-pour task's table, which composes the same
  as its own copy.
* Changed the H2 Sharpa AGX packing and apple pick-and-place tasks to load one Lightwheel table asset,
  ``Objects/Lightwheel/Table256/Table256.usda``, and select the table cloth with its ``Accessory`` variant instead of
  loading ``Table256_cloth.usd``.
