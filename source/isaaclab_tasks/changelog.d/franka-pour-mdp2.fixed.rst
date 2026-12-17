* Stabilized the feedback from particles to the Franka Pour cups so a filled cup can rest
  on the table without spinning or triggering a premature reset.
* Restored the Franka Pour reset generator with Newton's per-asset clone sources. The generator
  now reads the tabletop bounds from the scene and copies the robot and table from the active simulation.
