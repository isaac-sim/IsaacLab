* Fixed the packing table missing from the Newton visualizer in the GR1T2 pick-place and G1 pick-place tasks on
  OVPhysX and Newton. The table's meshes stay visual-only, and guide-purpose copies of them carry the collision,
  because the Newton visualizer hides colliders on bodies that also have visual geometry.
