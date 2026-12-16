* Batched pending camera and lidar poses into one GPU kernel and one transform write per OVRTX renderer
  before capture. Lidars that sample every step also shared pose updates during eager scene updates.
