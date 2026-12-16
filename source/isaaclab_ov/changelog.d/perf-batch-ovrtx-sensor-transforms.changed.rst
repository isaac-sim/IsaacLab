* Batched pending camera and lidar poses into one GPU kernel and one transform write per OVRTX renderer
  before capture. Lidars that sample every step also shared pose updates during eager scene updates.
* **Breaking:** Numbered all OVRTX camera and lidar render products from zero.
  Update explicit USD paths for single products from ``/RenderProduct`` to ``/RenderProduct_0`` within each scope.
