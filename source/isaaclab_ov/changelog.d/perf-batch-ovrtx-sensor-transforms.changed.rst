* Batched camera, lidar, marker and body transforms into one GPU kernel and one write per OVRTX scene update.
  Lidars that sampled every step also shared pose updates during eager scene updates.
* **Breaking:** Numbered all OVRTX camera and lidar render products from zero.
  Update explicit USD paths for single products from ``/RenderProduct`` to ``/RenderProduct_0`` within each scope.
