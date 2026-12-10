* Fixed the cabinet frame orientations of the heterogeneous multitask manipulation task. ``offset_body_pose``
  converted its ``(x, y, z, w)`` offset rotation to ``(w, x, y, z)`` before composing it in ``(x, y, z, w)``,
  so the identity TCP offset became a 180 degree rotation about the x-axis and ``cabinet_align_ee_handle``
  paid 0 instead of 1 for a correctly aligned grasp. Policy checkpoints trained with the old reward may need
  retraining.
