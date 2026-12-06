* Fixed the depth camera of the ``IsaacContrib-Navigation-3DObstacles-ARL-Robot-1`` task being mounted upside down.
  Its offset rotation was the identity quaternion in the former ``(w, x, y, z)`` order, which in the current
  ``(x, y, z, w)`` order is a 180 degree rotation about the x-axis. Policy checkpoints trained with the old
  offset may need retraining because their depth images were rotated.
