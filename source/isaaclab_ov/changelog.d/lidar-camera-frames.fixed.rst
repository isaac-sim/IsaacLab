* Reused a camera frame rendered by a lidar sample at the same physics tick. Camera pose changes, resets and
  scene edits invalidated that frame. Camera-only engines continued to prepare only requested cameras.
