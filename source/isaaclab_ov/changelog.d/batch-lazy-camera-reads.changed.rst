* OVRTX cameras with the same renderer configuration now share a native render step when they are read in the same
  unchanged scene, instead of rendering all cameras once per read. The step takes the current poses of all these
  cameras. Reading the same camera again still renders a new frame.
