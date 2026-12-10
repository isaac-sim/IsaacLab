* Fixed CUDA graph capture running a full garbage collection after every capture, which made each capture slower the
  more objects the process held.
