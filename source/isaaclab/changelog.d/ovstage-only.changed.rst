* Changed camera tensor processors to receive the environment mask of the current capture on OVRTX cameras, which
  no longer deliver images asynchronously. Previously, ``async_rendering=True`` passed no mask.
