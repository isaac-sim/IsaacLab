* Fixed the humanoid AMP ``MotionLoader`` sampling between frames. It rounded
  the frame position to the nearest frame, so for the second half of every frame interval it extrapolated with a
  negative blend instead of interpolating from the previous frame. Times outside the motion now return its first
  or last frame.
